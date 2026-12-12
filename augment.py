"""
Data augmentation per coppie pre/post + maschera.

Le immagini arrivano come tensori float 3xHxW in [0, 1] (prima della normalizzazione ImageNet),
la maschera come tensore long HxW.

Modalita':
  none   - nessuna trasformazione
  basic  - flip orizzontale/verticale e rotazioni di 90 gradi, identici su pre, post e maschera
           (e' quella usata dal baseline)
  strong - basic +
           * crop casuale ingrandito (zoom 1x-1.4x), stesso crop su pre, post e maschera
           * variazioni di colore (luminosita', contrasto, saturazione, gamma) e leggera sfocatura
             applicate SEPARATAMENTE a pre e post, per simulare acquisizioni diverse
             (sensore, ora del giorno, atmosfera)
           * piccolo spostamento (max 4 px) della sola immagine pre, per simulare errori di
             co-registrazione tra le due acquisizioni (la maschera e' allineata con la post)
"""
import math

import torch
import torch.nn.functional as F

MODES = ("none", "basic", "strong")


def _rand():
    return float(torch.rand(1))


def _uniform(a, b):
    return a + (b - a) * _rand()


def geometric_d4(pre, post, target):
    """Flip e rotazioni di 90 gradi, uguali per tutti e tre."""
    if _rand() < 0.5:
        pre, post, target = pre.flip(-1), post.flip(-1), target.flip(-1)
    if _rand() < 0.5:
        pre, post, target = pre.flip(-2), post.flip(-2), target.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    if k:
        pre, post, target = (torch.rot90(t, k, (-2, -1)) for t in (pre, post, target))
    return pre, post, target


def random_zoom_crop(pre, post, target, max_zoom=1.4, p=0.5):
    """Ritaglia una zona casuale (lato tra 1/max_zoom e 1 del tile) e la riporta alla dimensione originale.
    Immagini: interpolazione bilineare. Maschera: nearest, cosi' le classi restano intere."""
    if _rand() >= p:
        return pre, post, target
    h, w = target.shape
    zoom = _uniform(1.0, max_zoom)
    ch, cw = max(8, int(round(h / zoom))), max(8, int(round(w / zoom)))
    i = int(torch.randint(0, h - ch + 1, (1,)))
    j = int(torch.randint(0, w - cw + 1, (1,)))

    def crop_img(x):
        x = x[:, i : i + ch, j : j + cw].unsqueeze(0)
        return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)

    t = target[i : i + ch, j : j + cw][None, None].float()
    t = F.interpolate(t, size=(h, w), mode="nearest").squeeze(0).squeeze(0).long()
    return crop_img(pre), crop_img(post), t


def _gaussian_blur(x, sigma):
    radius = max(1, int(math.ceil(2 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype)
    k = torch.exp(-(coords**2) / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[0]
    x = x.unsqueeze(0)
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x.squeeze(0)


def photometric(img, p=0.8, strength=0.2, blur_p=0.15):
    """Jitter di colore su una sola immagine (pre o post), valori in [0, 1]."""
    if _rand() < p:
        ops = torch.randperm(4).tolist()
        for op in ops:
            if op == 0:  # luminosita'
                img = img * _uniform(1 - strength, 1 + strength)
            elif op == 1:  # contrasto
                m = img.mean()
                img = (img - m) * _uniform(1 - strength, 1 + strength) + m
            elif op == 2:  # saturazione
                gray = (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]).unsqueeze(0)
                img = (img - gray) * _uniform(1 - strength, 1 + strength) + gray
            else:  # gamma
                img = img.clamp(0, 1) ** _uniform(0.8, 1.25)
            img = img.clamp(0, 1)
    if _rand() < blur_p:
        img = _gaussian_blur(img, _uniform(0.5, 1.2)).clamp(0, 1)
    return img


def shift_image(img, max_shift=4, p=0.3):
    """Sposta l'immagine di pochi pixel (bordo replicato), per simulare una co-registrazione imperfetta."""
    if _rand() >= p or max_shift <= 0:
        return img
    dy, dx = (int(v) for v in torch.randint(-max_shift, max_shift + 1, (2,)))
    if dy == 0 and dx == 0:
        return img
    _, h, w = img.shape
    m = max_shift
    padded = F.pad(img.unsqueeze(0), (m, m, m, m), mode="replicate").squeeze(0)
    return padded[:, m + dy : m + dy + h, m + dx : m + dx + w]


def augment(pre, post, target, mode="basic"):
    if mode not in MODES:
        raise ValueError(f"augmentation sconosciuta: {mode} (scegli tra {MODES})")
    if mode == "none":
        return pre, post, target
    pre, post, target = geometric_d4(pre, post, target)
    if mode == "strong":
        pre, post, target = random_zoom_crop(pre, post, target)
        pre = shift_image(photometric(pre))
        post = photometric(post)
    return pre.contiguous(), post.contiguous(), target.contiguous()
