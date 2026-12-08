"""
Inferenza su una coppia di immagini pre/post (es. tile 256x256 o casi studio).

Da notebook:
    from inference import load_model, predict
    model = load_model("lightning_logs/version_X/checkpoints/best-....ckpt")
    labels = predict(model, "pre.png", "post.png")   # array HxW con classi 0-4

Da riga di comando:
    python inference.py --ckpt best.ckpt --pre pre.png --post post.png --out pred.png
"""
import argparse

import numpy as np
import torch
from PIL import Image

from datamodule import make_input
from segmentation import UNetModel

# Colori da xBD_label_map.json (0 sfondo, 1 nessun danno, 2 minore, 3 maggiore, 4 distrutto)
PALETTE = np.array([[0, 0, 0], [50, 205, 50], [255, 165, 0], [123, 104, 238], [199, 21, 133]], dtype=np.uint8)


def load_model(ckpt_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval().to(device)
    return model


@torch.no_grad()
def predict(model, pre, post):
    """pre/post: path o immagini PIL della stessa zona, stessa dimensione (multipla di 32)."""
    pre = Image.open(pre) if isinstance(pre, str) else pre
    post = Image.open(post) if isinstance(post, str) else post
    x = make_input(pre, post).unsqueeze(0).to(model.device)
    return model(x).argmax(1).squeeze(0).cpu().numpy()


def colorize(labels):
    return Image.fromarray(PALETTE[labels])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pre", required=True)
    p.add_argument("--post", required=True)
    p.add_argument("--out", default="prediction.png")
    a = p.parse_args()
    colorize(predict(load_model(a.ckpt), a.pre, a.post)).save(a.out)
    print(f"Salvato {a.out}")
