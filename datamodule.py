import csv
import logging
import os
from collections import Counter

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from augment import augment as apply_augment

logging.basicConfig(filename="dataset_preparation.log", level=logging.INFO, format="%(asctime)s - %(message)s")

IGNORE_INDEX = 255  # pixel "un-classified" (classe 5): esclusi da loss e metriche
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor01(img):
    """PIL RGB -> tensore float 3xHxW con valori in [0, 1]."""
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)


def normalize(t):
    """Normalizzazione come l'encoder preaddestrato su ImageNet."""
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def to_normalized_tensor(img):
    """PIL RGB -> tensore 3xHxW normalizzato come l'encoder preaddestrato su ImageNet."""
    return normalize(to_tensor01(img))


def make_input(pre_img, post_img):
    """Concatena pre e post: input a 6 canali (pre RGB + post RGB)."""
    return torch.cat([to_normalized_tensor(pre_img), to_normalized_tensor(post_img)], dim=0)


def load_target(path):
    t = np.asarray(Image.open(path))
    if t.ndim == 3:
        t = t[..., 0]
    t = t.astype(np.int64)
    t[t == 5] = IGNORE_INDEX
    return torch.from_numpy(t)


class xView2Dataset(Dataset):
    """Tile prodotti da prepare_tiles.py; immagine pre, post e maschera sono appaiate per nome.
    tiles: lista di nomi (tutti in tiles_dir) oppure di coppie (cartella, nome), per unire piu' cartelle
    (es. tier1 + tier3). augment: "none", "basic" (flip/rot90) o "strong" (vedi augment.py);
    True/False valgono come "basic"/"none" per compatibilita'."""

    def __init__(self, tiles_dir, tiles, augment="none"):
        self.tiles_dir = tiles_dir
        self.items = [t if isinstance(t, tuple) else (tiles_dir, t) for t in tiles]
        if augment is True:
            augment = "basic"
        self.augment = augment or "none"

    @property
    def tile_names(self):
        return [name for _, name in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        d, name = self.items[idx]
        pre = to_tensor01(Image.open(os.path.join(d, "pre", name)))
        post = to_tensor01(Image.open(os.path.join(d, "post", name)))
        y = load_target(os.path.join(d, "target", name))
        # stesse trasformazioni geometriche su pre, post e maschera; colore separato per pre e post
        pre, post, y = apply_augment(pre, post, y, self.augment)
        x = torch.cat([normalize(pre), normalize(post)], dim=0)
        return {"input": x.contiguous(), "target": y.contiguous(), "name": name}


def split_by_scene(rows, split_ratios, seed):
    """Split per scena (non per tile), cosi' tile della stessa immagine non finiscono in train e test.
    Le scene sono stratificate per la classe di danno dominante dei loro tile."""
    scene_classes = {}
    for r in rows:
        scene_classes.setdefault(r["scene"], Counter())[int(r["dominant_class"])] += 1
    scenes = sorted(scene_classes)
    labels = [scene_classes[s].most_common(1)[0][0] for s in scenes]

    def split(items, labs, test_size):
        try:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            a, b = next(sss.split(np.zeros(len(items)), labs))
        except ValueError:  # classe con troppe poche scene: split casuale
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(items))
            n_b = int(round(len(items) * test_size))
            a, b = perm[n_b:], perm[:n_b]
        return [items[i] for i in a], [labs[i] for i in a], [items[i] for i in b], [labs[i] for i in b]

    holdout = split_ratios[1] + split_ratios[2]
    train_s, _, temp_s, temp_l = split(scenes, labels, holdout)
    val_s, _, test_s, _ = split(temp_s, temp_l, split_ratios[2] / holdout)
    return set(train_s), set(val_s), set(test_s)


def read_manifest(tiles_dir):
    with open(os.path.join(tiles_dir, "manifest.csv"), newline="") as f:
        return list(csv.DictReader(f))


class xView2DataModule(pl.LightningDataModule):
    """Split train/val/test per scena sui tile di tiles_dir (tier1), sempre uguale a parita' di seed.
    extra_tiles_dirs (es. tier3) vengono aggiunti SOLO al train: val e test restano quelli del baseline,
    cosi' i risultati sono confrontabili.
    extra_nodamage_frac: frazione dei tile extra senza pixel danneggiati da tenere (1.0 = tutti),
    utile perche' tier3 e' dominato da edifici non danneggiati."""

    def __init__(
        self,
        tiles_dir,
        batch_size,
        split_ratios=(0.8, 0.1, 0.1),
        seed=42,
        num_workers=4,
        augment="basic",
        extra_tiles_dirs=(),
        extra_nodamage_frac=1.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.tiles_dir = tiles_dir
        self.batch_size = batch_size
        self.split_ratios = split_ratios
        self.seed = seed
        self.num_workers = num_workers
        self.augment = augment
        self.extra_tiles_dirs = list(extra_tiles_dirs or [])
        self.extra_nodamage_frac = extra_nodamage_frac

    def _extra_tiles(self):
        rng = np.random.default_rng(self.seed)
        items = []
        for d in self.extra_tiles_dirs:
            rows = read_manifest(d)
            kept = 0
            for r in rows:
                if "damaged_px" in r:  # pixel di classe 2-4 nel tile (prepare_tiles.py recente)
                    no_damage = int(r["damaged_px"]) == 0
                else:
                    no_damage = int(r["dominant_class"]) <= 1
                if no_damage and self.extra_nodamage_frac < 1.0 and rng.random() >= self.extra_nodamage_frac:
                    continue
                items.append((d, r["tile"]))
                kept += 1
            logging.info(f"Tile extra da {d}: {kept}/{len(rows)} aggiunti al train")
        return items

    def setup(self, stage=None):
        if hasattr(self, "train_dataset"):
            return
        rows = read_manifest(self.tiles_dir)
        train_s, val_s, test_s = split_by_scene(rows, self.split_ratios, self.seed)

        def items(scenes):
            return [(self.tiles_dir, r["tile"]) for r in rows if r["scene"] in scenes]

        train_items = items(train_s) + self._extra_tiles()
        self.train_dataset = xView2Dataset(self.tiles_dir, train_items, augment=self.augment)
        self.val_dataset = xView2Dataset(self.tiles_dir, items(val_s))
        self.test_dataset = xView2Dataset(self.tiles_dir, items(test_s))
        logging.info(
            f"Scene train/val/test: {len(train_s)}/{len(val_s)}/{len(test_s)} - "
            f"tile: {len(self.train_dataset)}/{len(self.val_dataset)}/{len(self.test_dataset)} "
            f"(extra: {self.extra_tiles_dirs or '-'}, augmentation: {self.augment})"
        )

    def _loader(self, ds, shuffle):
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, False)
