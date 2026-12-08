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

logging.basicConfig(filename="dataset_preparation.log", level=logging.INFO, format="%(asctime)s - %(message)s")

IGNORE_INDEX = 255  # pixel "un-classified" (classe 5): esclusi da loss e metriche
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_normalized_tensor(img):
    """PIL RGB -> tensore 3xHxW normalizzato come l'encoder preaddestrato su ImageNet."""
    t = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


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
    """Tile prodotti da prepare_tiles.py; immagine pre, post e maschera sono appaiate per nome."""

    def __init__(self, tiles_dir, tile_names, augment=False):
        self.tiles_dir = tiles_dir
        self.tile_names = list(tile_names)
        self.augment = augment

    def __len__(self):
        return len(self.tile_names)

    def __getitem__(self, idx):
        name = self.tile_names[idx]
        pre = Image.open(os.path.join(self.tiles_dir, "pre", name))
        post = Image.open(os.path.join(self.tiles_dir, "post", name))
        x = make_input(pre, post)
        y = load_target(os.path.join(self.tiles_dir, "target", name))

        if self.augment:  # stesse trasformazioni geometriche su input e maschera
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            k = int(torch.randint(0, 4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))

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


class xView2DataModule(pl.LightningDataModule):
    def __init__(self, tiles_dir, batch_size, split_ratios=(0.8, 0.1, 0.1), seed=42, num_workers=4):
        super().__init__()
        self.tiles_dir = tiles_dir
        self.batch_size = batch_size
        self.split_ratios = split_ratios
        self.seed = seed
        self.num_workers = num_workers

    def setup(self, stage=None):
        if hasattr(self, "train_dataset"):
            return
        with open(os.path.join(self.tiles_dir, "manifest.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        train_s, val_s, test_s = split_by_scene(rows, self.split_ratios, self.seed)

        def names(scenes):
            return [r["tile"] for r in rows if r["scene"] in scenes]

        self.train_dataset = xView2Dataset(self.tiles_dir, names(train_s), augment=True)
        self.val_dataset = xView2Dataset(self.tiles_dir, names(val_s))
        self.test_dataset = xView2Dataset(self.tiles_dir, names(test_s))
        logging.info(
            f"Scene train/val/test: {len(train_s)}/{len(val_s)}/{len(test_s)} - "
            f"tile: {len(self.train_dataset)}/{len(self.val_dataset)}/{len(self.test_dataset)}"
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
