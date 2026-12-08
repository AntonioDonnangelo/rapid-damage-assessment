"""
Taglia le immagini xBD (1024x1024) in tile 256x256, mantenendo insieme
pre-disaster, post-disaster e maschera del danno della stessa zona.

Struttura in input (download "train" della challenge xView2):
    dataset/train/images/<scena>_pre_disaster.png
    dataset/train/images/<scena>_post_disaster.png
    dataset/train/targets/<scena>_post_disaster_target.png   (0=sfondo, 1-4 danno, 5=non classificato)

Output:
    dataset/tiles/pre/<scena>_tile_<k>.png
    dataset/tiles/post/<scena>_tile_<k>.png
    dataset/tiles/target/<scena>_tile_<k>.png
    dataset/tiles/manifest.csv   (una riga per tile: nome, scena, disastro, classe dominante)

Uso:
    python prepare_tiles.py --data-dir dataset/train --out-dir dataset/tiles
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

UNCLASSIFIED = 5


def dominant_damage_class(target):
    """Classe di danno (1-4) piu' frequente tra i pixel di edificio, 0 se non ci sono edifici."""
    values = target[(target > 0) & (target != UNCLASSIFIED)]
    if values.size == 0:
        return 0
    return int(np.bincount(values, minlength=5).argmax())


def main(data_dir, out_dir, tile_size, keep_empty):
    images_dir = os.path.join(data_dir, "images")
    targets_dir = os.path.join(data_dir, "targets")
    for sub in ("pre", "post", "target"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    scenes = sorted(f[: -len("_post_disaster.png")] for f in os.listdir(images_dir) if f.endswith("_post_disaster.png"))
    if not scenes:
        raise SystemExit(f"Nessuna immagine *_post_disaster.png in {images_dir}")

    rows = []
    for scene in tqdm(scenes, desc="Tiling"):
        pre = np.asarray(Image.open(os.path.join(images_dir, f"{scene}_pre_disaster.png")).convert("RGB"))
        post = np.asarray(Image.open(os.path.join(images_dir, f"{scene}_post_disaster.png")).convert("RGB"))
        target = np.asarray(Image.open(os.path.join(targets_dir, f"{scene}_post_disaster_target.png")))
        if target.ndim == 3:  # alcune versioni salvano la maschera RGB con il valore ripetuto
            target = target[..., 0]

        h, w = target.shape  # numpy: (righe, colonne)
        disaster = scene.rsplit("_", 1)[0]
        k = 0
        for i in range(0, h - tile_size + 1, tile_size):
            for j in range(0, w - tile_size + 1, tile_size):
                t = target[i : i + tile_size, j : j + tile_size]
                dom = dominant_damage_class(t)
                if dom == 0 and not keep_empty:
                    k += 1
                    continue
                name = f"{scene}_tile_{k}.png"
                Image.fromarray(pre[i : i + tile_size, j : j + tile_size]).save(os.path.join(out_dir, "pre", name))
                Image.fromarray(post[i : i + tile_size, j : j + tile_size]).save(os.path.join(out_dir, "post", name))
                Image.fromarray(t.astype(np.uint8)).save(os.path.join(out_dir, "target", name))
                rows.append({"tile": name, "scene": scene, "disaster": disaster, "dominant_class": dom})
                k += 1

    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile", "scene", "disaster", "dominant_class"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Salvati {len(rows)} tile da {len(scenes)} scene in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="dataset/train")
    parser.add_argument("--out-dir", default="dataset/tiles")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--keep-empty", action="store_true", help="Tieni anche i tile senza edifici")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, args.tile_size, args.keep_empty)
