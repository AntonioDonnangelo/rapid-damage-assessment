"""
Genera le maschere di danno (targets) dalle label JSON di xBD.
Serve per la versione "full dataset with GEOTIFF metadata", che contiene solo images/ e labels/.

Per ogni <scena>_post_disaster.json crea targets/<scena>_post_disaster_target.png:
    0 sfondo, 1 no-damage, 2 minor-damage, 3 major-damage, 4 destroyed, 5 un-classified

Uso:
    python make_targets.py --data-dir dataset/train
(dove dataset/train contiene labels/ ed eventualmente images/)
"""
import argparse
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

DAMAGE = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4, "un-classified": 5}
RING = re.compile(r"\(([^()]+)\)")


def polygons_from_wkt(wkt):
    """Restituisce gli anelli esterni dei poligoni WKT (POLYGON / MULTIPOLYGON) come liste di (x, y)."""
    rings = []
    for body in RING.findall(wkt):
        pts = [tuple(map(float, p.split()[:2])) for p in body.split(",") if p.strip()]
        rings.append(pts)
    if wkt.lstrip().upper().startswith("POLYGON"):
        return rings[:1]  # primo anello = esterno, gli altri sono buchi
    return rings


def make_target(label_path, size):
    with open(label_path) as f:
        data = json.load(f)
    meta = data.get("metadata", {})
    w, h = int(meta.get("width", size)), int(meta.get("height", size))
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    # prima i danni minori, poi i piu' gravi, cosi' in caso di sovrapposizione vince il danno maggiore
    feats = data["features"]["xy"]
    feats = sorted(feats, key=lambda f: DAMAGE.get(f["properties"].get("subtype", "no-damage"), 1) % 5)
    for feat in feats:
        props = feat["properties"]
        if props.get("feature_type", "building") != "building":
            continue
        value = DAMAGE.get(props.get("subtype", "no-damage"), 5)
        for ring in polygons_from_wkt(feat["wkt"]):
            if len(ring) >= 3:
                draw.polygon(ring, fill=value)
    return mask


def main(data_dir, size):
    labels_dir = os.path.join(data_dir, "labels")
    targets_dir = os.path.join(data_dir, "targets")
    os.makedirs(targets_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(labels_dir) if f.endswith("_post_disaster.json"))
    if not files:
        raise SystemExit(f"Nessun *_post_disaster.json in {labels_dir}")
    counts = np.zeros(6, dtype=np.int64)
    for f in tqdm(files, desc="Maschere"):
        mask = make_target(os.path.join(labels_dir, f), size)
        mask.save(os.path.join(targets_dir, f.replace(".json", "_target.png")))
        counts += np.bincount(np.asarray(mask).ravel(), minlength=6)[:6]
    print(f"Create {len(files)} maschere in {targets_dir}")
    print("Pixel per classe (0-5):", counts.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="dataset/train")
    p.add_argument("--size", type=int, default=1024)
    a = p.parse_args()
    main(a.data_dir, a.size)
