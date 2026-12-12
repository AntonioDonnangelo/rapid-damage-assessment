"""
Valuta un checkpoint sul test set (stesso split del training) e salva:
  - metriche xView2 (stampate e in test_metrics.csv)
  - matrice di confusione normalizzata (confusion_matrix.png)
  - esempi visivi pre / post / verita' / predizione (examples.png)

Uso:
    python evaluate.py lightning_logs/unet6ch/version_0/checkpoints/best-....ckpt
    python evaluate.py <ckpt> --split val --examples 12
L'output va nella cartella eval/ accanto al checkpoint (o in --out-dir).
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from tqdm import tqdm

from datamodule import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD, xView2DataModule
from inference import PALETTE
from segmentation import CLASS_NAMES, UNetModel, xview2_scores


def denorm(x):
    return (x * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNetModel.load_from_checkpoint(args.ckpt, map_location=device).eval().to(device)
    dm = xView2DataModule(args.tiles_dir, batch_size=args.batch_size, seed=args.seed, num_workers=args.num_workers)
    dm.setup()
    ds = {"train": dm.train_dataset, "val": dm.val_dataset, "test": dm.test_dataset}[args.split]
    loader = dm._loader(ds, shuffle=False)

    n = 5
    cm = torch.zeros(n, n, dtype=torch.long)
    for batch in tqdm(loader, desc=f"Valutazione {args.split}"):
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            pred = model(batch["input"].to(device)).argmax(1).cpu()
        t = batch["target"]
        valid = t != IGNORE_INDEX
        cm += torch.bincount(t[valid] * n + pred[valid], minlength=n * n).view(n, n)

    scores = {k: float(v) for k, v in xview2_scores(cm).items()}
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "..", "eval")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nRisultati su {args.split} ({len(ds)} tile):")
    for k, v in scores.items():
        print(f"  {k:<18} {v:.4f}")
    with open(os.path.join(out_dir, f"{args.split}_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(scores.items())

    # matrice di confusione normalizzata per riga (quanto di ogni classe vera finisce in ogni classe predetta)
    cmn = cm.double() / cm.sum(1, keepdim=True).clamp(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(n), CLASS_NAMES)
    ax.set_xlabel("predetto")
    ax.set_ylabel("vero")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im)
    ax.set_title(f"Matrice di confusione ({args.split}, pixel)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{args.split}_confusion_matrix.png"), dpi=120)

    # esempi: preferisce tile con danni gravi, cosi' si vede dove sbaglia
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(ds))
    chosen = [i for i in idx[:400] if (ds[i]["target"] >= 2).sum() > 0][: args.examples]
    cmap = ListedColormap(PALETTE[:5] / 255.0)
    fig, axes = plt.subplots(len(chosen), 4, figsize=(12, 3 * len(chosen)), squeeze=False)
    for row, i in zip(axes, chosen):
        s = ds[int(i)]
        pred = model(s["input"].unsqueeze(0).to(device)).argmax(1)[0].cpu()
        tgt = s["target"].clone()
        tgt[tgt == IGNORE_INDEX] = 0
        for a, img, title in zip(
            row,
            [denorm(s["input"][:3]), denorm(s["input"][3:]), tgt, pred],
            ["pre", "post", "verita'", "predizione"],
        ):
            if title in ("pre", "post"):
                a.imshow(img)
            else:
                a.imshow(img, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
            a.set_title(f"{title}" if title != "pre" else f"pre  {s['name']}", fontsize=8)
            a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{args.split}_examples.png"), dpi=100)
    print(f"\nGrafici salvati in {os.path.normpath(out_dir)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--tiles-dir", default="dataset/tiles")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42, help="Deve essere lo stesso del training, per avere lo stesso split")
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--out-dir")
    main(p.parse_args())
