"""
Grafici delle metriche di un training, per controllare l'overfitting (train vs val).

Uso:
    python plot_metrics.py lightning_logs/unet6ch/version_0
Salva curves.png nella stessa cartella (e lo mostra se possibile).
"""
import argparse
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import csv
import math

PANELS = [
    ("Loss", "loss"),
    ("Score xView2", "score"),
    ("F1 localizzazione", "loc_f1"),
    ("F1 danno", "dmg_f1"),
]
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def main(log_dir, show):
    with open(os.path.join(log_dir, "metrics.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    # Lightning scrive train e val su righe diverse della stessa epoca: le unisco per epoca
    epochs = {}
    test = {}
    for r in rows:
        vals = {k: float(v) for k, v in r.items() if v not in ("", None) and k not in ("epoch", "step")}
        if any(k.startswith("test_") for k in vals):
            test.update({k: v for k, v in vals.items() if k.startswith("test_")})
            continue
        if r.get("epoch"):
            epochs.setdefault(int(float(r["epoch"])), {}).update(vals)
    xs = sorted(epochs)

    def series(col):
        return [epochs[e].get(col, math.nan) for e in xs]

    def has(col):
        return any(col in epochs[e] for e in xs)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, (title, key) in zip(axes, PANELS):
        for stage, style in (("train", "-o"), ("val", "-s")):
            col = f"{stage}_{key}"
            if has(col):
                ax.plot(xs, series(col), style, label=stage, markersize=3)
        if f"test_{key}" in test:
            ax.axhline(test[f"test_{key}"], color="gray", ls="--", label=f"test ({test[f'test_{key}']:.3f})")
        ax.set_title(title)
        ax.set_xlabel("epoca")
        ax.grid(alpha=0.3)
        ax.legend()

    for ax, stage in zip(axes[4:], ("train", "val")):
        for c in CLASSES:
            col = f"{stage}_f1_{c}"
            if has(col):
                ax.plot(xs, series(col), "-o", label=c, markersize=3)
        ax.set_title(f"F1 per classe ({stage})")
        ax.set_xlabel("epoca")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()

    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    out = os.path.join(log_dir, "curves.png")
    fig.savefig(out, dpi=120)
    print(f"Salvato {out}")
    if show:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log_dir")
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()
    main(a.log_dir, not a.no_show)
