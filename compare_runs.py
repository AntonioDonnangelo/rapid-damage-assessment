"""
Confronta piu' esperimenti (es. baseline, augmentation forte, tier3): tabella delle metriche di test
e curve di validazione sovrapposte.

Uso:
    python compare_runs.py lightning_logs/unet6ch/version_0 lightning_logs/aug_strong/version_0 \
        lightning_logs/tier3/version_0 --out results/confronto.png
Stampa una tabella markdown (copiabile nel README) e salva il grafico.
"""
import argparse
import csv
import math
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TEST_COLS = [
    ("score", "Score"),
    ("loc_f1", "F1 loc"),
    ("dmg_f1", "F1 danno"),
    ("f1_no-damage", "no-dmg"),
    ("f1_minor-damage", "minor"),
    ("f1_major-damage", "major"),
    ("f1_destroyed", "destroyed"),
]
CURVES = [
    ("val_score", "Score xView2 (val)"),
    ("val_f1_minor-damage", "F1 minor-damage (val)"),
    ("val_loss", "Loss (val)"),
    ("train_score", "Score xView2 (train)"),
]


def load(log_dir):
    with open(os.path.join(log_dir, "metrics.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    epochs, test = {}, {}
    for r in rows:
        vals = {k: float(v) for k, v in r.items() if v not in ("", None) and k not in ("epoch", "step")}
        if any(k.startswith("test_") for k in vals):
            test.update(vals)
        elif r.get("epoch"):
            epochs.setdefault(int(float(r["epoch"])), {}).update(vals)
    return epochs, test


def label(log_dir):
    parts = os.path.normpath(log_dir).split(os.sep)
    return parts[-2] if len(parts) >= 2 and parts[-1].startswith("version_") else parts[-1]


def main(log_dirs, out, show):
    runs = [(label(d), *load(d)) for d in log_dirs]

    header = "| Esperimento | epoche | best val | " + " | ".join(t for _, t in TEST_COLS) + " |"
    print(header)
    print("|" + "---|" * (3 + len(TEST_COLS)))
    for name, epochs, test in runs:
        vs = [e.get("val_score") for e in epochs.values() if "val_score" in e]
        best = f"{max(vs):.3f}" if vs else "-"
        cells = [f"{test[f'test_{k}']:.3f}" if f"test_{k}" in test else "-" for k, _ in TEST_COLS]
        print(f"| {name} | {len(epochs)} | {best} | " + " | ".join(cells) + " |")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.ravel(), CURVES):
        for name, epochs, _ in runs:
            xs = sorted(e for e in epochs if col in epochs[e])
            if xs:
                ax.plot(xs, [epochs[e][col] for e in xs], "-o", markersize=3, label=name)
        ax.set_title(title)
        ax.set_xlabel("epoca")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\nSalvato {out}")
    if show:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log_dirs", nargs="+")
    p.add_argument("--out", default="results/confronto.png")
    p.add_argument("--no-show", action="store_true")
    a = p.parse_args()
    main(a.log_dirs, a.out, not a.no_show)
