"""
Training, validazione e test della U-Net per il danno agli edifici (xBD).

Uso:
    python model.py --tiles-dir dataset/tiles --epochs 30 --batch-size 12
Esperimenti (stesso val/test del baseline, cambia solo il train):
    python model.py --run-name aug_strong --aug strong
    python model.py --run-name tier3 --extra-tiles-dir dataset/tiles_tier3
    python model.py --run-name tier3_aug_strong --aug strong --extra-tiles-dir dataset/tiles_tier3
Per una prova veloce (poche batch, controlla che tutto giri):
    python model.py --fast-dev-run
"""
import argparse

import pytorch_lightning as pl
import csv
import os

from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

from datamodule import xView2DataModule
from segmentation import UNetModel


def main(args):
    pl.seed_everything(args.seed, workers=True)
    data_module = xView2DataModule(
        tiles_dir=args.tiles_dir,
        batch_size=args.batch_size,
        split_ratios=(0.8, 0.1, 0.1),
        seed=args.seed,
        num_workers=args.num_workers,
        augment=args.aug,
        extra_tiles_dirs=args.extra_tiles_dir,
        extra_nodamage_frac=args.extra_nodamage_frac,
    )
    model = UNetModel(
        num_classes=5,
        in_channels=6,
        encoder_name=args.encoder,
        encoder_weights=None if args.no_pretrained else "imagenet",
        lr=args.lr,
    )

    # metriche per epoca in lightning_logs/<run>/version_X/metrics.csv (+ TensorBoard)
    csv_logger = CSVLogger("lightning_logs", name=args.run_name)
    loggers = [csv_logger]
    try:  # TensorBoard e' opzionale (pip install tensorboard)
        import tensorboard  # noqa: F401

        loggers.append(TensorBoardLogger("lightning_logs", name=args.run_name, version=csv_logger.version))
    except ImportError:
        pass

    checkpoint = ModelCheckpoint(monitor="val_score", mode="max", filename="best-{epoch}-{val_score:.3f}", save_last=True)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        precision="16-mixed",
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint, EarlyStopping(monitor="val_score", mode="max", patience=8), LearningRateMonitor()],
        fast_dev_run=args.fast_dev_run,
        logger=loggers,
        log_every_n_steps=10,
    )
    data_module.setup()
    if not args.fast_dev_run:
        save_splits(data_module, csv_logger.log_dir)
    trainer.fit(model, data_module)
    if args.fast_dev_run:
        return
    # test sui pesi migliori in validazione, non su quelli dell'ultima epoca
    trainer.test(model, data_module, ckpt_path="best")
    print(f"Miglior checkpoint: {checkpoint.best_model_path}")
    print(f"Metriche: {os.path.join(csv_logger.log_dir, 'metrics.csv')}")
    print(f"Grafici:  python plot_metrics.py {csv_logger.log_dir}")


def save_splits(dm, log_dir):
    """Salva quali tile sono finiti in train/val/test, per poter riprodurre e analizzare i risultati."""
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "splits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "split"])
        for split, ds in (("train", dm.train_dataset), ("val", dm.val_dataset), ("test", dm.test_dataset)):
            w.writerows((name, split) for name in ds.tile_names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles-dir", default="dataset/tiles")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--encoder", default="resnet50")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default="unet6ch", help="Nome dell'esperimento (sottocartella di lightning_logs)")
    p.add_argument("--aug", choices=["none", "basic", "strong"], default="basic",
                   help="basic = flip/rot90 (baseline); strong = + zoom, colore separato pre/post, shift pre")
    p.add_argument("--extra-tiles-dir", nargs="*", default=[],
                   help="Cartelle di tile aggiunte solo al train (es. dataset/tiles_tier3)")
    p.add_argument("--extra-nodamage-frac", type=float, default=1.0,
                   help="Frazione dei tile extra senza danni da tenere (1.0 = tutti)")
    p.add_argument("--no-pretrained", action="store_true", help="Encoder senza pesi ImageNet")
    p.add_argument("--fast-dev-run", action="store_true")
    main(p.parse_args())
