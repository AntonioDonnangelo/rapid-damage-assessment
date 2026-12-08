"""
Training, validazione e test della U-Net per il danno agli edifici (xBD).

Uso:
    python model.py --tiles-dir dataset/tiles --epochs 30 --batch-size 12
Per una prova veloce (poche batch, controlla che tutto giri):
    python model.py --fast-dev-run
"""
import argparse

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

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
    )
    model = UNetModel(num_classes=5, in_channels=6, encoder_name=args.encoder, lr=args.lr)

    checkpoint = ModelCheckpoint(monitor="val_score", mode="max", filename="best-{epoch}-{val_score:.3f}", save_last=True)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        precision="16-mixed",
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint, EarlyStopping(monitor="val_score", mode="max", patience=8), LearningRateMonitor()],
        fast_dev_run=args.fast_dev_run,
    )
    trainer.fit(model, data_module)
    if args.fast_dev_run:
        return
    # test sui pesi migliori in validazione, non su quelli dell'ultima epoca
    trainer.test(model, data_module, ckpt_path="best")
    print(f"Miglior checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles-dir", default="dataset/tiles")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--encoder", default="resnet50")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast-dev-run", action="store_true")
    main(p.parse_args())
