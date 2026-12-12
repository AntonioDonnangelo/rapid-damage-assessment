import pytorch_lightning as pl
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from segmentation_models_pytorch.losses import DiceLoss

from datamodule import IGNORE_INDEX

torch.set_float32_matmul_precision("high")

CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]


def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn).clamp(min=1)


def xview2_scores(cm):
    """Metriche stile xView2 da una matrice di confusione 5x5 (righe = verita', colonne = predizione).
    - loc_f1: edificio (classi 1-4) contro sfondo
    - dmg_f1: media armonica delle F1 per classe di danno, calcolata sui pixel che sono edifici
    - score:  0.3 * loc_f1 + 0.7 * dmg_f1
    """
    cm = cm.double()
    tp_b = cm[1:, 1:].sum()
    fp_b = cm[0, 1:].sum()
    fn_b = cm[1:, 0].sum()
    loc_f1 = f1_from_counts(tp_b, fp_b, fn_b)

    b = cm[1:, 1:]  # solo pixel che sono edifici nella verita'
    gt_building = cm[1:, :]
    per_class = []
    for c in range(4):
        tp = b[c, c]
        fp = b[:, c].sum() - tp
        fn = gt_building[c].sum() - tp
        per_class.append(f1_from_counts(tp, fp, fn))
    per_class = torch.stack(per_class)
    dmg_f1 = 4 / (1 / per_class.clamp(min=1e-6)).sum()
    return {
        "loc_f1": loc_f1,
        "dmg_f1": dmg_f1,
        "score": 0.3 * loc_f1 + 0.7 * dmg_f1,
        **{f"f1_{CLASS_NAMES[c + 1]}": per_class[c] for c in range(4)},
    }


class UNetModel(pl.LightningModule):
    def __init__(
        self,
        num_classes=5,
        in_channels=6,
        encoder_name="resnet50",
        encoder_weights="imagenet",
        lr=1e-4,
        class_weights=(0.5, 1.0, 3.0, 2.0, 2.0),
    ):
        super().__init__()
        self.save_hyperparameters()
        # in_channels=6 (pre + post): smp adatta il primo layer dei pesi ImageNet
        self.model = smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=in_channels, classes=num_classes)
        self.dice = DiceLoss(mode="multiclass", ignore_index=IGNORE_INDEX)
        self.ce = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float), ignore_index=IGNORE_INDEX)
        # una matrice di confusione per fase, azzerata a inizio epoca
        self.cm = {s: torch.zeros(num_classes, num_classes, dtype=torch.long) for s in ("train", "val", "test")}

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        logits = self(batch["input"])
        target = batch["target"]
        loss = self.dice(logits, target) + self.ce(logits.float(), target)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        # matrice di confusione anche sul train, per confrontare train e val (overfitting)
        n = self.hparams.num_classes
        with torch.no_grad():
            pred = logits.argmax(1)
            valid = target != IGNORE_INDEX
            idx = target[valid] * n + pred[valid]
            self.cm[stage] += torch.bincount(idx, minlength=n * n).view(n, n)
        return loss

    def _reset(self, stage):
        self.cm[stage] = torch.zeros_like(self.cm[stage], device=self.device)

    def _log_scores(self, stage):
        for k, v in xview2_scores(self.cm[stage]).items():
            self.log(f"{stage}_{k}", v.float(), prog_bar=k == "score")

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def on_train_epoch_start(self):
        self._reset("train")

    def on_validation_epoch_start(self):
        self._reset("val")

    def on_test_epoch_start(self):
        self._reset("test")

    def on_train_epoch_end(self):
        self._log_scores("train")

    def on_validation_epoch_end(self):
        self._log_scores("val")

    def on_test_epoch_end(self):
        self._log_scores("test")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.trainer.max_epochs)
        return {"optimizer": opt, "lr_scheduler": sched}
