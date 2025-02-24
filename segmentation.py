import torch
torch.set_float32_matmul_precision('high')

import torch.nn as nn
import pytorch_lightning as pl
import segmentation_models_pytorch as smp  
import torch.nn.functional as F
from segmentation_models_pytorch.losses import DiceLoss

class UNetModel(pl.LightningModule):
    def __init__(self, num_classes):
        super().__init__()
        self.model = smp.Unet(encoder_name="resnet50", in_channels=3, classes=num_classes)
        self.criterion = DiceLoss(mode='multiclass')

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        image = batch["input"]
        target = batch["target"]
        preds = self(image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        image = batch["input"]
        target = batch["target"]
        preds = self(image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def test_step(self, batch, batch_idx):
        image = batch["input"]
        target = batch["target"]
        preds = self(image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
