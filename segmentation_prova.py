import torch
torch.set_float32_matmul_precision('high')

import torch.nn as nn
import pytorch_lightning as pl
import segmentation_models_pytorch as smp  
import torch.nn.functional as F

class UNetModel(pl.LightningModule):
    def __init__(self, num_classes):
        super().__init__()
        self.model = smp.Unet(encoder_name="resnet34", in_channels=3, classes=num_classes)  # Assuming combined pre+post input
        self.criterion = torch.nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        post_image = batch["post_image"]
        target = batch["post_target"]
        preds = self(post_image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        post_image = batch["post_image"]
        target = batch["post_target"]
        preds = self(post_image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss
    
    def test_step(self, batch, batch_idx):
        post_image = batch["post_image"]
        target = batch["post_target"]
        preds = self(post_image)
        loss = self.criterion(preds, target)
        # Log the loss
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss


    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
