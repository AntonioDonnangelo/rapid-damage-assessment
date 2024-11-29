import torch
torch.set_float32_matmul_precision('high')

import torch.nn as nn
import pytorch_lightning as pl
import segmentation_models_pytorch as smp  

class UNetModel(pl.LightningModule):
    def __init__(self, num_classes):
        super().__init__()
        self.model = smp.Unet(encoder_name="resnet34", in_channels=3, classes=num_classes)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        post_image = batch["post_image"]
        target = batch["post_target"]
        preds = self(post_image)
        loss = nn.CrossEntropyLoss()(preds, target)
        self.log("train_loss", loss)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
