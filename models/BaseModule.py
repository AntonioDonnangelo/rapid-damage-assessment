import torch
import pytorch_lightning as pl
from omegaconf import DictConfig
from segmentation_models_pytorch.losses import DiceLoss
from segmentation_models_pytorch.metrics import get_stats, iou_score
from icecream import ic

class BaseModule(pl.LightningModule):
	def __init__(self, model_conf: DictConfig, n_classes: int):
		super().__init__()
		self.save_hyperparameters()
		self.n_channels = model_conf.n_channels
		self.encoder = model_conf.encoder
		self.n_classes = n_classes
		self.mode = 'binary' if self.n_classes == 1 else 'multilabel'
		self.loss = DiceLoss(self.mode)

	def forward(self, x):
		return self.model(x)
	
	def configure_optimizers(self):
		optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
		return optimizer

	def training_step(self, batch, batch_idx):
		image, mask = batch
		predicted_mask = self.forward(image)
		
		loss = self.loss(predicted_mask.squeeze(), mask)
		self.log('train_loss', loss, on_step=False, on_epoch=True)
		
		tp, fp, fn, tn = get_stats(predicted_mask.squeeze(), mask, mode=self.mode, threshold=0.5)
		metric = iou_score(tp, fp, fn, tn)
		self.log('train_metric', metric, on_step=False, on_epoch=True)
		
		return loss
		
	def validation_step(self, batch, batch_idx):
		image, mask = batch
		predicted_mask = self.forward(image)
		
		loss = self.loss(predicted_mask.squeeze(), mask)
		self.log('val_loss', loss, on_step=False, on_epoch=True)
		
		tp, fp, fn, tn = get_stats(predicted_mask.squeeze(), mask, mode=self.mode, threshold=0.5)
		metric = iou_score(tp, fp, fn, tn)
		self.log('val_metric', metric, on_step=False, on_epoch=True)
		
		return loss

	def test_step(self, batch, batch_idx):
		image, mask = batch
		predicted_mask = self.forward(image)
		
		loss = self.loss(predicted_mask.squeeze(), mask)
		self.log('test_loss', loss, on_step=False, on_epoch=True)
		
		tp, fp, fn, tn = get_stats(predicted_mask.squeeze(), mask, mode=self.mode, threshold=0.5)
		metric = iou_score(tp, fp, fn, tn)
		self.log('test_metric', metric, on_step=False, on_epoch=True)
		
		return loss
