from icecream import ic
from omegaconf import DictConfig
from models.BaseModule import BaseModule
import segmentation_models_pytorch as smp


class UNet(BaseModule):
	def __init__(self, model_conf: DictConfig, n_classes: int):
		super().__init__(model_conf, n_classes)

		self.model = smp.Unet(
			encoder_name=self.encoder,
			encoder_weights=None,
			in_channels=self.n_channels,
			classes=self.n_classes
			)


class PAN(BaseModule):
	def __init__(self, model_conf: DictConfig, n_classes: int):
		super().__init__(model_conf, n_classes)

		self.model = smp.PAN(
			encoder_name=self.encoder,
			encoder_weights=None,
			in_channels=self.n_channels,
			classes=self.n_classes
			)
