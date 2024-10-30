from icecream import ic
from models.models import UNet, PAN
from pytorch_lightning import Trainer, callbacks, loggers, seed_everything
from pytorch_lightning.plugins import DDPPlugin
import hydra
import utils
import torch
from omegaconf import DictConfig
from data.airs.airs import AIRSDataModule
from data.obstructions.obstructions import ObstructionsDataModule


@hydra.main(config_path='./configs', config_name='config')
def train(cfg: DictConfig) -> None:
	utils.convert_paths_to_original_cwd(cfg.dataset)
	seed_everything(cfg.seed, workers=True)

	model = None
	if cfg.model.arch == 'UNet':
		ic(cfg.model.arch)
		model = UNet(cfg.model, cfg.dataset.n_classes)
	if cfg.model.arch == 'PAN':
		ic(cfg.model.arch)
		model = PAN(cfg.model, cfg.dataset.n_classes)
	
	datamodule = None
	if cfg.dataset.name == 'airs':
		datamodule = AIRSDataModule(cfg.dataset, cfg.train_conf, cfg.test_conf)
	if cfg.dataset.name in ['obstructions', 'obstructions_multiclass']:
		datamodule = ObstructionsDataModule(cfg.dataset, cfg.train_conf, cfg.test_conf)

	checkpoint_callback = callbacks.ModelCheckpoint(monitor="val_loss",save_weights_only=True,filename="model")
	precision = 16 if torch.cuda.is_available() else 64
	gpus = torch.cuda.device_count() if torch.cuda.is_available() else None
	strategy = DDPPlugin(find_unused_parameters=False) if torch.cuda.is_available() else None

	trainer = Trainer(
		precision=precision,
		max_epochs=cfg.train_conf.epochs,
		callbacks=[checkpoint_callback],
		gpus=gpus,
		strategy=strategy,
		logger=loggers.TensorBoardLogger("logs/")
	)
	
	trainer.fit(model, datamodule)


if __name__ == '__main__':
	train()
