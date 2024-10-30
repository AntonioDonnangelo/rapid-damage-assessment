import hydra
import numpy as np
from pathlib import Path
from omegaconf import DictConfig


def convert_paths_to_original_cwd(cfg: DictConfig) -> None:
	original_cwd = hydra.utils.get_original_cwd()
	for key in cfg.keys():
		if isinstance(cfg[key], DictConfig):
			convert_paths_to_original_cwd(cfg[key])
		elif 'path' in key:
			cfg[key] = Path(original_cwd + cfg[key]).as_posix() + '/'


def split_image(image: np.ndarray, img_size: int):
	subimages = []
	for i in range(0, image.shape[0] - img_size + 1, img_size):
		for j in range(0, image.shape[1] - img_size + 1, img_size):
			subimages.append(image[i:i + img_size, j:j + img_size])
	return subimages
