import numpy as np
import cv2
import utils
from tqdm import tqdm
from pathlib import Path
from icecream import ic
from typing import Optional
from glob import glob
import tifffile as tiff
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
from omegaconf import DictConfig
import multiprocessing



def make_dataset(src_directory: str, dst_directory: str, img_size: int, src_LoD: int, dst_LoD: int, ):
	processes = []
	for filename in tqdm(glob(f'{src_directory}/images/*.png')):
		p = multiprocessing.Process(target=process_image, args=(filename, src_directory, dst_directory, img_size, src_LoD, dst_LoD))
		p.start()
		processes.append(p)

	for p in processes:
		p.join()
	return

	
def process_image(filename: str, src_directory: str, dst_directory: str, img_size: int, src_LoD: int, dst_LoD: int, ):
	filename = Path(filename).as_posix()
	name = Path(filename).name
	stem = Path(filename).stem

	# read image
	image_path = Path(f'{src_directory}images/{name}').as_posix()
	image = tiff.imread(image_path)
	# convert original Level of Detail to required Level of Detail
	scale = dst_LoD - src_LoD
	width = int(image.shape[1] * (2 ** scale))
	height = int(image.shape[0] * (2 ** scale))
	dim = (width, height)
	image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
	# split image in smaller chunks
	subimages = utils.split_image(image, img_size)
	# save images
	for i, subimage in enumerate(subimages):
		subimage_path = Path(f'{dst_directory}images/{stem}_{i}.png').as_posix()
		cv2.imwrite(subimage_path, subimage)

	# read mask
	mask_path = Path(f'{src_directory}targets/{name}').as_posix()
	mask = tiff.imread(mask_path)
	# convert original Level of Detail to required Level of Detail
	scale = dst_LoD - src_LoD
	width = int(mask.shape[1] * (2 ** scale))
	height = int(mask.shape[0] * (2 ** scale))
	dim = (width, height)
	mask = cv2.resize(mask, dim, interpolation=cv2.INTER_NEAREST)
	# split mask in smaller chunks
	submasks = utils.split_image(mask, img_size)
	# save masks
	for i, submask in enumerate(submasks):
		submask_path = Path(f'{dst_directory}targets/{stem}_{i}.png').as_posix()
		cv2.imwrite(submask_path, submask)

	return


class AIRSDataModule(pl.LightningDataModule):
	def __init__(self, dataset_conf: DictConfig, train_conf: DictConfig, test_conf: DictConfig):
		super().__init__()
		self.dataset_conf = dataset_conf
		self.train_conf = train_conf
		self.test_conf = test_conf

	def prepare_data(self) -> None:
		ic(self.dataset_conf.train_path)
		if not Path(self.dataset_conf.train_path).exists():
			Path(self.dataset_conf.train_path + 'images/').mkdir(parents=True)
			Path(self.dataset_conf.train_path + 'targets/').mkdir(parents=True)
			make_dataset(self.dataset_conf.train_raw_path, self.dataset_conf.train_path, self.dataset_conf.image_size, self.dataset_conf.level_of_detail, self.train_conf.required_level_of_detail)
		if Path(self.dataset_conf.test_raw_path).exists() and not Path(self.dataset_conf.test_path).exists():
			Path(self.dataset_conf.test_path + 'images/').mkdir(parents=True)
			Path(self.dataset_conf.test_path + 'targets/').mkdir(parents=True)
			make_dataset(self.dataset_conf.test_raw_path, self.dataset_conf.test_path, self.dataset_conf.image_size, self.dataset_conf.level_of_detail, self.train_conf.required_level_of_detail)

		return

	def setup(self, stage: Optional[str] = None):
		if stage in (None, 'fit'):
			train_full = AIRSDataset(self.dataset_conf.train_path, self.train_conf)
			train_full_len = len(train_full)
			train_val_split = self.train_conf.train_val_split
			train_len = int(train_full_len * train_val_split)
			train_val_split_lenghts = [train_len, train_full_len - train_len]
			ic(train_val_split_lenghts)
			self.train_dataset, self.val_dataset = random_split(train_full, train_val_split_lenghts)

		if stage in (None, 'test'):
			self.test_dataset = AIRSDataset(self.dataset_conf.test_path, self.train_conf)

	def train_dataloader(self) -> DataLoader:
		return DataLoader(self.train_dataset, pin_memory=True, batch_size=self.train_conf.batch_size, num_workers=4)

	def val_dataloader(self) -> DataLoader:
		return DataLoader(self.val_dataset, pin_memory=True, batch_size=self.train_conf.validation_batch_size, num_workers=4)

	def test_dataloader(self) -> DataLoader:
		return DataLoader(self.test_dataset, pin_memory=True, batch_size=self.test_conf.batch_size, num_workers=4)


class AIRSDataset(Dataset):
	def __init__(self, root: str, train_conf: DictConfig):
		super().__init__()
		if root[-1] != '/':
			root = root + '/'
		self.images_path = root + 'images/'
		self.masks_path = root + 'targets/'

		self.in_memory = train_conf.in_memory

		self.images_filenames = sorted([Path(fname).name for fname in glob(self.images_path + '*.png')])

		if self.in_memory:
			self.images = np.stack([cv2.imread(self.images_path + image_filename).astype(np.float32) for image_filename in self.images_filenames])
			self.masks = np.stack([cv2.imread(self.masks_path + image_filename, cv2.IMREAD_UNCHANGED).astype(np.float32) for image_filename in self.images_filenames])

	def __getitem__(self, idx: int):

		if self.in_memory:
			image = self.images[idx]
			mask = self.masks[idx]
		else:
			image_filename = self.images_filenames[idx]
			image = cv2.imread(self.images_path + image_filename).astype(np.float32)
			mask = cv2.imread(self.masks_path + image_filename, cv2.IMREAD_UNCHANGED).astype(np.float32)

		image = cv2.normalize(image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
		mask = cv2.normalize(mask, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

		image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)

		return image, mask

	def __len__(self):
		return len(self.images_filenames)
