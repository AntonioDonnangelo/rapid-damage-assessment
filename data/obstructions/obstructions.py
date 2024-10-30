from collections import defaultdict
import numpy as np
import cv2
import utils
from tqdm import tqdm
from pathlib import Path
from icecream import ic
import json
from typing import Optional
from glob import glob
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
from omegaconf import DictConfig
import albumentations as A
import multiprocessing

OBSTRUCTIONS_CLASSES = {
	'unknown': (0, [0,0,255]),
	'skylight': (1, [0,255,0]),
	'satellite': (2, [0,255,255]),
	'chimney': (3, [255,0,0]),
	'fan': (4, [255,0,255])
}


def get_annotations(src_directory: str):
	with open(f'{src_directory}annotations.json', 'r') as raw_annotations:
		images_annotations = json.loads(raw_annotations.readline())

	images_polygons = {}
	for image_annotation in images_annotations.values():
		image_name = image_annotation['filename']
		regions = defaultdict(list)
		for region in image_annotation['regions']:
			shape = region['shape_attributes']
			coords = [list(point) for point in zip(shape['all_points_x'], shape['all_points_y'])]
			obstruction_class = region['region_attributes']['obstructions'] if region['region_attributes']['obstructions'] in OBSTRUCTIONS_CLASSES.keys() else 'unknown'
			regions[obstruction_class].append(np.array(coords))
		images_polygons[image_name] = regions
	return images_polygons


def generate_masks(src_directory: str, binary: False):
	images_polygons = get_annotations(src_directory)
	ic(binary)
	for image_name, image_polygons_dict in tqdm(images_polygons.items()):
		image_shape = cv2.imread(f'{src_directory}images/{image_name}').shape[:2]

		mask_shape = image_shape if binary else image_shape + (3,)
		obstructions_mask = np.zeros(mask_shape, dtype=np.uint8)
		for obstructions_class, (_, color)  in OBSTRUCTIONS_CLASSES.items():
			color = 255 if binary else color
			obstructions_mask = cv2.fillPoly(obstructions_mask, image_polygons_dict[obstructions_class], color=color)

		ic(obstructions_mask.shape)
		cv2.imwrite(f'{src_directory}masks/{image_name}', obstructions_mask)

def OHE2RGB(ohe):
	labels = ohe.argmax(-1)
	rgb = np.zeros((*labels.shape, 3))
	for label, color in OBSTRUCTIONS_CLASSES.values():
		rgb[labels == label] = color
	return rgb

def RGB2OHE(image: np.ndarray):
	ohe_len = len(OBSTRUCTIONS_CLASSES)
	ohe = np.zeros((*image.shape[:2], ohe_len))
	for label, color in OBSTRUCTIONS_CLASSES.values():
		color_matrix = np.tile(color, (*image.shape[:-1],1))
		color_ohe = np.zeros(ohe_len)
		color_ohe[label] = 1
		ohe[np.all(image == color_matrix, axis=-1)] = color_ohe
	return ohe

def RGB2Binary(image: np.ndarray):
	binary = np.zeros(image.shape[:2])
	binary[np.all(image != [0,0,0], axis=-1)] = 1
	return binary

def make_dataset(src_directory: str, dst_directory: str, img_size: int, src_LoD: int, dst_LoD: int, ):
	if not Path(src_directory + 'masks/').exists():
			Path(src_directory + 'masks/').mkdir(parents=True)
			binary = not 'multiclass' in src_directory
			generate_masks(src_directory, binary)
	
	processes = []
	for filename in tqdm(glob(f'{src_directory}/images/*.tif')):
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
	image = cv2.imread(image_path)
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
	mask_path = Path(f'{src_directory}masks/{name}').as_posix()
	mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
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
		submask_path = Path(f'{dst_directory}masks/{stem}_{i}.png').as_posix()
		cv2.imwrite(submask_path, submask)
	return


class ObstructionsDataModule(pl.LightningDataModule):
	def __init__(self, dataset_conf: DictConfig, train_conf: DictConfig, test_conf: DictConfig):
		super().__init__()
		self.dataset_conf = dataset_conf
		self.train_conf = train_conf
		self.test_conf = test_conf

	def prepare_data(self) -> None:
		ic(self.dataset_conf.train_path)
		if not Path(self.dataset_conf.train_path).exists():
			Path(self.dataset_conf.train_path + 'images/').mkdir(parents=True)
			Path(self.dataset_conf.train_path + 'masks/').mkdir(parents=True)
			make_dataset(self.dataset_conf.train_raw_path, self.dataset_conf.train_path, self.dataset_conf.image_size, self.dataset_conf.level_of_detail, self.train_conf.required_level_of_detail)
		if Path(self.dataset_conf.test_raw_path).exists() and not Path(self.dataset_conf.test_path).exists():
			Path(self.dataset_conf.test_path + 'images/').mkdir(parents=True)
			Path(self.dataset_conf.test_path + 'masks/').mkdir(parents=True)
			make_dataset(self.dataset_conf.test_raw_path, self.dataset_conf.test_path, self.dataset_conf.image_size, self.dataset_conf.level_of_detail, self.train_conf.required_level_of_detail)

		return

	def setup(self, stage: Optional[str] = None):
		if stage in (None, 'fit'):
			train_full = ObstructionsDataset(self.dataset_conf.train_path, self.train_conf)
			train_full_len = len(train_full)
			train_val_split = self.train_conf.train_val_split
			train_len = int(train_full_len * train_val_split)
			train_val_split_lenghts = [train_len, train_full_len - train_len]
			ic(train_val_split_lenghts)
			self.train_dataset, self.val_dataset = random_split(train_full, train_val_split_lenghts)

		if stage in (None, 'test'):
			self.test_dataset = ObstructionsDataset(self.dataset_conf.test_path, self.train_conf)

	def train_dataloader(self) -> DataLoader:
		return DataLoader(self.train_dataset, pin_memory=True, batch_size=self.train_conf.batch_size, num_workers=4)

	def val_dataloader(self) -> DataLoader:
		return DataLoader(self.val_dataset, pin_memory=True, batch_size=self.train_conf.validation_batch_size, num_workers=4)

	def test_dataloader(self) -> DataLoader:
		return DataLoader(self.test_dataset, pin_memory=True, batch_size=self.test_conf.batch_size, num_workers=4)


class ObstructionsDataset(Dataset):
	def __init__(self, root: str, train_conf: DictConfig):
		super().__init__()
		if root[-1] != '/':
			root = root + '/'
		self.images_path = root + 'images/'
		self.masks_path = root + 'masks/'
		self.binary = not 'multiclass' in root

		self.in_memory = train_conf.in_memory

		self.transform = A.Compose([
			#A.Rotate(interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
			A.Affine(rotate=(-360, 360), shear=(-30,30)),
			A.RandomBrightnessContrast(),    
    		A.RandomGamma()
		])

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
			mask =  cv2.imread(self.masks_path + image_filename, cv2.IMREAD_UNCHANGED)#.astype(np.float32)

		image = cv2.normalize(image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
		mask = cv2.normalize(mask, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

		image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

		mask = mask if self.binary else RGB2OHE(mask)

		transformed = self.transform(image=image, mask=mask)
		image = transformed['image'].transpose(2, 0, 1)
		mask = transformed['mask']

		return image, mask

	def __len__(self):
		return len(self.images_filenames)
