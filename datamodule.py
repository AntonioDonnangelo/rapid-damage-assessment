import os
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import pytorch_lightning as pl
import numpy as np

class xView2Dataset(Dataset):
    def __init__(self, images_dir, targets_dir, transform=None):
        self.images_dir = images_dir
        self.targets_dir = targets_dir
        self.image_files = [f for f in os.listdir(images_dir) if 'post_disaster' in f]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        post_image_path = os.path.join(self.images_dir, self.image_files[idx])
        pre_image_path = post_image_path.replace("post_disaster", "pre_disaster")
        post_target_path = os.path.join(self.targets_dir, self.image_files[idx].replace("post_disaster", "post_disaster_target"))
        pre_target_path = os.path.join(self.targets_dir, self.image_files[idx].replace("post_disaster", "pre_disaster_target"))

        pre_image = Image.open(pre_image_path).convert("RGB")
        post_image = Image.open(post_image_path).convert("RGB")
        post_target = Image.open(post_target_path)
        pre_target = Image.open(pre_target_path)

        if self.transform:
            pre_image = self.transform(pre_image)
            post_image = self.transform(post_image)
            pre_target = torch.tensor(np.array(pre_target), dtype=torch.long)
            post_target = torch.tensor(np.array(post_target), dtype=torch.long)

        return {"pre_image": pre_image, "post_image": post_image, "post_target": post_target, "pre_target": pre_target}

class xView2DataModule(pl.LightningDataModule):
    def __init__(self, train_images_dir, train_targets_dir, batch_size, image_size):
        super().__init__()
        self.train_images_dir = train_images_dir
        self.train_targets_dir = train_targets_dir
        self.batch_size = batch_size
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()
        ])

    def setup(self, stage=None):
        self.train_dataset = xView2Dataset(self.train_images_dir, self.train_targets_dir, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
