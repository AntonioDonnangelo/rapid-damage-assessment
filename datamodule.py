import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
import pytorch_lightning as pl
import logging

# Configure logging
logging.basicConfig(
    filename="dataset_preparation.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

class xView2Dataset(Dataset):
    def __init__(self, images_dir, targets_dir, transform=None):
        self.images_dir = images_dir
        self.targets_dir = targets_dir
        self.image_files = [f for f in os.listdir(images_dir)]
        self.target_files = [f for f in os.listdir(targets_dir)]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.images_dir, self.image_files[idx])
        target_path = os.path.join(self.targets_dir, self.target_files[idx])
        image = Image.open(image_path).convert("RGB")
        target = Image.open(target_path)

        if self.transform:
            image = self.transform(image)
            target = torch.tensor(np.array(target), dtype=torch.long)

        return {"input": image, "target": target}


class xView2DataModule(pl.LightningDataModule):
    def __init__(self, images_dir, targets_dir, batch_size, image_size, split_ratios=(0.8, 0.1, 0.1), seed=42):
        super().__init__()
        self.images_dir = images_dir
        self.targets_dir = targets_dir
        self.batch_size = batch_size
        self.image_size = image_size
        self.split_ratios = split_ratios
        self.seed = seed
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()
        ])

    def setup(self, stage=None):
        logging.info("Setting up datasets...")
        full_dataset = xView2Dataset(self.images_dir, self.targets_dir, transform=self.transform)

        # Calculate split sizes
        dataset_size = len(full_dataset)
        train_size = int(self.split_ratios[0] * dataset_size)
        val_size = int(self.split_ratios[1] * dataset_size)
        test_size = dataset_size - train_size - val_size

        # Perform random split
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(self.seed)
        )

        logging.info(f"Dataset sizes - Train: {train_size}, Val: {val_size}, Test: {test_size}")

    def train_dataloader(self):
        logging.info("Creating train DataLoader.")
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        logging.info("Creating validation DataLoader.")
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def test_dataloader(self):
        logging.info("Creating test DataLoader.")
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)
