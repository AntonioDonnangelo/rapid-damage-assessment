import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedShuffleSplit
import pytorch_lightning as pl
from tqdm import tqdm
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


class StratifiedSampler:
    @staticmethod
    def stratify(dataset, split_ratios, seed=42):
        """Stratify the dataset based on the dominant class, excluding class `0` (background)."""
        logging.info("Starting stratified sampling")
        targets = []
        valid_indices = []

        # Extract dominant class, ignoring background (0)
        for idx in tqdm(range(len(dataset)), desc="Extracting targets for stratification"):
            sample = dataset[idx]
            # Flatten the target array and exclude `0`
            flattened = sample["post_target"].numpy().flatten()
            non_zero_values = flattened[flattened != 0]
            
            if len(non_zero_values) > 0:  # If there are classes other than `0`
                unique, counts = np.unique(non_zero_values, return_counts=True)
                dominant_class = unique[np.argmax(counts)]  # Find the class with the max count
                targets.append(dominant_class)
                valid_indices.append(idx)  # Track valid sample index
            else:
                logging.debug(f"Sample {idx} contains only background and is excluded.")

        logging.info(f"Filtered {len(valid_indices)} valid samples with non-background dominant classes.")

        # Perform stratified split
        sss = StratifiedShuffleSplit(n_splits=1, test_size=split_ratios[1] + split_ratios[2], random_state=seed)
        train_idx, temp_idx = next(sss.split(np.zeros(len(targets)), targets))

        # Map back to original dataset indices
        train_idx = [valid_indices[i] for i in train_idx]
        temp_idx = [valid_indices[i] for i in temp_idx]

        logging.info(f"Train size: {len(train_idx)}, Temp size (Val+Test): {len(temp_idx)}")

        # Further split into validation and test
        val_size = split_ratios[1] / (split_ratios[1] + split_ratios[2])
        sss_temp = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        val_idx, test_idx = next(sss_temp.split(np.zeros(len(temp_idx)), [targets[valid_indices.index(i)] for i in temp_idx]))

        # Map back to original dataset indices
        val_idx = [temp_idx[i] for i in val_idx]
        test_idx = [temp_idx[i] for i in test_idx]

        logging.info(f"Validation size: {len(val_idx)}, Test size: {len(test_idx)}")
        return train_idx, val_idx, test_idx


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

        # Apply stratified sampling
        train_idx, val_idx, test_idx = StratifiedSampler.stratify(full_dataset, self.split_ratios, seed=self.seed)

        logging.info(f"Dataset sizes - Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

        # Create subsets
        self.train_dataset = Subset(full_dataset, train_idx)
        self.val_dataset = Subset(full_dataset, val_idx)
        self.test_dataset = Subset(full_dataset, test_idx)

        logging.info("Dataset setup completed.")

    def train_dataloader(self):
        logging.info("Creating train DataLoader.")
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        logging.info("Creating validation DataLoader.")
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def test_dataloader(self):
        logging.info("Creating test DataLoader.")
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)
