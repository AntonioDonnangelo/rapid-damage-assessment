from pytorch_lightning import Trainer
from datamodule import xView2DataModule  
from segmentation import UNetModel
import torch

# Datamodule configuration
data_module = xView2DataModule(
    images_dir="dataset/slices_data/sliced_images",   # Images path
    targets_dir="dataset/slices_data/sliced_targets", # Targets path
    batch_size=12,                                    
    image_size=(256, 256),                            # Images size
    split_ratios=(0.8, 0.1, 0.1),                     # train/val/test proportion
    seed=42                                           # For reproducibility
)

# UnetModel configuration
model = UNetModel(num_classes=5)  # 5 classes: ""0": "Background", "1": "No damage","2": "Minor damage","3": "Major damage","4": "Destroyed"

# Trainer of PyTorch Lightning
trainer = Trainer(
    precision="16-mixed",            # Mixed precision training for efficientcy
    profiler="advanced",     # To monitor performance
    max_epochs=12,           
    accelerator="gpu",
    devices=1                # Number of GPUs
)

# Start training
trainer.fit(model, data_module)

# Start val and test
trainer.validate(model, data_module)
trainer.test(model, data_module)


# Save the complete model
model_path = "building_damage_detector_UNet_random_split.pth"
torch.save(model, model_path)
print(f"Model saved to {model_path}")
