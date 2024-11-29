from pytorch_lightning import Trainer
from datamodule import xView2DataModule
from segmentation import UNetModel

# Configura il DataModule e il modello
data_module = xView2DataModule(
    train_images_dir="dataset\slices_data\sliced_images",
    train_targets_dir="dataset\slices_data\sliced_targets",
    batch_size=32,
    image_size=(256, 256)
)
model = UNetModel(num_classes=5)

# Inizializza il trainer
trainer = Trainer(precision=16, profiler="advanced", max_epochs=10, accelerator="gpu", devices=1)

# Avvia l'addestramento
trainer.fit(model, data_module)

# Salva il modello addestrato
trainer.save_checkpoint("unet_model_256_doppia.ckpt")
