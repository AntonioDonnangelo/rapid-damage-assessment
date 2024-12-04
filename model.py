from pytorch_lightning import Trainer
from datamodule import xView2DataModule  #StratifiedSampler
from segmentation_prova import UNetModel
import torch

# Configura il DataModule con stratified sampling
data_module = xView2DataModule(
    images_dir="dataset/slices_data/sliced_images",   # Percorso delle immagini
    targets_dir="dataset/slices_data/sliced_targets", # Percorso dei target
    batch_size=16,                                    # Dimensione del batch
    image_size=(256, 256),                            # Dimensione delle immagini
    split_ratios=(0.8, 0.1, 0.1),                     # Proporzioni train/val/test
    seed=42                                           # Per la riproducibilità
)

# Configura il modello UNet
model = UNetModel(num_classes=5)  # 5 classi: "Background", "No damage", ecc.

# Inizializza il trainer di PyTorch Lightning
trainer = Trainer(
    precision="16-mixed",            # Mixed precision training per efficienza
    profiler="advanced",     # Profilazione avanzata per monitorare le prestazioni
    max_epochs=12,           # Numero massimo di epoche
    accelerator="gpu",       # Usa accelerazione GPU
    devices=1                # Numero di GPU da usare
)

# Avvia l'addestramento
trainer.fit(model, data_module)

# Avvia val e test
trainer.validate(model, data_module)
trainer.test(model, data_module)


# Salva il modello completo
model_path = "unet_model.pth"
torch.save(model, model_path)
print(f"Model saved to {model_path}")
