import os
from glob import glob
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from tqdm import tqdm
import numpy as np

class SliceDataset(Dataset):
    def __init__(self, images_dir, targets_dir, sliced_images_dir, sliced_targets_dir, tile_size=256):
        """
        Args:
            images_dir: dir con le immagini originali.
            targets_dir: dir con i target originali.
            sliced_images_dir: dir per salvare le immagini ritagliate.
            sliced_targets_dir: dir per salvare i target ritagliati.
            tile_size: Dimensione dei tile (256).
        """
        self.images_dir = images_dir
        self.targets_dir = targets_dir
        self.sliced_images_dir = sliced_images_dir
        self.sliced_targets_dir = sliced_targets_dir
        self.tile_size = tile_size
        self.image_files = [f for f in os.listdir(images_dir) if 'post_disaster' in f]
        
        # Crea le dir per i tile, se non esistono
        os.makedirs(sliced_images_dir, exist_ok=True)
        os.makedirs(sliced_targets_dir, exist_ok=True)

    def __len__(self):
        return len(self.image_files)
    
    def slice_and_save_tile(self, img, target, img_name, target_name, i, j, tile_idx):
        # Rimuovi l'estensione .png dai nomi dei file
        img_name_without_extension = os.path.splitext(img_name)[0]
        target_name_without_extension = os.path.splitext(target_name)[0]
        
        # Aggiungi il suffisso disaster_type per distinguere pre e post
        img_tile_path = os.path.join(self.sliced_images_dir, f"{img_name_without_extension}_tile_{tile_idx}.png")
        target_tile_path = os.path.join(self.sliced_targets_dir, f"{target_name_without_extension}_target_tile_{tile_idx}.png")
        
        # Crea i tile e salvali
        img_tile = TF.crop(img, i, j, self.tile_size, self.tile_size)
        target_tile = TF.crop(target, i, j, self.tile_size, self.tile_size)

        # Converte il tile target in array numpy e controlla se contiene edifici
        np_target_tile = np.asarray(target_tile)
        if np.all(np_target_tile == 0):  # Se il tile non contiene edifici, scarta
            return
        
        img_tile.save(img_tile_path)
        target_tile.save(target_tile_path)
        
    def __getitem__(self, idx):
        post_image_path = os.path.join(self.images_dir, self.image_files[idx])
        pre_image_path = post_image_path.replace("post_disaster", "pre_disaster")
        
        post_target_path = os.path.join(self.targets_dir, self.image_files[idx].replace("post_disaster", "post_disaster_target"))
        pre_target_path = os.path.join(self.targets_dir, self.image_files[idx].replace("post_disaster", "pre_disaster_target"))
        
        
        post_target = Image.open(post_target_path)
        pre_target = Image.open(pre_target_path)
        
        np_pre_target = np.unique(np.asarray(pre_target)).argmax()
        np_post_target = np.unique(np.asarray(post_target)).argmax()

        if np.all(np_pre_target == 0) or np.all(np_post_target == 0):
            # Se entrambi i target sono vuoti, non eseguire il slicing e passa all'immagine successiva
            return None

        post_image = Image.open(post_image_path)
        pre_image = Image.open(pre_image_path)
        

        img_h, img_w = post_image.size
        h_indices = list(range(0, img_h, self.tile_size))
        w_indices = list(range(0, img_w, self.tile_size))
        
        tile_idx = 0

        # Ciclo di slicing per i tile
        for i in h_indices:
            for j in w_indices:
                # Tile post-disaster
                self.slice_and_save_tile(post_image, post_target, self.image_files[idx], self.image_files[idx], i, j, tile_idx)
                # Tile pre-disaster
                self.slice_and_save_tile(pre_image, pre_target, self.image_files[idx].replace("post_disaster", "pre_disaster"), self.image_files[idx].replace("post_disaster", "pre_disaster"), i, j, tile_idx)
                
                tile_idx += 1
        
        # Ogni immagine completata
        #tqdm.write(f"Completato slicing di {self.image_files[idx]}")
        
        return {
            'pre_image': TF.to_tensor(pre_image),
            'post_image': TF.to_tensor(post_image),
            'pre_target': TF.to_tensor(pre_target),
            'post_target': TF.to_tensor(post_target)
        }



if __name__ == "__main__":

    images_dir = 'dataset/train/images'  # dir con le immagini pre e post disastro
    targets_dir = 'dataset/train/targets'  # dir con le maschere di building e danni
    sliced_images_dir = 'dataset/slices_data/sliced_images'
    sliced_targets_dir = 'dataset/slices_data/sliced_targets'
    
    # Crea un'istanza del dataset
    dataset = SliceDataset(images_dir, targets_dir, sliced_images_dir, sliced_targets_dir)

    # Loop per creare e salvare i tile, ogni immagine completata aggiorna la barra
    for idx in tqdm(range(len(dataset)), desc="Slicing immagini"):
        dataset[idx]