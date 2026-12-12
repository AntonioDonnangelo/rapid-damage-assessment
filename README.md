## Building damage assessment from satellite and aerial imagery
### Internship project - GeniusLoci
#### Master in Big Data & AI - University of Pisa

## At a glance

A deep learning model that takes **two satellite images of the same area (before and after an event)**, finds every building and estimates its **damage level** on 4 classes (none, minor, major, destroyed), pixel by pixel.

- **Trained on xBD/xView2** (natural disasters: hurricanes, wildfires, floods, earthquakes): **xView2 score 0.713** on the test set, with F1 0.85 at finding buildings and F1 0.80 at recognising destroyed ones.
- **Applied to an unseen setting: the war in Ukraine.** On 4.4 km² of central Mariupol (public Esri Wayback imagery, 2021 vs 2022) the model estimates that **39% of the built-up area has major damage or is destroyed**, without any war-related labels in training.
- **Complete and reproducible pipeline**: from data download to damage maps, using public imagery and open-source tools.

Why it matters: after a disaster or a conflict, damage assessments (UNOSAT, Copernicus EMS) can take days of manual photo-interpretation. A model like this one quickly produces a **first building-by-building damage map**, useful to direct relief efforts, estimate reconstruction costs and guide the analysts' follow-up checks.

![Mariupol, detail of a destroyed area: before (2021), after (2022), prediction](results/mariupol_detail.jpg)
*Mariupol city centre, an area of about 315 x 315 m around a courtyard school. From left: before (2021), after (2022), model prediction overlaid. Green = no damage, orange = minor, purple = major, magenta = destroyed. In this area the model classifies 49% of the built-up surface as destroyed and 25% as major damage, while the buildings still standing stay green.*

---

## Short description
High-resolution aerial imagery of the ground holds a lot of information, which can be extracted even by analysing just the visible spectrum, represented by the RGB bands. One example of such information is the quantification of the structural damage suffered by a building.

The internship consists of selecting suitable datasets to implement a supervised classification. This is carried out with classical Machine Learning techniques and/or neural networks, with the aim of identifying and categorising buildings according to the type of damage suffered, including:
- Structural damage,
- Presence of water after a flood,
- Various signs of deterioration.

Once developed, the model's effectiveness will be evaluated on real data provided by the company.

---

## Work plan

### 1. Preliminary research and dataset collection
- **Goal**: Identify high-resolution satellite and aerial imagery datasets containing examples of damaged buildings.
- **Activities**:
  - Consult public databases and commercial datasets (e.g. Copernicus, Google Earth Engine).
  - Check that the datasets include RGB images and are properly labelled for classification.

---

### 2. Image pre-processing
- **Goal**: Prepare the data for analysis.
- **Activities**:
  - Resize and clean the images to remove noise or distortions.
  - Analyse the RGB bands to identify damage patterns.
  - Manual or semi-automatic labelling of damage in the datasets.

---

### 3. Development and selection of the Machine Learning model
- **Goal**: Build a model to classify structural damage.
- **Activities**:
  - Implement **convolutional neural networks (CNNs)**.
  - Train the model on the selected datasets.
  - Tune the model's hyperparameters.

---

### 4. Model evaluation
- **Goal**: Assess how well the model classifies damage.
- **Activities**:
  - Apply evaluation metrics such as accuracy, precision, recall and F1-score.
  - Test the model on real data provided by the company.

---

### 5. Documentation and conclusion
- **Goal**: Summarise the results and propose improvements.
- **Activities**:
  - Write a final report with the results of the analysis.
  - Recommend possible improvements to the model.

---

## Final goal
Develop a robust and accurate model for the automatic recognition of building damage.

## Dataset
The xView2 xBD dataset is split into four sets: train, test, holdout, and tier3. For the xView2 Challenge, the training set provided pairs of images (pre- and post-disaster) and ground truth information about buildings and damage levels for the pixelwise segmentation task; the test set provided images only and ground truth targets were used to provide a public leaderboard, and the holdout set was kept private for the purpose of testing generalization performance on verified Challenge submissions. The Tier3 data became available mid-way through the Challenge, and were provided as an additional/supplementary training set, covering additional span of disasters and geographical area.

During the Challenge, ground truth was provided in the same format we specified for predictions, for the Challenge task. With this public release, in addition to those ground truth prediction targets, we are also releasing additional label information, including polygons and some additional metadata (e.g., view parameters). We believe this information will be helpful to the community, especially on projects where a different task or specification can benefit from the new metadata.

### Training sets
The "train" dataset contains 2799 pairs of high-resolution RGB satellite imagery in PNG format, provided as a 7.8 GB GZIP archive. The datasets are organized into pairs of images. Each pair is a training instance: one image from before the natural disaster (e.g., socal-fire_00001390_pre_disaster.png), and another image from after a disaster occurred (e.g., socal-fire_00001390_post_disaster.png). Filenames in the training set indicate the location and type of disaster, a numerical ID for the pair of images, and whether the image is "pre" or "post" disaster event. After you unpack the archive, you should see three directories: images, labels, and targets. Images are RGB PNG images. Labels are JSON files with building annotations (polygons in WKT format) and metadata for the given view. Targets are pixelwise ground truth in the format specified for the xView2 Challenge, which were derived from the underlying polygons.

### Test and Holdout sets
The test and holdout datasets each include 933 instances. Label information (polygon annotations and metadata) and ground truth targets (pixelwise values in PNG format) are also now available for Test and Holdout sets. During the Challenge, filenames for the test set were obfuscated to prevent leakage of disaster type and location; now the filenames follow the same pattern as the training set.

---

## How to run the pipeline

1. **Dataset**: download the *Full datasets with GEOTIFF metadata* release from [xview2.org/dataset](https://xview2.org/dataset) (registration required; 6 parts, ~51 GB). Then, in Git Bash:
   ```
   cat xview2_geotiff.tgz.part-a{a,b,c,d,e,f} > xview2_geotiff.tgz   # expected SHA1: 6eae3baddf86796c15638682a6432e3e6223cb39
   tar -xzf xview2_geotiff.tgz
   ```
   Move `geotiffs/tier1/images` and `geotiffs/tier1/labels` into `dataset/train/`.
2. **Environment** (no conda; tested with Python 3.13, NVIDIA GPU, CUDA 12.4). Exact versions are in `requirements.txt`:
   ```
   python -m venv .venv
   source .venv/Scripts/activate        # Git Bash; cmd/PowerShell: .venv\Scripts\activate; Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"   # must print True
   ```
   With a different CUDA version (or no GPU), change the `--extra-index-url` line in `requirements.txt` ([pytorch.org](https://pytorch.org/get-started/locally/)).
3. **Masks** from the JSON labels (0 background, 1 no-damage, 2 minor, 3 major, 4 destroyed, 5 un-classified):
   `python make_targets.py --data-dir dataset/train`
4. **256x256 tiles** (pre, post and mask paired, only tiles containing buildings):
   `python prepare_tiles.py --data-dir dataset/train --out-dir dataset/tiles`
5. **Quick check**: `python model.py --fast-dev-run --num-workers 0`
6. **Training + test**: `python model.py --epochs 30 --num-workers 4 --run-name unet6ch`
   `lightning_logs/<run-name>/version_X/` stores `metrics.csv` (train/val per epoch, test on the best checkpoint), `splits.csv` (tiles in train/val/test) and the checkpoints.
7. **Plots** (overfitting): `python plot_metrics.py lightning_logs/unet6ch/version_0`
8. **Detailed evaluation**: `python evaluate.py <best.ckpt>` → metrics, confusion matrix and examples in `eval/`.
9. **Inference** on a pre/post pair: `python inference.py --ckpt <best.ckpt> --pre pre.png --post post.png --out pred.png`
10. **Case study on Esri Wayback imagery** (e.g. Mariupol):
   ```
   python wayback_pair.py releases --at 37.555 47.10
   python wayback_pair.py download --bbox 37.54 47.09 37.57 47.11 --zoom 18 --pre 2021-06-30 --post 2023-02-23 --out dataset/casi_studio/mariupol_centro
   python wayback_pair.py tiles --pre dataset/casi_studio/mariupol_centro/pre_disaster.png --post dataset/casi_studio/mariupol_centro/post_disaster.png --size 1024 --out dataset/casi_studio/mariupol_centro/tiles --prefix mariupol_centro
   python wayback_pair.py predict --ckpt <best.ckpt> --tiles dataset/casi_studio/mariupol_centro/tiles
   ```
   `case_study.ipynb` then predicts the full areas and shows the most damaged details and the statistics.

The model takes pre and post concatenated as input (6 channels). The train/val/test split (80/10/10) is done per scene, so tiles from the same image never end up in different sets. Metrics follow xView2: localization F1 (building vs background), damage F1 (harmonic mean of the F1 of the 4 classes, on building pixels), score = 0.3·loc + 0.7·damage. Class 5 (un-classified) is ignored.

---

## Results

### Baseline: U-Net ResNet50, pre+post input (6 channels), tier1 only

| | |
|---|---|
| Data | xBD tier1: 2,799 scenes → 20,022 256x256 tiles with buildings (per-scene split 80/10/10) |
| Model | U-Net, ImageNet-pretrained ResNet50 encoder, 6 input channels, 5 classes |
| Loss | Dice + weighted CrossEntropy (weights 0.5, 1, 3, 2, 2) |
| Training | 30 epochs, AdamW lr 1e-4, cosine annealing, batch 12, mixed precision (~2 min/epoch) |
| Checkpoint | epoch 22 (best val score 0.696) |

**Test set** (scenes never seen in training):

| Metric | Value |
|---|---|
| **xView2 score** | **0.713** |
| Localization F1 | 0.845 |
| Damage F1 (harmonic mean) | 0.657 |
| F1 no-damage | 0.886 |
| F1 minor-damage | 0.433 |
| F1 major-damage | 0.713 |
| F1 destroyed | 0.801 |

![Training curves](results/baseline_curves.png)

**Observations**
- *Overfitting*: from epoch ~15 the validation loss stops decreasing (minimum 0.634 at epoch 19) and rises slightly, while the training loss keeps falling (0.50 at the end). The validation score stays stable around 0.69 while the training score reaches 0.85: the model memorises the training set without getting worse on validation. The test uses the best checkpoint, so it is not affected.
- *Critical class*: **minor-damage** (F1 0.43 on test, 0.39 on val vs 0.75 on train) is the hardest class and the most prone to overfitting; it also has the fewest pixels and is visually the most ambiguous.
- Building localization (F1 0.85) is good and similar between train and val.

**Next steps**: add tier3 as training data (~6,400 more scenes), stronger augmentation (colour, scale), class weights/focal loss for minor-damage.

### Case study: Mariupol (Ukraine, 2022)

The model, trained only on natural disasters, was applied without any retraining to the war destruction in Mariupol.

| | |
|---|---|
| Imagery | Esri World Imagery Wayback (Maxar imagery): **pre** release 2021-02-24 (~0.8 m/px, upsampled to 0.41 m/px), **post** release 2023-02-23 (~0.41 m/px; smoke from fires still visible suggests an acquisition during the 2022 siege) |
| Areas | city centre (4.4 km², 25 tiles 1024x1024) and eastern districts (9.9 km², 56 tiles) |
| Preparation | `wayback_pair.py`: co-registered pre/post download, tiling, inference and panels |

**Detail of a destroyed area (centre)**, the image at the top: a ~315 x 315 m area of apartment blocks and low houses around a courtyard school. The model classifies **49% of the built-up surface as destroyed** and 25% as major damage; the gutted blocks are recognised almost entirely, while the buildings still standing stay green. On the whole 1024x1024 **tile 13**, a heavily hit area of low houses and apartment blocks, **59% of the built-up surface** is classified as major damage (28%) or destroyed (31%).

| Estimated built-up surface | No damage | Minor | Major | Destroyed |
|---|---|---|---|---|
| Tile 13 | 34% | 7% | 28% | **31%** |
| Centre (4.4 km²) | 47% | 14% | 22% | **17%** |
| Eastern districts (9.9 km²) | 68% | 8% | 18% | **6%** |

The distribution is plausible: the centre is far more affected than the eastern districts and, within these, damage is concentrated on the apartment blocks in the southern part, while the single-family houses to the north are largely intact.

**Limitations** (to keep in mind when reading the results):
- There are no ground-truth labels for these images: the percentages are **model estimates**, not validated measurements. 
- Some tall apartment blocks, especially in shadow or covered by smoke, are not detected; industrial buildings (Azovstal steelworks) are under-represented in xBD and are often classified as intact.
- The prediction is per pixel: the same building can have parts in different classes. A majority vote per building (OpenStreetMap polygons) would make the result easier to read.

---

## License

The code in this repository is released under the [MIT License](LICENSE).

Data and imagery are **not** covered by this license and keep their own terms:
- **xBD / xView2** dataset: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use, attribution required). Models trained on it should be used accordingly.
- **Esri World Imagery Wayback** (Maxar and other providers), used for the Mariupol case study and in the images under `results/`: subject to the [Esri terms of use](https://www.esri.com/en-us/legal/terms/full-master-agreement); imagery © Esri, Maxar and the GIS user community.
