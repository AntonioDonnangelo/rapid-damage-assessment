# Progetto di Tirocinio

## Titolo:
**Riconoscimento da immagini satellitari ed aeree dei danni agli edifici e l’entità degli stessi**

---

## Breve descrizione:
Dalle immagini aeree ad alta risoluzione del terreno si possono estrarre molte informazioni, anche attraverso l'analisi dei semplici spettri visibili, rappresentati dalle bande RGB. Un esempio di informazione estraibile è la quantificazione del danno strutturale subito da un edificio.

L'attività di tirocinio consiste nel selezionare dataset appropriati per implementare una classificazione supervisionata. Questa sarà eseguita tramite tecniche classiche di Machine Learning e/o reti neurali, con l'obiettivo di identificare e categorizzare gli edifici in base ai diversi tipi di danni subiti, inclusi:
- Lesioni strutturali,
- Presenza d’acqua a seguito di un allagamento,
- Segni di degrado vari.

Dopo aver sviluppato il modello, la sua efficacia verrà valutata usando dati reali forniti dall'azienda.

---

## Piano di lavoro

### 1. Ricerca preliminare e raccolta di dataset
- **Obiettivo**: Identificare dataset di immagini satellitari e aeree ad alta risoluzione contenenti esempi di edifici danneggiati.
- **Attività**:
  - Consultare banche dati pubbliche e dataset commerciali (es. Copernicus, Google Earth Engine).
  - Verificare che i dataset includano immagini RGB e siano adeguatamente etichettati per la classificazione.
  
---

### 2. Pre-elaborazione delle immagini
- **Obiettivo**: Preparazione dei dati per l'analisi.
- **Attività**:
  - Ridimensionamento e pulizia delle immagini per eliminare rumore o distorsioni.
  - Analisi delle bande RGB per identificare pattern di danno.
  - Etichettatura manuale o semi-automatica dei danni nei dataset.
  
---

### 3. Sviluppo e selezione del modello di Machine Learning
- **Obiettivo**: Creare un modello per classificare i danni strutturali.
- **Attività**:
  - Implementare tecniche di **reti neurali convoluzionali (CNN)**.
  - Addestrare il modello con i dataset selezionati.
  - Ottimizzazione degli iperparametri del modello.

---

### 4. Valutazione del modello
- **Obiettivo**: Valutare l'efficacia del modello nella classificazione dei danni.
- **Attività**:
  - Applicare metriche di valutazione come accuratezza, precisione, richiamo e F1-score.
  - Testare il modello su dati reali forniti dall'azienda.

---

### 5. Documentazione e conclusione
- **Obiettivo**: Riassumere i risultati e proporre miglioramenti.
- **Attività**:
  - Creazione di un report finale con i risultati dell'analisi.
  - Raccomandazioni per possibili miglioramenti del modello.

---

## Obiettivo finale:
Sviluppare un modello robusto e preciso per il riconoscimento automatico dei danni agli edifici

## Dataset 
The xView2 xBD dataset is split into four sets: train, test, holdout, and tier3. For the xView2 Challenge, the training set provided pairs of images (pre- and post-disaster) and ground truth information about buildings and damage levels for the pixelwise segmentation task; the test set provided images only and ground truth targets were used to provide a public leaderbooard, and the holdout set was kept private for the purpose of testing generalization performance on verified Challenge submissions. The Tier3 data became available mid-way through the Challenge, and were provided as an additional/supplementary training set, covering additional span of disasters and geographical area.

During the Challenge, ground truth was provided in the same format we specified for predictions, for the Challenge task. With this public release, in addition to those ground truth prediction targets, we are also releasing additional label information, including polygons and some additional metadata (e.g., view parameters). We believe this information will be helpful to the community, especially on projects where a different task or specification can benefit from the new metadata.

### Training sets
The "train" dataset contains 2799 pairs of high-resolution RGB satellite imagery in PNG format, provided as a 7.8 GB GZIP archive. The datasets are organized into pairs of images. Each pair is a training instance: one image from before the natural disaster (e.g., socal-fire_00001390_pre_disaster.png), and another image from after a disaster occurred (e.g., socal-fire_00001390_post_disaster.png). Filenames in the training set indicate the location and type of disaster, a numerical ID for the pair of images, and whether the image is "pre" or "post" disaster event. After you unpack the archive, you should see three directories: images, labels, and targets. Images are RGB PNG images. Labels are JSON files with building annotations (polygons in WKT format) and metadata for the given view. Targets are pixelwise ground truth in the format specified for the xView2 Challenge, which were derived from the underlying polygons.

### Test and Holdout sets
The test and holdout datasets each include 933 instances. Label information (polygon annotations and metadata) and ground truth targets (pixelwise values in PNG format) are also now available for Test and Holdout sets. During the Challenge, filenames for the test set were obfuscated to prevent leakage of disaster type and location; now the filenames follow the same pattern as the training set.
---

## Come eseguire la pipeline

1. **Dataset**: registrarsi su [xview2.org/dataset](https://xview2.org/dataset) e scaricare il set di training della challenge. Estrarlo in `dataset/train/` (cartelle `images/`, `labels/`, `targets/`).
   Con la versione "full dataset with GEOTIFF metadata" (immagini .tif, solo `images/` e `labels/`): copiare `tier1/images` e `tier1/labels` in `dataset/train/` e generare le maschere con `python make_targets.py --data-dir dataset/train`.
2. **Ambiente**: `conda env create -f environment.yml && conda activate xbd`
3. **Tile 256x256** (pre, post e maschera appaiati, solo tile con edifici):
   `python prepare_tiles.py --data-dir dataset/train --out-dir dataset/tiles`
4. **Prova rapida**: `python model.py --fast-dev-run`
5. **Training + test**: `python model.py --tiles-dir dataset/tiles --epochs 30`
   Il miglior checkpoint (per `val_score`) finisce in `lightning_logs/version_*/checkpoints/`.
6. **Inferenza**: `python inference.py --ckpt <best.ckpt> --pre pre.png --post post.png --out pred.png`
   (oppure `from inference import load_model, predict` nei notebook).

Il modello riceve in input pre e post concatenati (6 canali). Lo split train/val/test è fatto per scena, così tile della stessa immagine non finiscono in insiemi diversi. Le metriche seguono xView2: F1 di localizzazione, F1 del danno (media armonica sulle 4 classi), score = 0.3·loc + 0.7·danno. La classe 5 (un-classified) viene ignorata.
