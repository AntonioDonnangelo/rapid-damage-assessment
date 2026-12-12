# Progetto di Tirocinio

## Titolo:
**Riconoscimento da immagini satellitari ed aeree dei danni agli edifici e l’entità degli stessi**

## In sintesi

Un modello di deep learning che, date **due immagini satellitari della stessa zona (prima e dopo un evento)**, individua ogni edificio e ne stima il **livello di danno** su 4 classi (nessuno, minore, maggiore, distrutto), pixel per pixel.

- **Addestrato su xBD/xView2** (disastri naturali: uragani, incendi, alluvioni, terremoti): **score xView2 0.713** sul test set, con F1 0.85 nel trovare gli edifici e F1 0.80 nel riconoscere quelli distrutti.
- **Applicato a un contesto mai visto: la guerra in Ucraina.** Su 4,4 km² del centro di Mariupol (immagini pubbliche Esri Wayback, 2021 vs 2022) il modello stima che il **39% della superficie edificata abbia danni maggiori o sia distrutta**, senza nessuna etichetta di guerra in training.
- **Pipeline completa e riproducibile**: dal download dei dati alle mappe di danno, con immagini pubbliche e strumenti open source.

Perché conta: dopo un disastro o un conflitto le valutazioni dei danni (UNOSAT, Copernicus EMS) possono richiedere giorni di fotointerpretazione manuale. Un modello come questo produce in poco tempo una **prima mappa dei danni edificio per edificio**, utile per indirizzare soccorsi, stime dei costi di ricostruzione e verifiche successive degli analisti.

![Mariupol, tile 13: pre (2021), post (2022), predizione](results/mariupol_tile13.jpg)
*Mariupol, centro città. Da sinistra: prima (2021), dopo (2022), predizione del modello sovrapposta. Verde = nessun danno, arancione = minore, viola = maggiore, magenta = distrutto.*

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

1. **Dataset**: scaricare da [xview2.org/dataset](https://xview2.org/dataset) (serve registrazione) la versione *Full datasets with GEOTIFF metadata* (6 parti, ~51 GB). Poi, in Git Bash:
   ```
   cat xview2_geotiff.tgz.part-a{a,b,c,d,e,f} > xview2_geotiff.tgz   # SHA1 atteso: 6eae3baddf86796c15638682a6432e3e6223cb39
   tar -xzf xview2_geotiff.tgz
   ```
   Spostare `geotiffs/tier1/images` e `geotiffs/tier1/labels` in `dataset/train/`.
2. **Ambiente** (senza conda; testato con Python 3.13, GPU NVIDIA, CUDA 12.4). Le versioni esatte sono in `requirements.txt`:
   ```
   python -m venv .venv
   source .venv/Scripts/activate        # Git Bash; cmd/PowerShell: .venv\Scripts\activate; Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"   # deve stampare True
   ```
   Con un'altra versione di CUDA (o senza GPU) cambiare la riga `--extra-index-url` in `requirements.txt` ([pytorch.org](https://pytorch.org/get-started/locally/)).
3. **Maschere** dalle label JSON (0 sfondo, 1 no-damage, 2 minor, 3 major, 4 destroyed, 5 un-classified):
   `python make_targets.py --data-dir dataset/train`
4. **Tile 256x256** (pre, post e maschera appaiati, solo tile con edifici):
   `python prepare_tiles.py --data-dir dataset/train --out-dir dataset/tiles`
5. **Prova rapida**: `python model.py --fast-dev-run --num-workers 0`
6. **Training + test**: `python model.py --epochs 30 --num-workers 4 --run-name unet6ch`
   In `lightning_logs/<run-name>/version_X/` vengono salvati `metrics.csv` (train/val per epoca, test sul checkpoint migliore), `splits.csv` (tile in train/val/test) e i checkpoint.
7. **Grafici** (overfitting): `python plot_metrics.py lightning_logs/unet6ch/version_0`
8. **Valutazione dettagliata**: `python evaluate.py <best.ckpt>` → metriche, matrice di confusione ed esempi in `eval/`.
9. **Inferenza** su una coppia pre/post: `python inference.py --ckpt <best.ckpt> --pre pre.png --post post.png --out pred.png`
10. **Caso studio su immagini Esri Wayback** (es. Mariupol):
   ```
   python wayback_pair.py releases --at 37.555 47.10
   python wayback_pair.py download --bbox 37.54 47.09 37.57 47.11 --zoom 18 --pre 2021-06-30 --post 2023-02-23 --out dataset/casi_studio/mariupol_centro
   python wayback_pair.py tiles --pre dataset/casi_studio/mariupol_centro/pre_disaster.png --post dataset/casi_studio/mariupol_centro/post_disaster.png --size 1024 --out dataset/casi_studio/mariupol_centro/tiles --prefix mariupol_centro
   python wayback_pair.py predict --ckpt <best.ckpt> --tiles dataset/casi_studio/mariupol_centro/tiles
   ```

Il modello riceve in input pre e post concatenati (6 canali). Lo split train/val/test (80/10/10) è fatto per scena, così tile della stessa immagine non finiscono in insiemi diversi. Le metriche seguono xView2: F1 di localizzazione (edificio vs sfondo), F1 del danno (media armonica delle F1 delle 4 classi, sui pixel di edificio), score = 0.3·loc + 0.7·danno. La classe 5 (un-classified) viene ignorata.

---

## Risultati

### Baseline: U-Net ResNet50, input pre+post (6 canali), solo tier1

| | |
|---|---|
| Dati | xBD tier1: 2.799 scene → 20.022 tile 256x256 con edifici (split per scena 80/10/10) |
| Modello | U-Net, encoder ResNet50 preaddestrato ImageNet, 6 canali in input, 5 classi |
| Loss | Dice + CrossEntropy pesata (pesi 0.5, 1, 3, 2, 2) |
| Training | 30 epoche, AdamW lr 1e-4, cosine annealing, batch 12, mixed precision (~2 min/epoca) |
| Checkpoint | epoca 22 (miglior val score 0.696) |

**Test set** (scene mai viste in training):

| Metrica | Valore |
|---|---|
| **Score xView2** | **0.713** |
| F1 localizzazione | 0.845 |
| F1 danno (media armonica) | 0.657 |
| F1 no-damage | 0.886 |
| F1 minor-damage | 0.433 |
| F1 major-damage | 0.713 |
| F1 destroyed | 0.801 |

![Curve di training](results/baseline_curves.png)

**Osservazioni**
- *Overfitting*: dall'epoca ~15 la val loss smette di scendere (minimo 0.634 all'epoca 19) e risale leggermente, mentre la train loss continua a calare (0.50 a fine training). Lo score di validazione resta stabile intorno a 0.69 mentre quello di train arriva a 0.85: il modello memorizza il training set senza peggiorare sulla validazione. Il test usa il checkpoint migliore, quindi non ne risente.
- *Classe critica*: **minor-damage** (F1 0.43 in test, 0.39 in val contro 0.75 in train) è la classe più difficile e più soggetta a overfitting; è anche quella con meno pixel e visivamente più ambigua.
- La localizzazione degli edifici (F1 0.85) è buona e simile tra train e val.

**Prossimi passi**: aggiungere tier3 come dati di training (~6.400 scene in più), augmentation più forte (colore, scala), pesi/focal loss per minor-damage.

### Caso studio: Mariupol (Ucraina, 2022)

Il modello, addestrato solo su disastri naturali, è stato applicato senza alcun riaddestramento alle distruzioni della guerra a Mariupol.

| | |
|---|---|
| Immagini | Esri World Imagery Wayback (immagini Maxar): **pre** release 2021-02-24 (~0,8 m/px, ingrandita a 0,41 m/px), **post** release 2023-02-23 (~0,41 m/px; il fumo degli incendi ancora visibile indica un'acquisizione durante l'assedio del 2022) |
| Aree | centro città (4,4 km², 25 tile 1024x1024) e quartieri orientali (9,9 km², 56 tile) |
| Preparazione | `wayback_pair.py`: download co-registrato pre/post, taglio in tile, inferenza e pannelli |

**Tile 13 (centro)**, zona di case basse e condomini colpita in modo pesante (immagine in alto): il **59% della superficie edificata** è classificato come danno maggiore (28%) o distrutto (31%). Le case sventrate vengono riconosciute quasi tutte, mentre gli edifici rimasti in piedi restano in verde.

| Superficie edificata stimata | Nessun danno | Minore | Maggiore | Distrutto |
|---|---|---|---|---|
| Tile 13 | 34% | 7% | 28% | **31%** |
| Centro (4,4 km²) | 47% | 14% | 22% | **17%** |
| Quartieri orientali (9,9 km²) | 68% | 8% | 18% | **6%** |

La distribuzione è plausibile: il centro risulta molto più colpito dei quartieri orientali e, all'interno di questi, i danni si concentrano sui condomini della parte sud, mentre le case unifamiliari a nord restano in gran parte integre.

![Mappa dei danni stimati, centro di Mariupol](results/mariupol_centro_mappa.jpg)

**Limiti** (da tenere presenti nella lettura):
- Non ci sono etichette di verità a terra per queste immagini: le percentuali sono **stime del modello**, non misure validate. Il passo successivo è il confronto con i punti di danno UNOSAT (Zenodo 15088349, CC BY 4.0).
- Alcuni condomini alti, soprattutto in ombra o coperti dal fumo, non vengono rilevati; gli edifici industriali (acciaieria Azovstal) sono poco rappresentati in xBD e vengono spesso classificati come integri.
- La predizione è per pixel: lo stesso edificio può avere parti di classi diverse. Un voto di maggioranza per edificio (poligoni OpenStreetMap) renderebbe il risultato più leggibile.
- L'immagine pre ha risoluzione reale più bassa della post (0,8 contro 0,4 m/px).
