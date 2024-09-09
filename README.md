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
