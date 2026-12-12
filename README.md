# cumulus18 – Wolkentyp-Klassifikation auf Ganzhimmel-Bildern

Beitrag zum **TU Berlin Machine Learning Hackathon (12.12.2026)**: 180°-Fisheye-Bilder einer
Himmelskamera werden einer von 7 Wolkenklassen zugeordnet. Wettbewerbsmetrik ist **Macro-F1**.

| ID | Klasse |
|---|---|
| 0 | Clear sky |
| 1 | Cumulonimbus / Nimbostratus |
| 2 | Cumulus |
| 3 | Stratocumulus / Altostratus |
| 4 | Stratus |
| 5 | Cirrostratus / Cirrus |
| 6 | Altocumulus / Cirrocumulus |

## Ansatz

1. **Embeddings:** Ein auf ImageNet vortrainiertes, eingefrorenes CNN (`resnet18`, wahlweise
   `efficientnet_b0`) wandelt jedes Bild (224×224, RGBA → RGB auf schwarzem Grund) in einen
   Merkmalsvektor um.
2. **Klassifikator:** `StandardScaler` + logistische Regression mit `class_weight="balanced"`,
   weil die Klassen 1 und 6 nur etwa 60 Trainingsbilder haben.
3. **Bewertung:** stratifizierte 5-fach-Kreuzvalidierung auf den 1.381 Trainingsbildern.

Warum dieser Aufbau: siehe [`docs/RESEARCH.md`](docs/RESEARCH.md) (Literaturstand und abgeleitete Regeln).

## Ergebnis (Kreuzvalidierung, ResNet18)

| Macro-F1 | Weighted-F1 |
|---|---|
| **0,841** | 0,869 |

F1 pro Klasse: 0 → 0,94 · 1 → 0,86 · 2 → 0,72 · 3 → 0,89 · 4 → 0,90 · 5 → 0,84 · 6 → 0,74.
Am häufigsten verwechselt werden Stratocumulus (3) und Cumulus (2).
Konfusionsmatrix: `outputs/cv_metrics.json`, Lauf-Protokoll: `outputs/experiments.csv`.

## Einrichtung

```bash
uv venv .venv && source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Getestet mit Python 3.15 und scikit-learn 1.10. `src/train.py` nutzt den Parameter `alpha` von
`LogisticRegression` (= 1/C). Ältere scikit-learn-Versionen kennen ihn nicht.

## Daten

Der Datensatz ist **nicht im Repo**. Ihn lädt `skyclass_starter.ipynb` von der Hackathon-Seite
herunter, wofür das Team-Passwort nötig ist. Das Notebook liest es aus der Umgebungsvariable
`TEAM_PASSWORD`, den optionalen LightningChart-Lizenzschlüssel aus `LIGHTNINGCHART_KEY`. Beide gehören
**nie** ins Repo. Lokal stehen sie in einer `.env`, die `.gitignore` ausschließt:

```bash
set -a; source .env; set +a   # danach Jupyter / PyCharm aus dieser Shell starten
```

In Colab: `import os; os.environ["TEAM_PASSWORD"] = getpass.getpass()` vor der Konfigurationszelle ausführen
(dafür vorher `import getpass`).

Den Inhalt von `skyclass-dataset.zip` nach `data/` entpacken:

```
data/
├── manifest.csv            # image_id, split (train|validation|test), path, label
├── sample_submission.csv
├── classes.json
└── images/
```

## Pipeline

```bash
python -m src.features   # Embeddings → outputs/X_{train,val,test}_<backbone>.npy + *_meta.csv
python -m src.train      # 5-fach-CV, schreibt cv_metrics.json, hängt Zeile an experiments.csv an
python -m src.predict    # Fit auf allen Trainingsdaten → outputs/submission_<backbone>.csv
```

Die Submission enthält Validierung und Test zusammen (175 + 177 = 352 Zeilen, Spalten
`image_id,prediction`) in der Reihenfolge von `data/sample_submission.csv`.
Backbone, Bildgröße und Seed stehen in `src/config.py`.

## Aufbau

```
src/
├── config.py     # Pfade, Klassen, Backbone, Seed
├── data.py       # Manifest laden, RGBA → RGB, optionale Kreismaske
├── features.py   # CNN-Embeddings berechnen und cachen
├── train.py      # Klassifikator + Kreuzvalidierung
└── predict.py    # finale Submission
docs/             # Literaturrecherche
outputs/          # Metriken, Metadaten, Submission (.npy-Caches sind per .gitignore ausgeschlossen)
skyclass_starter.ipynb   # Starter-Notebook der Veranstalter (Download, Beispiele, Abgabe)
```
