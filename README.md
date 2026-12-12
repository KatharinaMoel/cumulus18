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
3. **Bewertung:** gruppierte 5-fach-Kreuzvalidierung (`StratifiedGroupKFold`) auf den 1.381
   Trainingsbildern, siehe unten.

Warum dieser Aufbau: siehe [`docs/RESEARCH.md`](docs/RESEARCH.md) (Literaturstand und abgeleitete Regeln).

## Validierung

Der offizielle Split ist laut Starter-Notebook nach Beobachtungstag gruppiert. Die Bild-IDs verraten
die Tage aber nicht. Bilder desselben Tages ähneln sich stark (Licht, Dunst, Wolkenlage), deshalb
schönt eine zufällige CV das Ergebnis. `src/cv.py` bildet deshalb **Ersatz-Tage**: KMeans auf den
L2-normierten Embeddings (Standard: 100 Gruppen). Jede Gruppe kommt als Ganzes in genau einen Fold.
`macro_f1` rechnet wie das Leaderboard, über alle 7 Klassen.

Wie stark die zufällige CV schönt, misst `src/cv_compare.py` (Mittel über 3 Seeds, `outputs/cv_compare.csv`):

| Folds | Macro-F1 | Std |
|---|---|---|
| zufällig | 0,848 | 0,006 |
| 300 Gruppen | 0,839 | 0,003 |
| 150 Gruppen | 0,842 | 0,010 |
| 100 Gruppen | 0,834 | 0,007 |
| 50 Gruppen | 0,835 | 0,006 |
| 25 Gruppen | 0,845 | 0,002 |

Gruppiert liegt der Wert also nur etwa 0,5–1,5 Punkte unter der zufälligen CV, und das ohne klaren
Trend über die Gruppenzahl. Entweder trennen die Ersatz-Tage echte Tage nur unvollständig, oder der
Tag-Effekt ist für dieses Modell klein. Welches von beidem zutrifft, zeigt erst der Vergleich mit dem
Leaderboard-Wert auf dem Validierungssplit.

## Ergebnis (gruppierte CV mit 100 Gruppen, ResNet18, Seed 42)

| Macro-F1 | Weighted-F1 |
|---|---|
| **0,828** | 0,855 |

F1 pro Klasse: 0 → 0,92 · 1 → 0,81 · 2 → 0,71 · 3 → 0,88 · 4 → 0,86 · 5 → 0,83 · 6 → 0,78.
Am häufigsten verwechselt werden Stratocumulus (3) und Cumulus (2), danach Stratocumulus und Stratus (4).
Konfusionsmatrix: `outputs/cv_metrics.json`, Lauf-Protokoll: `outputs/experiments.csv`.

## Einrichtung

```bash
uv venv .venv && source .venv/bin/activate
uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Getestet mit Python 3.15.2, alle Paketversionen stehen fest in `requirements.txt`. `src/train.py` nutzt den Parameter `alpha` von
`LogisticRegression` (= 1/C). Ältere scikit-learn-Versionen kennen ihn nicht.

## Daten

Der Datensatz ist **nicht im Repo**. Ihn lädt `skyclass_starter.ipynb` von der Hackathon-Seite
herunter (Zelle 5, ohne Passwort) und legt ihn in `data/` ab. Das Team-Passwort braucht erst die Abgabe
(`submit()` in Zelle 14). Das Notebook liest es aus der Umgebungsvariable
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
python -m src.train      # gruppierte 5-fach-CV, schreibt cv_metrics.json, hängt Zeile an experiments.csv an
python -m src.cv_compare # optional: zufällige vs. gruppierte CV → outputs/cv_compare.csv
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
├── cv.py         # Ersatz-Tage (KMeans), gruppierte Folds, offizielle Macro-F1
├── cv_compare.py # zufällige vs. gruppierte CV im Vergleich
├── train.py      # Klassifikator + Kreuzvalidierung (N_GROUPS = 100; None = zufällig)
├── predict.py    # finale Submission
└── error_gallery.py # HTML-Fehlergalerie der CV-Fehler → review/fehler_galerie.html
docs/             # Literaturrecherche
outputs/          # Metriken, Metadaten, Submission, ResNet18-Embeddings (.npy)
skyclass_starter.ipynb   # Starter-Notebook der Veranstalter (Download, Beispiele, Abgabe)
```
