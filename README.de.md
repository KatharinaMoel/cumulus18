# cumulus18 – Wolkentyp-Klassifikation auf Ganzhimmel-Bildern

> English version: [`README.md`](README.md) · Rückschau (englisch): [`OVERVIEW.md`](OVERVIEW.md)
>
> **Endergebnis:** 90,08 % Macro-F1 auf den unabhängigen Final-Testdaten, Platz 8 von 14 Teams (Sieger: 93,08 %). Die Werte um 96–97 % unten stammen vom kleinen Validation-Leaderboard und waren zu optimistisch.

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

1. **Embeddings:** Zwei eingefrorene, vortrainierte Netze wandeln jedes Bild (224×224, RGBA → RGB
   auf schwarzem Grund) in Merkmalsvektoren um: das CNN **ResNet18** (ImageNet, 512 Werte) und der
   selbstüberwacht trainierte Vision Transformer **DINOv2 ViT-S/14** (384 Werte). Beide Vektoren
   werden nebeneinandergehängt. Beide Netze sehen jedes Bild in 4 Drehungen, die Embeddings werden
   gemittelt (Rotations-TTA, Zusatz `_rot4`). Dazu kommen **Quadranten-Embeddings** (`src/tiles.py`, Tag
   `dinov2_vits14_quads`): DINOv2 sieht jedes Bildviertel einzeln in 224 px, also mit doppelter Auflösung,
   die 4 Embeddings werden gemittelt (384 Werte). Das hilft vor allem bei feiner Textur (Cirrus, Altocumulus).
2. **Physikalische Merkmale:** `src/physical.py` berechnet 95 Werte ohne neuronales Netz: Blau/Rot-Verhältnis,
   Bedeckungsgrad, Zahl und Größe der Wolkenflächen, Textur (Tag `phys`).
3. **Klassifikator:** Soft-Voting (`CLF=vote` in `src/train.py`) aus zwei Modellen auf standardisierten Merkmalen:
   logistische Regression mit `class_weight="balanced"`, weil die Klassen 1 und 6 nur etwa 60 Trainingsbilder haben,
   und Regularisierung `alpha=32` (= 1/C, `ALPHA`), dazu eine SVM mit RBF-Kern (`C=3`). `CLF=logreg` nimmt nur die LogReg.

**Standard = bestes eingereichtes Modell:** `BACKBONE=resnet18_rot4+dinov2_vits14_rot4+phys+dinov2_vits14_quads+resnet18_quads`
(1887 Werte), Klassifikator `CLF=vote` (Soft-Voting aus LogReg `alpha=32` und SVM mit RBF-Kern, `C=3`),
Validation-Leaderboard **0,9588**. `python -m src.predict` erzeugt genau diese Submission (geprüft: byte-gleich).
Verlauf auf dem Leaderboard: 0,9377 (ohne Quadranten) → 0,9551 (+ DINOv2-Quadranten) → 0,9571 (+ ResNet18-Quadranten) → 0,9588 (Soft-Voting).
Andere Varianten über die Umgebungsvariablen `BACKBONE`, `CLF` und `ALPHA`, z. B. `BACKBONE=resnet18 CLF=logreg ALPHA=2`.
4. **Bewertung:** gruppierte 5-fach-Kreuzvalidierung (`StratifiedGroupKFold`) auf den 1.381
   Trainingsbildern, siehe unten.

Warum dieser Aufbau: siehe [`docs/RESEARCH.md`](docs/RESEARCH.md) (Literaturstand und abgeleitete Regeln).

## Validierung

Der offizielle Split ist laut Starter-Notebook nach Beobachtungstag gruppiert. Die Bild-IDs verraten
die Tage aber nicht. Bilder desselben Tages ähneln sich stark (Licht, Dunst, Wolkenlage), deshalb
schönt eine zufällige CV das Ergebnis. `src/cv.py` bildet deshalb **Ersatz-Tage**: KMeans auf den
L2-normierten Embeddings (Standard: 100 Gruppen). Jede Gruppe kommt als Ganzes in genau einen Fold.
`macro_f1` rechnet wie das Leaderboard, über alle 7 Klassen.

**Einschränkung:** Die Ersatz-Tage gruppieren eher nach Wolkentyp als nach Tag, weil KMeans auf semantischen
Embeddings ähnliche Wolken zusammenlegt. Sie sind also kein echter Ersatz für die Tagesgruppierung (siehe
[`OVERVIEW.md`](OVERVIEW.md)). Trotzdem lag die gruppierte CV (0,915) viel näher am Final-Leaderboard (90,08 %)
als das Validation-Leaderboard (0,9588).

Wie stark die zufällige CV schönt, misst `src/cv_compare.py` (Mittel über 3 Seeds, `outputs/cv_compare.csv`).
Die Tabelle stammt aus einem Lauf mit ResNet18 und LogReg `alpha=2`, nachrechnen mit
`BACKBONE=resnet18 CLF=logreg ALPHA=2 python -m src.cv_compare`. Die Ersatz-Tage werden immer aus den
ResNet18-Embeddings gebildet, damit alle Backbones dieselben Folds bekommen:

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

## Backbone-Vergleich

`src/compare_backbones.py`: dieselben Folds für alle, Mittel über 3 Seeds (`outputs/backbone_compare.csv`):

| Backbone | Werte | Macro-F1 zufällig | Macro-F1 gruppiert (100) |
|---|---|---|---|
| ResNet18 | 512 | 0,848 | 0,834 |
| DINOv2 ViT-S/14 | 384 | 0,879 | 0,868 |
| ResNet18 + DINOv2 | 896 | 0,890 | 0,880 |
| DINOv2, Rotations-TTA ×4 | 384 | 0,893 | 0,881 |
| **ResNet18 + DINOv2, Rotations-TTA ×4** | 896 | 0,907 | **0,896** |

Unterschiede unter etwa 0,015 gelten als Rauschen. Der Abstand der Kombination zu ResNet18 allein liegt
mit rund 4,6 Punkten deutlich darüber, der zu DINOv2 allein mit rund 1,2 Punkten nicht.

Rotations-TTA (Tag-Zusatz `_rot4`): Jedes Bild wird um 0°, 90°, 180° und 270° gedreht, die vier Embeddings
werden gemittelt. Die Fisheye-Aufnahmen haben keine Vorzugsrichtung, deshalb wirkt das wie Rauschunterdrückung.
Gegenüber der Kombination ohne TTA bringt es +1,6 Punkte bei deutlich kleinerer Streuung (± 0,001 statt ± 0,004).

Die Werte dieser Tabelle stammen aus Läufen mit LogReg und `alpha=2`, nachrechnen mit
`CLF=logreg ALPHA=2 python -m src.compare_backbones …`. Ohne diese Variablen rechnet das Skript mit dem
Standard (`CLF=vote`, `alpha=32`) und überschreibt `outputs/backbone_compare.csv`.

## Ergebnis des Standardmodells (gruppierte CV mit 100 Gruppen, Seed 42)

| Modell | Macro-F1 (CV) | Weighted-F1 (CV) | Validation-Leaderboard |
|---|---|---|---|
| **Standard:** ResNet18 + DINOv2, TTA ×4, + phys + Quadranten beider Netze, Soft-Voting LogReg + SVM | **0,915** (Mittel 3 Seeds: 0,918) | 0,930 | **0,9588** |
| wie oben, nur DINOv2-Quadranten, LogReg `alpha=32` (Vorgänger) | 0,902 (Mittel 3 Seeds: 0,910) | 0,920 | 0,9551 |
| ResNet18 + DINOv2, TTA ×4, + phys, LogReg `alpha=32` | 0,900 (Mittel 3 Seeds: 0,904) | 0,918 | 0,9377 |

F1 pro Klasse (Standardmodell, Seed 42, 97 Fehler bei 1.381 Bildern): 0 → 0,96 · 1 → 0,92 · 2 → 0,86 · 3 → 0,94 · 4 → 0,93 · 5 → 0,92 · 6 → 0,86.
Am häufigsten verwechselt werden Stratocumulus (3) und Stratus (4), danach Cumulus (2) mit Stratocumulus (3)
bzw. mit Cirrus (5) sowie Stratocumulus (3) und Altocumulus (6). Zum Vergleich in demselben Protokoll: ResNet18 allein 0,828,
ResNet18 + DINOv2 mit TTA ohne Physik (`alpha=2`) 0,899. Die Physik-Merkmale bringen in der CV also kaum
messbaren Gewinn. Der Validation-Leaderboard-Wert lag deutlich über der CV. Das Final-Leaderboard auf neuen Testdaten (90,08 %) gab aber der CV recht: Das kleine Validation-Leaderboard (175 Bilder) war zu optimistisch, siehe [`OVERVIEW.md`](OVERVIEW.md).
Konfusionsmatrix: `outputs/cv_metrics.json`, Lauf-Protokoll: `outputs/experiments.csv`.

## Weitere Experimente (gleiche Folds, Mittel über 3 Seeds, Rauschgrenze ≈ 0,015)

| Experiment | Macro-F1 (CV) | Ergebnis | Datei |
|---|---|---|---|
| + DINOv2-Quadranten (jetzt Standard) | 0,910 statt 0,904 | Leaderboard 0,9377 → 0,9551 | `outputs/tiles_compare.csv` |
| Kacheln statt Quadranten (Mitte + Mittel + Max) | 0,905 | kein Gewinn | `outputs/tiles_compare.csv` |
| + ResNet18-Quadranten | 0,909–0,912 | Rauschen, Streuung höher | `outputs/quads_resnet_compare.csv` |
| Self-Training mit Pseudo-Labels auf val + test (`src/selftrain.py`) | 0,903–0,910 | kein Gewinn, passt zur Literatur | `outputs/selftrain_compare.csv` |
| `alpha` 8–128 | 0,907–0,911 | flach, 32 bleibt | `outputs/alpha_quads_compare.csv` |
| SVM (RBF) statt LogReg | 0,896–0,907 | schlechter | `outputs/clf_compare.csv` |
| Soft-Voting LogReg + SVM | 0,916 | +0,005, unter der Rauschgrenze | `outputs/clf_compare.csv` |
| Soft-Voting auf Basis + beide Quadranten (jetzt Standard) | 0,918 statt 0,912 | Leaderboard 0,9571 → 0,9588 | – |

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
python -m src.features   # Embeddings je Backbone → outputs/X_{train,val,test}_<backbone>.npy + *_meta.csv
python -m src.physical   # physikalische Merkmale → outputs/X_{train,val,test}_phys.npy
python -m src.tiles                         # DINOv2-Quadranten → outputs/X_*_dinov2_vits14_quads.npy
TILE_BACKBONE=resnet18 python -m src.tiles  # ResNet18-Quadranten → outputs/X_*_resnet18_quads.npy
python -m src.train      # gruppierte 5-fach-CV, schreibt cv_metrics.json, hängt Zeile an experiments.csv an
BACKBONE=resnet18 CLF=logreg ALPHA=2 python -m src.cv_compare   # optional: zufällige vs. gruppierte CV → outputs/cv_compare.csv
CLF=logreg ALPHA=2 python -m src.compare_backbones resnet18 dinov2_vits14 resnet18+dinov2_vits14   # optional → outputs/backbone_compare.csv
python -m src.predict    # Fit auf allen Trainingsdaten → outputs/submission_<backbone>_vote.csv (mit CLF=logreg ohne _vote)
python -m src.submit outputs/submission_<backbone>_vote.csv --note "…"   # hochladen, Wert → outputs/leaderboard.csv
```

`src.submit` prüft die CSV vor dem Upload (352 Zeilen, IDs wie `sample_submission.csv`, ganzzahlige Klassen 0–6),
fragt nach und bricht ab, wenn dieselben Vorhersagen (in beliebiger Zeilenreihenfolge) schon in
`outputs/leaderboard.csv` stehen. Die Datei bleibt lokal und ist nicht im Repo.
`--dry-run` prüft nur. Jeder Upload verbraucht eine Abgabe, gewertet wird die beste der letzten 10.
Das Passwort kommt aus `TEAM_PASSWORD` bzw. `.env`.

Die Submission enthält Validierung und Test zusammen (175 + 177 = 352 Zeilen, Spalten
`image_id,prediction`) in der Reihenfolge von `data/sample_submission.csv`.
Backbone, Bildgröße und Seed stehen in `src/config.py`.

## Aufbau

```
src/
├── config.py     # Pfade, Klassen, Backbone, Seed
├── data.py       # Manifest laden, RGBA → RGB, optionale Kreismaske
├── features.py   # Embeddings je Backbone berechnen und cachen (DINOv2 über torch.hub)
├── cv.py         # Ersatz-Tage (KMeans), gruppierte Folds, offizielle Macro-F1
├── cv_compare.py # zufällige vs. gruppierte CV im Vergleich
├── compare_backbones.py # Backbones mit gleichen Folds vergleichen
├── train.py      # Klassifikator + Kreuzvalidierung (N_GROUPS = 100; None = zufällig)
├── predict.py    # finale Submission
├── submit.py     # Submission hochladen, Validierungswert in outputs/leaderboard.csv
├── physical.py   # physikalische Bildmerkmale (Tag phys)
├── tiles.py      # Kachel-/Quadranten-Embeddings (Tags *_tiles, *_quads)
├── compare_tiles.py  # Kacheln/Quadranten mit gleichen Folds vergleichen → outputs/tiles_compare.csv
├── selftrain.py  # Self-Training mit Pseudo-Labels, fair in der CV gemessen (immer LogReg)
├── ensemble.py   # Late Fusion: ein Klassifikator je Merkmalsblock, Wahrscheinlichkeiten gewichtet mitteln
├── meteo_review.py   # Urteile des Meteorologen → review/label_review.csv
├── relabel.py    # Meteorologen-Urteile ins Training übernehmen und fair messen
├── relabel_cv.py # dasselbe über 3 Seeds, gewertet gegen die Original-Labels
├── compare_phys.py   # Vergleich mit/ohne Physik → outputs/phys_compare.csv
├── dashboard_data.py # Daten fürs LightningChart-Dashboard → outputs/dashboard/
├── dashboard.py  # LightningChart-Dashboard (braucht LIGHTNINGCHART_KEY)
└── error_gallery.py # HTML-Fehlergalerie der CV-Fehler → review/fehler_galerie.html
docs/             # Literaturrecherche
outputs/          # Metriken, Metadaten, Submissions, Embeddings (.npy) für ResNet18 und DINOv2
skyclass_starter.ipynb   # Starter-Notebook der Veranstalter (Download, Beispiele, Abgabe)
```

## Lizenz

Code unter der MIT-Lizenz, siehe [`LICENSE`](LICENSE). Der Hackathon-Datensatz ist nicht Teil des Repos und fällt nicht darunter.
