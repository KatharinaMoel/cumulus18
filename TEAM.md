# Team-Plan – AI4Land Hackathon (12.12.2026, Abgabe CSV 17:00)

## Aufgabe in einem Satz
Ganzhimmel-Fotos (Fisheye) einem von 7 Wolkentypen zuordnen. Wertung: **Macro-F1**, alle Klassen zählen gleich.
Top 5 pitchen; bewertet werden auch Denkweg, Experimente, Erklärbarkeit. Extra: 200 € für die beste LightningChart-/Dashtera-Visualisierung.

## Stand (14:10)
- Baseline: eingefrorenes ResNet18 + logistische Regression → **CV-Macro-F1 0,828** (ehrliche, gruppierte CV)
- Submission bereit: `outputs/submission_resnet18.csv`
- Literatur: `docs/RESEARCH.md`
- Code: `src/` (features → train → predict), alle Versuche in `outputs/experiments.csv`

## Rollen

| Wer | Rolle | Konkrete Aufgaben | Liefert bis |
|---|---|---|---|
| ML 1 | **Modell** | Stärkere eingefrorene Embeddings (DINOv2, EfficientNet), Kombination, Klassifikator tunen, Drehungen beim Vorhersagen (TTA). Alles über `src/` und die gruppierte CV | 16:15 bestes Modell |
| ML 2 | **Erklärbarkeit + Fehleranalyse** | Grad-CAM-Karten je Klasse, Konfusionsmatrix, 10–20 falsch klassifizierte Bilder heraussuchen | 16:00 Bilder für den Pitch |
| ML 3 | **Visualisierung (200 €)** | LightningChart-Dashboard: Klassenverteilung, Embedding-Karte (UMAP/t-SNE), Konfusionsmatrix, F1 je Klasse, Experiment-Verlauf. Daten liegen in `outputs/` | 16:30 Dashboard lauffähig |
| Meteorologie | **Fachwissen** | Mit ML 2 die Fehlbilder ansehen: Sind die Verwechslungen physikalisch plausibel (Sc↔Cb, Cu↔Ac, dünner Ci↔klar)? Gibt es Label-Fehler? Physikalische Merkmale vorschlagen (Bedeckungsgrad, Rot/Blau-Verhältnis). Klimabezug für den Pitch (hohe Wolken wärmen, tiefe kühlen) | 16:00 Befunde, 16:30 2 Pitch-Folien |
| Koordination (+ Claude) | **Koordination, Uploads, Pitch** | Hochladen und Leaderboard-Werte eintragen, Abgleiche moderieren, Pitch-Folien zusammenbauen; Claude unterstützt ML 1 und ML 3 im Code | 16:45 finale Submission, Pitch-Entwurf |

## Zeitplan

| Zeit | Was |
|---|---|
| 14:15 | Kickoff (5 Min.): Rollen, Repo teilen. **Baseline hochladen** → Leaderboard-Wert als Anker |
| 14:20–15:30 | Phase 1: alle parallel |
| 15:30 | Abgleich (10 Min.): Was ist besser? Was zeigen wir? |
| 15:40–16:30 | Phase 2: bestes Modell verfeinern, Dashboard und Folien fertig |
| 16:30 | **Modell einfrieren**, nur noch Bugfixes |
| 16:45 | **Finale Submission** (15 Min. Puffer bis 17:00) |
| 17:00 | Abgabe zu, danach Pitch proben |

## Spielregeln
1. **Uploads sind knapp** (der beste der letzten 10 zählt): nur hochladen, was auf der gruppierten CV besser ist. Nur die Koordination lädt hoch und trägt den Wert in `outputs/leaderboard.csv` ein.
2. **Vergleichbar messen:** immer `python -m src.train` (gruppierte CV, offizielle Metrik); jeder Lauf landet in `outputs/experiments.csv`.
3. **Geheimnisse bleiben draußen:** Team-Passwort und LightningChart-Lizenz nie ins Repo, nur als Umgebungsvariable (`LIGHTNINGCHART_KEY`).
4. **Kein Fine-Tuning großer Netze:** Wir haben keine GPU. Laut Literatur bringt es nur 1–2 Punkte und kostet zu viel Zeit.

## Pitch-Gerüst (3–5 Min.)
1. Problem & Klimabezug (Meteorologie)
2. Daten: 7 Klassen, unausgeglichen, Aufteilung nach Tagen → ehrliche Validierung
3. Ansatz & Literatur (3 Ansatzfamilien, warum eingefrorene Embeddings)
4. Experimente: Verlauf aus `experiments.csv` (Dashboard)
5. Erklärbarkeit: Grad-CAM + typische Verwechslungen, fachlich eingeordnet
6. Ergebnis & Grenzen
