# Auftrag: LightningChart-Dashboard für den AI4Land-Hackathon

Du baust ein Dashboard mit **LightningChart Python** für die Wolkenklassifikation unseres Teams.
Es nimmt am Sonderpreis für die beste Visualisierung (200 €) teil und liefert Bilder für den Pitch.
**Frist: lauffähig bis 16:30**, die Abgabe ist um 17:00. Lieber 4 Diagramme, die funktionieren, als 6 halbfertige.

## Repo und Daten
- Repo: `/home/katha/PycharmProjects/cumulus18_Hackathon-TUBerlin-2026-12-12`, Python im `.venv` (Python 3.15, `lightningchart` ist installiert)
- Alle Daten liegen fertig vor in `outputs/dashboard/`, erzeugt von `src/dashboard_data.py`. **Selbst rechnen musst du nichts.**
  - `klassen.csv`: 7 Klassen mit Name, Kurzname, Anzahl im Training, Anzahl der Vorhersagen auf val/test
  - `konfusion_matrix.csv` (7×7) und `konfusion_lang.csv`: Konfusionsmatrix (gruppierte CV, out-of-fold)
  - `f1_je_klasse.csv`: F1 je Klasse
  - `embedding_umap.csv`: 2D-Karte aller 1.381 Trainingsbilder (x, y, Label, Vorhersage, richtig, Sicherheit)
  - `experimente.csv`: Verlauf der Experimente, CV-Macro-F1 von 0,834 bis 0,905, Validation-Leaderboard 0,9377 (Platz 4)
- Hintergrund: `README.md`, `TEAM.md`, `docs/RESEARCH.md`

## Was das Dashboard zeigen soll (Priorität von oben nach unten)
1. **Experiment-Verlauf:** Wie wir uns Schritt für Schritt verbessert haben (Linie oder Balken), dazu der Leaderboard-Punkt.
2. **Embedding-Karte:** Scatter, nach Klasse eingefärbt, falsch klassifizierte Punkte hervorgehoben. Zeigt, welche Wolkentypen sich ähneln.
3. **Konfusionsmatrix als Heatmap:** Die Hauptverwechslungen sind Cu↔Sc und Ci↔Clear.
4. **Klassenverteilung:** Training gegenüber Vorhersage (gruppierte Balken).
5. Optional: F1 je Klasse.

Gestaltungsidee: Färbe die Klassen nach Wolkenstockwerk (tief, mittel, hoch), passend zum Klimabezug „hohe Wolken wärmen, tiefe kühlen“. Die fachliche Zuordnung kommt vom Team-Meteorologen. Bis seine Antwort da ist, als „vorläufig“ kennzeichnen.

## Regeln
- **LightningChart-API nicht raten.** Schlag jede Funktion in der offiziellen Doku bzw. den Beispielen der installierten Version nach. Belegt ist bisher nur `import lightningchart as lc` und `lc.set_license(KEY)`, aus dem Starter-Notebook `skyclass_starter.ipynb`.
- **Lizenzschlüssel nur aus der Umgebungsvariable** `LIGHTNINGCHART_KEY` lesen, bzw. aus der lokalen `.env`, die gitignored ist. **Nie** im Code oder Notebook. Das Repo ist **öffentlich**.
- Lege deinen Code in **`src/dashboard.py`** an (Start: `python -m src.dashboard`). Andere Dateien in `src/` änderst du nicht, daran arbeiten andere Sessions.
- **Nicht committen und nicht pushen.** Das macht ausschließlich die Session „PythonProject: Git Remote Verbinden“. Sag ihr Bescheid, wenn du fertig bist.
- Nichts hochladen, keine Aufrufe zur Wettbewerbs-API.
- Falls `outputs/dashboard/` fehlt oder leer ist: `python -m src.dashboard_data` ausführen. Es braucht den Worktree `../cumulus18_Hackathon-TUBerlin-2026-12-12-tta/outputs/`.

## Fertig, wenn
- `python -m src.dashboard` das Dashboard ohne Fehler öffnet,
- ein Screenshot pro Diagramm für die Pitch-Folien gespeichert ist (Ort: `docs/dashboard/`),
- du in 5 Zeilen berichtest, was gebaut ist, was nicht und welche API-Stellen du nicht verifizieren konntest.
