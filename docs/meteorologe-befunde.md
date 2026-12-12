# Befunde des Meteorologen und ihre Prüfung (12.12.2026)

Der Meteorologe hat auf einer Bewertungsseite die 48 Trainingsbilder gesehen, bei denen das Modell in der
gruppierten CV am sichersten falsch lag. 40 davon hat er beurteilt (`outputs/meteo_review.csv`).

| Urteil | Anzahl |
|---|---|
| Label stimmt (Modell irrt) | 22 |
| Modell stimmt (Label falsch) | 9 |
| Grenzfall | 9 |

Häufigste Merkmale: Sonne/Blendung 16, Bildfehler/Tropfen 6, Dunst/Trübung 4.

Seine drei allgemeinen Beobachtungen haben unabhängige Prüfungen (Subagenten, CV-Protokoll wie im README,
LogReg, Seed 0) so eingeordnet:

## 1. Starke Sonnenblendung

- Ein einfaches Sättigungsmaß (Anteil der Pixel im Fisheye-Kreis mit RGB ≥ 250) erkennt die Bilder, die er als
  geblendet markiert hat: Median 0,092 gegenüber 0,0035 bei den übrigen bewerteten Fehlern.
- **Die Fehlerquote steigt damit nicht:** 8,7 % im untersten gegen 9,0 % im obersten Quartil (U-förmig).
  Blendung kommt in den Fehlern vor, weil sie in sonnigen Bildern überall vorkommt.
- Folge: kein Blendungs-Merkmal eingebaut.

## 2. Falsche Labels, auch im Testteil

- 9 von 40 sicheren Fehlern sind laut Meteorologe Label-Fehler, 9 weitere Grenzfälle.
- Gewertet wird gegen die Original-Labels. Ein Teil der verbleibenden Fehler ist deshalb kein Modellfehler,
  und 100 % auf diesem Datensatz sind unplausibel.
- **Korrekturen ins Training übernommen** (9 Labels geändert, 9 Grenzfälle entfernt), fair gemessen gegen die
  Original-Labels, 3 Seeds, Standardmodell: **0,9176 ± 0,002 statt 0,9183 ± 0,003, kein Gewinn**
  (`outputs/relabel_compare.csv`, `src/relabel_cv.py`). 18 von 1381 Bildern sind zu wenig, um messbar zu wirken.
  Zudem enthalten auch die Wertungsdaten falsche Labels.
- **Confident Learning** (automatische Schätzung, 2 von 3 Seeds, LogReg): etwa 2 % der Trainingslabels verdächtig
  (26–33 von 1381), 40–45 % davon in Stratocumulus/Altostratus, Clear sky sauber. Ob automatisches Entfernen hilft,
  konnte der faire, verschachtelte Test vor Abgabeschluss nicht mehr klären.
- Die CV-Baseline schwankt allein zwischen zwei Seeds um etwa 0,02. Leaderboard-Unterschiede unter etwa 0,02 sind
  deshalb kaum aussagekräftig.

## 3. Wolken nur am Rand, Mitte fast frei

- Bestätigt sich als Tendenz: Im Viertel mit Wolken am stärksten am Rand 37 Fehler statt etwa 27 nach
  Klassenmix (Chi², p = 0,04, ein Seed).
- Das erklärt höchstens etwa 10 der 107 Fehler, vor allem Stratocumulus → Cumulus.
- Folge: kein eigenes Rand-Merkmal. Die physikalischen Merkmale enthalten schon Zenit-, Mitte- und Horizontwerte.

## Fazit

Die größte verbleibende Fehlerquelle ist nicht die Bildqualität, sondern die Abgrenzung von Stratocumulus
gegenüber Stratus und Cumulus, dazu ein Anteil falscher oder uneindeutiger Labels.
