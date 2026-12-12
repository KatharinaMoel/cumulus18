# Forschungsstand: Wolkenklassifikation auf Ganzhimmel-Bildern mit ML

Recherche 12.12.2026 für den AI4Land-Hackathon (TU Berlin): 3 Subagenten, je eine Ansatzfamilie.
Alle Quellen wurden von den Subagenten geöffnet. **9 von 9 Stichproben** habe ich selbst per Crossref oder arXiv-API gegengeprüft (Titel, Autoren, Jahr, Venue).
Details mit Fundstellen stehen in `research/01-…`, `02-…` und `03-…`, Ungeprüftes jeweils im Abschnitt „not verified“.

**Gilt für:** Klassifikation von Wolkentypen auf Bildern bodengebundener Kameras (Tag).
**Gilt nicht direkt für unsere Zahlen:** Die Literatur berichtet meist **Accuracy** auf anderen Datensätzen und mit anderen Klasseneinteilungen. Unsere Metrik ist **Macro-F1**. Viele hohe Werte (88–98 %) beruhen auf zufälligen Neuaufteilungen oder groben Klassen und sind deshalb nicht vergleichbar.

## Die 3 führenden Ansatzfamilien

### 1. Handgemachte Merkmale + klassische Klassifikatoren (2008–2015, heute als Ergänzung)
Farbe (Rot/Blau-Verhältnis, Kanaldifferenzen), Textur (GLCM, LBP) und Bedeckungsgrad, klassifiziert mit kNN, SVM oder Bayes.
- Heinle et al. 2010: fast unser 7-Klassen-Schema, 12 Merkmale, kNN. Auf zufällig gezogenen Bildern 74,6 %, **Stratocumulus nur 41 %** (Tab. 5). Typische Verwechslungen: Cu/Ci/Clear bei wenig Bedeckung sowie Sc/St/Cb als Übergangsformen. — *Automatic cloud classification of whole sky images*, AMT, doi:10.5194/amt-3-557-2010
- Cheng & Yu 2015: Statistikmerkmale und LBP zusammen sind besser als jedes für sich. Kacheln mit Mehrheitsentscheid schlagen das ganze Bild. — AMT, doi:10.5194/amt-8-1173-2015
- Calbó & Sabburg 2008: 62 % bei 8 Klassen, 76 % bei 5 Klassen. — JTECH, doi:10.1175/2007JTECHA959.1

### 2. CNN + Transfer Learning (seit ~2017, Standard)
Eigene CNNs (CloudNet, DeepCloud) oder auf ImageNet vortrainierte Netze, eingefroren oder feinjustiert.
- **Am nächsten an unserem Aufbau:** Bou Dagher et al. 2026, eingefrorenes ResNet50 + kleiner Kopf auf dem offiziellen GCD-Testsatz → **Macro-F1 0,70**. Mit 1.000–2.000 Labels liegt der Wert schon bei 0,67–0,69 (Tab. 2). Preprint, nicht begutachtet. — arXiv:2609.26631
- Für „Fine-Tuning gegenüber eingefrorenen Features auf demselben Split“ fand sich **keine kontrollierte Zahl**. Das müssen wir selbst messen.
- Ein eingefrorenes VGG16 fällt auf fremden Kameras von 97,8 % auf 75–76 % (Wendt et al., Tab. 2). — doi:10.5194/amt-2022-217
- Voting über mehrere vortrainierte Netze: Manzo & Pellino 2021, arXiv:2103.04667

### 3. Transformer, multimodal, selbstüberwacht (seit ~2020, Forschungsfront)
- Wetterdaten (Temperatur, Feuchte, Druck, Wind) + Bild: MMFN auf MGCD (Liu et al. 2020, doi:10.3390/rs12030464). MMST mit Swin V2: 91,30 % gegenüber 88,22 % nur mit Bild (Wei et al. 2023, doi:10.3390/s23094222). **Für uns nicht nutzbar**, weil wir keine Wetterdaten haben.
- Transformer liegen etwa 1–2 Punkte vor CNNs, mit Grad-CAM (Li et al. 2022, doi:10.3390/rs14163978). Das gilt aber für 4.000–30.000 Bilder auf GPU.
- Selbstüberwachtes Vortraining auf Ganzhimmel-Bildern: Fabel et al. 2022, AMT, doi:10.5194/amt-15-797-2022 (Segmentierung). Kontrastiv: Lv et al. 2022, doi:10.3390/rs14225821.
- Eingefrorene DINOv3-Embeddings + Linear-Probe: LenghuSky-8 (CVPR Findings 2026, arXiv:2603.16429), allerdings **Segmentierung, nicht Wolkentypen**.

## Regeln für uns (CPU, 1.381 Bilder, Macro-F1)

| Regel | Beleg |
|---|---|
| Eingefrorene vortrainierte Embeddings + linearer Klassifikator als Kern | Bou Dagher 2026; eigene gruppierte CV: 0,834 Macro-F1 mit ResNet18 (Mittel über 3 Seeds, `outputs/cv_compare.csv`) |
| Klassengewichte bzw. Ausgleich der Klassen sind Pflicht (Macro-F1, Klassen 1 und 6 mit ~60 Bildern) | Wettbewerbsregeln; eigene Daten |
| Klassen 2 (Cu) und 6 (Ac/Cc) besonders im Blick behalten, ebenso Sc gegen Cb | Heinle 2010 Tab. 5; Bou Dagher 2026; eigene CV |
| Farb- und Texturmerkmale (R/B, GLCM, LBP) als günstige, erklärbare Ergänzung | Heinle 2010; Cheng & Yu 2015 |
| Als Nächstes stärkere eingefrorene Embeddings testen (DINOv2) | plausibel laut LenghuSky-8, für Wolkentypen **nicht belegt** |
| Kein Fine-Tuning großer Transformer, keine Wetterdaten, kein Pseudo-Labeling | Rechenaufwand; Bou Dagher 2026 (kein konsistenter Gewinn) |
| Erklärbarkeit für den Pitch: Grad-CAM bzw. Patch-Karten plus „Rand-Test“ (Rand maskieren, Vorhersage stabil?) | Li 2022 Fig. 13; Rand-Test nur aus Preprint-Abstract |
| Volle Rotation als Augmentation bzw. TTA für Fisheye | eigene Ableitung, **nicht belegt** |

## Öffentliche Datensätze mit ähnlichen Klassen
GCD (19.000 Bilder, 7 Gruppen, nach Agreement), MGCD (8.000, + Wetterdaten), CCSN (2.543, 11 Klassen, CC0, doi:10.7910/DVN/CADDPD), SWIMCAT (784 Bildstücke, 5 Klassen). Für den Hackathon nicht nötig. Für Pretraining wären sie denkbar, wegen anderer Kameras ist aber Vorsicht geboten (Wendt 2022).
