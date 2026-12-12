"""Zentrale Einstellungen: Pfade, Klassen, Backbone, Bildgröße, Seed."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Datensatz: data/manifest.csv (image_id, split[train|validation|test], path, label)
MANIFEST = DATA_DIR / "manifest.csv"
# Bilder sind 769x769 RGBA, Fisheye-Kreis bereits per Alpha maskiert (Ecken schwarz)
USE_EXTRA_MASK = False

# Laut Wettbewerbsseite: eine CSV mit val + test, Spalten image_id,prediction (int 0-6), Metrik Macro-F1
SUB_ID_COL, SUB_PRED_COL = "image_id", "prediction"
CLASSES = {
    0: "Clear sky", 1: "Cumulonimbus / Nimbostratus", 2: "Cumulus",
    3: "Stratocumulus / Altostratus", 4: "Stratus", 5: "Cirrostratus / Cirrus",
    6: "Altocumulus / Cirrocumulus",
}

IMG_SIZE = 224
# "resnet18", "efficientnet_b0", "dinov2_vits14"; Kombination mit "+": "resnet18+dinov2_vits14"
# Zusatz "_rotN": Rotations-TTA, Embedding gemittelt über N Drehungen (src/features.py)
# "phys": physikalische Bildmerkmale aus src/physical.py (95 Werte)
# Standard = bestes eingereichtes Modell (Validation-Leaderboard 0,9588 mit CLF=vote aus src/train.py; mit CLF=logreg 0,9571):
# TTA-Embeddings + phys + Quadranten von DINOv2 und ResNet18
# Davor: "...+phys+dinov2_vits14_quads" (0,9551)
# Vorher: "resnet18_rot4+dinov2_vits14_rot4+phys" (Leaderboard 0,9377)
BACKBONE = os.environ.get("BACKBONE", "resnet18_rot4+dinov2_vits14_rot4+phys+dinov2_vits14_quads+resnet18_quads")
SEED = 42
