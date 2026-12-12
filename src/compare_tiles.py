"""Bringen Kachel-Embeddings (src/tiles.py) etwas? Gleiche Folds wie src.compare_backbones.

python -m src.compare_tiles      # -> outputs/tiles_compare.csv
Unterschiede unter ~0,015 Macro-F1 gelten als Rauschen.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from . import config
from .compare_backbones import SEEDS
from .cv import macro_f1, splits
from .train import ALPHA, load_X, make_model

SUBMITTED = "resnet18_rot4+dinov2_vits14_rot4+phys"
TAGS = [
    "dinov2_vits14_rot4",                       # ganzes Bild, Referenz
    "dinov2_vits14_quads",                      # nur Mittel der 4 Viertel
    "dinov2_vits14_tiles",                      # Mitte + Mittel + Max der Viertel
    "dinov2_vits14_rot4+dinov2_vits14_tiles",   # ganzes Bild + Kacheln
    SUBMITTED,                                  # eingereicht
    SUBMITTED + "+dinov2_vits14_quads",
    SUBMITTED + "+dinov2_vits14_tiles",
]


def main():
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    X_ref = load_X("train", "resnet18")
    folds = {s: splits(X_ref, y, 100, seed=s) for s in SEEDS}
    rows = []
    for tag in TAGS:
        X = load_X("train", tag)
        preds = [cross_val_predict(make_model(), X, y, cv=folds[s], n_jobs=5) for s in SEEDS]
        sc = [macro_f1(y, p) for p in preds]
        per_cls = np.mean([f1_score(y, p, labels=range(7), average=None, zero_division=0) for p in preds], 0)
        rows.append({"merkmale": tag, "cv": "group100", "alpha": ALPHA, "dim": X.shape[1],
                     "macro_f1": np.mean(sc), "std": np.std(sc),
                     **{f"f1_{c}": round(float(v), 3) for c, v in enumerate(per_cls)}})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(config.OUT_DIR / "tiles_compare.csv", index=False)


if __name__ == "__main__":
    main()
