"""Backbones fair vergleichen: dieselben Folds für alle, 3 Seeds, zufällig + gruppiert.

python -m src.compare_backbones resnet18 dinov2_vits14 resnet18+dinov2_vits14
Ersatz-Tage kommen immer aus den ResNet18-Embeddings, damit sich nur die Merkmale unterscheiden.
Unterschiede unter ~0,015 Macro-F1 sind laut Review Rauschen.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from . import config
from .cv import macro_f1, splits
from .train import load_X, make_model

SEEDS = (0, 1, 2)


def main(tags):
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    X_ref = load_X("train", "resnet18")
    folds = {(n, s): splits(X_ref, y, n, seed=s) for n in (None, 100) for s in SEEDS}
    rows = []
    for tag in tags:
        X = load_X("train", tag)
        for n in (None, 100):
            sc = [macro_f1(y, cross_val_predict(make_model(), X, y, cv=folds[n, s], n_jobs=-1)) for s in SEEDS]
            rows.append({"backbone": tag, "cv": "zufällig" if n is None else f"group{n}",
                         "dim": X.shape[1], "macro_f1": np.mean(sc), "std": np.std(sc)})
            print(rows[-1])
    out = config.OUT_DIR / "backbone_compare.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["resnet18"])
