"""Wie stark schönt die zufällige CV? Vergleich zufällig vs. gruppiert.

python -m src.cv_compare
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from . import config
from .cv import macro_f1, splits
from .train import load_X, make_model


def main():
    X = load_X("train")
    X_ref = load_X("train", "resnet18")  # Ersatz-Tage immer aus ResNet18 -> gleiche Folds wie train.py
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    rows = []
    for n_groups in [None, 300, 150, 100, 50, 25]:
        scores = []
        for seed in (0, 1, 2):  # Clustering + Folds schwanken -> mitteln
            cv = splits(X_ref, y, n_groups, seed=seed)
            pred = cross_val_predict(make_model(), X, y, cv=cv, n_jobs=-1)
            scores.append(macro_f1(y, pred))
        rows.append({"gruppen": n_groups or "zufällig", "macro_f1": np.mean(scores), "std": np.std(scores)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(config.OUT_DIR / "cv_compare.csv", index=False)


if __name__ == "__main__":
    main()
