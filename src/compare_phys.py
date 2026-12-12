"""Bringen die physikalischen Merkmale etwas? Gleiche Folds wie src.compare_backbones.

python -m src.compare_phys      # -> outputs/phys_compare.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from . import config
from .compare_backbones import SEEDS
from .cv import macro_f1, splits
from .train import load_X, make_model

TAGS = ["phys", "resnet18+dinov2_vits14", "resnet18+dinov2_vits14+phys"]


def main():
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    X_ref = load_X("train", "resnet18")
    folds = {s: splits(X_ref, y, 100, seed=s) for s in SEEDS}
    rows = []
    for tag in TAGS:
        X = load_X("train", tag)
        preds = [cross_val_predict(make_model(), X, y, cv=folds[s], n_jobs=4) for s in SEEDS]
        sc = [macro_f1(y, p) for p in preds]
        per_cls = np.mean([f1_score(y, p, labels=range(7), average=None, zero_division=0) for p in preds], 0)
        rows.append({"merkmale": tag, "cv": "group100", "dim": X.shape[1], "macro_f1": np.mean(sc), "std": np.std(sc),
                     **{f"f1_{c}": round(float(v), 3) for c, v in enumerate(per_cls)}})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    pd.DataFrame(rows).to_csv(config.OUT_DIR / "phys_compare.csv", index=False)


if __name__ == "__main__":
    main()
