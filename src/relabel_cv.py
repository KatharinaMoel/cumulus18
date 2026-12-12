"""Fairer Vergleich mit/ohne Meteorologen-Urteile über 3 Seeds (gleiche Folds), gewertet gegen die Original-Labels.

python -m src.relabel_cv outputs/meteo_review.csv
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config
from .compare_backbones import SEEDS
from .cv import macro_f1, splits
from .relabel import corrected_labels
from .train import CLF, load_X, make_model


def main(review_csv):
    meta = pd.read_csv(config.OUT_DIR / "train_meta.csv")
    y = meta["label"].astype(int).values
    X, Xr = load_X("train", config.BACKBONE), load_X("train", "resnet18")
    y_new, keep, _ = corrected_labels(review_csv, meta["id"], y)
    print(f"{CLF}: {int((y_new != y).sum())} Labels geändert, {int((~keep).sum())} Bilder aus dem Training")
    res = {"ohne Urteile": [], "mit Urteilen": []}
    pc = {k: [] for k in res}
    for s in SEEDS:
        pa, pb = np.empty_like(y), np.empty_like(y)
        for tr, te in splits(Xr, y, 100, seed=s):
            pa[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
            t2 = tr[keep[tr]]
            pb[te] = make_model().fit(X[t2], y_new[t2]).predict(X[te])
        for k, p in (("ohne Urteile", pa), ("mit Urteilen", pb)):
            res[k].append(macro_f1(y, p))
            pc[k].append(f1_score(y, p, labels=range(7), average=None))
    for k in res:
        print(f"{k:13s} Macro-F1 gegen Original-Labels {np.mean(res[k]):.4f} ± {np.std(res[k]):.4f}"
              f"  je Klasse {np.round(np.mean(pc[k], 0), 3)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else config.OUT_DIR / "meteo_review.csv")
