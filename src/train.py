"""Klassifikator auf Embeddings, stratifizierte 5-fold-CV, F1 + Konfusionsmatrix.

python -m src.train
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .cv import macro_f1, splits

N_GROUPS = 100  # Ersatz-Tage; None = zufällige (geschönte) Folds


def make_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, alpha=2.0, class_weight="balanced"))  # alpha = 1/C


def main():
    tag = config.BACKBONE
    X = np.load(config.OUT_DIR / f"X_train_{tag}.npy")
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    cv = splits(X, y, N_GROUPS)
    pred = cross_val_predict(make_model(), X, y, cv=cv, n_jobs=-1)
    labels = list(range(len(config.CLASSES)))
    res = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": tag, "cv": f"group{N_GROUPS}" if N_GROUPS else "random", "model": "logreg_alpha2_balanced",
        "f1_macro": macro_f1(y, pred),  # offizielle Wettbewerbsmetrik
        "f1_weighted": f1_score(y, pred, average="weighted"),
    }
    print(classification_report(y, pred, digits=3))
    print({k: v for k, v in res.items() if k.startswith("f1")})
    rep = classification_report(y, pred, output_dict=True)
    json.dump({"labels": labels,
               "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
               "f1_per_class": {c: rep[str(c)]["f1-score"] for c in labels}},
              open(config.OUT_DIR / "cv_metrics.json", "w"), indent=2)
    log = config.OUT_DIR / "experiments.csv"
    pd.DataFrame([res]).to_csv(log, mode="a", header=not log.exists(), index=False)


if __name__ == "__main__":
    main()
