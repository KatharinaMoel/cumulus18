"""Klassifikator auf Embeddings, gruppierte 5-fach-CV (Ersatz-Tage), F1 + Konfusionsmatrix.

python -m src.train
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .cv import macro_f1, splits

N_GROUPS = 100  # Ersatz-Tage; None = zufällige (geschönte) Folds


def load_X(split: str, tag: str = config.BACKBONE) -> np.ndarray:
    """Gecachte Embeddings; "a+b" hängt mehrere Backbones nebeneinander."""
    return np.hstack([np.load(config.OUT_DIR / f"X_{split}_{t}.npy") for t in tag.split("+")])


ALPHA = float(os.environ.get("ALPHA", 32))  # Regularisierung (= 1/C); 32 = eingereichtes Modell, vorher 2


CLF = os.environ.get("CLF", "vote")  # "vote" (Standard, Leaderboard 0,9588) = Soft-Voting LogReg + SVM (RBF, C=3); "logreg" = nur LogReg


def make_model(clf=None):
    """clf überschreibt CLF, z. B. "logreg" für Skripte, die sample_weight brauchen (selftrain.py)."""
    clf = clf or CLF
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=3000, alpha=ALPHA, class_weight="balanced"))
    if clf == "logreg":
        return lr
    if clf == "vote":  # CV 0,916 gegenüber 0,910 (3 Seeds, outputs/clf_compare.csv), unter der Rauschgrenze
        svc = make_pipeline(StandardScaler(), SVC(C=3, kernel="rbf", class_weight="balanced",
                                                  probability=True, random_state=0))
        return VotingClassifier([("lr", lr), ("svc", svc)], voting="soft")
    raise ValueError(f"CLF={clf!r}")


def main():
    tag = config.BACKBONE
    X = load_X("train", tag)
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    cv = splits(load_X("train", "resnet18"), y, N_GROUPS)  # Ersatz-Tage immer aus ResNet18 -> gleiche Folds für alle Backbones
    pred = cross_val_predict(make_model(), X, y, cv=cv, n_jobs=-1)
    labels = list(range(len(config.CLASSES)))
    res = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "backbone": tag, "cv": f"group{N_GROUPS}" if N_GROUPS else "random", "model": f"{CLF}_alpha{ALPHA:g}_balanced",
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
