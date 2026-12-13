"""Fertige Tabellen für das LightningChart-Dashboard -> outputs/dashboard/*.csv

python -m src.dashboard_data
Modell = eingereichte Submission (Validation Macro-F1 0,9377, Rang 4):
TTA-Embeddings (resnet18_rot4 + dinov2_vits14_rot4) + phys, LogReg alpha=32.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .cv import splits
from .train import load_X

TTA = Path(os.environ.get("TTA_DIR", config.OUT_DIR))  # TTA-Embeddings liegen seit dem Merge in outputs/
OUT = config.OUT_DIR / "dashboard"
SHORT = ["Clear", "Cb/Ns", "Cu", "Sc/As", "St", "Ci/Cs", "Ac/Cc"]


def X(split):
    return np.hstack([np.load(TTA / f"X_{split}_{t}_rot4.npy") for t in ("resnet18", "dinov2_vits14")]
                     + [load_X(split, "phys")])


def main():
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(config.OUT_DIR / "train_meta.csv")
    y = meta["label"].astype(int).values
    Xtr = X("train")
    model = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, alpha=32, class_weight="balanced"))
    folds = splits(load_X("train", "resnet18"), y, 100, seed=0)
    P = cross_val_predict(model(), Xtr, y, cv=folds, method="predict_proba", n_jobs=-1)
    pred = P.argmax(1)

    # 1) Klassenverteilung Training + Vorhersage auf val/test
    sub = pd.read_csv(config.OUT_DIR / "submission_rot4+phys_alpha32.csv")
    pd.DataFrame({"klasse": range(7), "name": [config.CLASSES[i] for i in range(7)], "kurz": SHORT,
                  "train": np.bincount(y, minlength=7),
                  "vorhersage_val_test": np.bincount(sub.prediction, minlength=7)}).to_csv(OUT / "klassen.csv", index=False)
    # 2) Konfusionsmatrix (gruppierte CV, out-of-fold), lang + breit
    cm = confusion_matrix(y, pred, labels=range(7))
    pd.DataFrame(cm, index=SHORT, columns=SHORT).to_csv(OUT / "konfusion_matrix.csv")
    pd.DataFrame([{"wahr": SHORT[i], "vorhergesagt": SHORT[j], "anzahl": int(cm[i, j])} for i in range(7) for j in range(7)]
                 ).to_csv(OUT / "konfusion_lang.csv", index=False)
    # 3) F1 je Klasse
    pd.DataFrame({"kurz": SHORT, "f1": f1_score(y, pred, labels=range(7), average=None)}).to_csv(OUT / "f1_je_klasse.csv", index=False)
    # 4) Embedding-Karte (UMAP 2D) mit Label, Vorhersage, Sicherheit
    import umap
    Z = umap.UMAP(n_neighbors=20, min_dist=0.15, random_state=config.SEED).fit_transform(StandardScaler().fit_transform(Xtr))
    pd.DataFrame({"image_id": meta["id"], "x": Z[:, 0], "y": Z[:, 1], "label": y, "label_kurz": [SHORT[i] for i in y],
                  "vorhersage": pred, "richtig": pred == y, "sicherheit": P.max(1).round(3)}).to_csv(OUT / "embedding_umap.csv", index=False)
    # 5) Experiment-Verlauf (gemessene Werte, Quellen in den CSVs daneben)
    pd.DataFrame([
        ("1", "ResNet18 eingefroren + LogReg", 0.834, None, "outputs/backbone_compare.csv"),
        ("2", "+ DINOv2 ViT-S/14", 0.880, None, "outputs/backbone_compare.csv"),
        ("3", "+ physikalische Merkmale", 0.895, None, "outputs/phys_compare.csv"),
        ("4", "Drehungen (TTA, 4×90°)", 0.896, None, "Worktree rotation-tta"),
        ("5", "TTA + physikalisch", 0.899, None, "Zweitmeinung/eigene Rechnung"),
        ("6", "TTA + physikalisch, alpha=32", 0.905, 0.9377, "eigene Rechnung; Leaderboard"),
    ], columns=["schritt", "modell", "cv_macro_f1_gruppiert", "validation_leaderboard", "quelle"]).to_csv(OUT / "experimente.csv", index=False)
    print("geschrieben:", sorted(p.name for p in OUT.iterdir()))
    print("OOF Macro-F1:", round(f1_score(y, pred, labels=range(7), average="macro"), 4))


if __name__ == "__main__":
    main()
