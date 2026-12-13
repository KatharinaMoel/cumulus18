"""Semi-supervised: Self-Training mit Pseudo-Labels auf den ungelabelten Bildern (val + test).

python -m src.selftrain          # -> outputs/selftrain_compare.csv

Fair gemessen: In jedem CV-Fold lernt der "Lehrer" nur auf dem Trainingsteil des Folds,
vergibt Pseudo-Labels an die 352 ungelabelten Bilder (nur Embeddings, keine echten Labels),
die sicheren (max. Wahrscheinlichkeit >= Schwelle) kommen mit Gewicht w ins Training.
Gewertet wird auf dem zurückgehaltenen Fold. Gleiche Folds/Seeds wie src.compare_tiles.
Unterschiede unter ~0,015 Macro-F1 gelten als Rauschen.
Klassifikator ist immer die logistische Regression (CLF wird ignoriert), weil nur sie die
Gewichte der Pseudo-Labels (sample_weight) annimmt; so entstand auch selftrain_compare.csv.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from . import config
from .compare_backbones import SEEDS
from .cv import macro_f1, splits
from .train import ALPHA, load_X, make_model

TAGS = ["resnet18_rot4+dinov2_vits14_rot4+phys",
        "resnet18_rot4+dinov2_vits14_rot4+phys+dinov2_vits14_quads"]
# (Schwelle, Gewicht, Runden); None = ohne Pseudo-Labels (Referenz)
VARIANTS = [None, (0.95, 1.0, 1), (0.9, 1.0, 1), (0.8, 1.0, 1), (0.9, 0.5, 1), (0.8, 0.5, 1), (0.9, 1.0, 2)]


def self_train(X, y, U, variant):
    """Fit mit Pseudo-Labels; gibt (Modell, Anzahl genutzter U-Bilder) zurück."""
    model = make_model("logreg").fit(X, y)
    if variant is None:
        return model, 0
    thr, w, rounds = variant
    n_used = 0
    for _ in range(rounds):
        proba = model.predict_proba(U)
        sure = proba.max(1) >= thr
        n_used = int(sure.sum())
        Xa = np.vstack([X, U[sure]])
        ya = np.concatenate([y, model.classes_[proba[sure].argmax(1)]])
        sw = np.concatenate([np.ones(len(y)), np.full(n_used, w)])
        model = make_model("logreg").fit(Xa, ya, logisticregression__sample_weight=sw)
    return model, n_used


def run_fold(X, y, U, tr, te, variant):
    model, n = self_train(X[tr], y[tr], U, variant)
    return te, model.predict(X[te]), n


def main():
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    X_ref = load_X("train", "resnet18")
    folds = {s: splits(X_ref, y, 100, seed=s) for s in SEEDS}
    rows = []
    for tag in TAGS:
        X = load_X("train", tag)
        U = np.vstack([load_X("val", tag), load_X("test", tag)])
        for variant in VARIANTS:
            jobs = [(s, tr, te) for s in SEEDS for tr, te in folds[s]]
            out = Parallel(n_jobs=-1)(delayed(run_fold)(X, y, U, tr, te, variant) for _, tr, te in jobs)
            preds = {s: np.empty_like(y) for s in SEEDS}
            n_used = []
            for (s, _, _), (te, p, n) in zip(jobs, out):
                preds[s][te] = p
                n_used.append(n)
            sc = [macro_f1(y, preds[s]) for s in SEEDS]
            per_cls = np.mean([f1_score(y, preds[s], labels=range(7), average=None, zero_division=0)
                               for s in SEEDS], 0)
            thr, w, r = variant or (None, None, 0)
            rows.append({"merkmale": tag, "schwelle": thr, "gewicht": w, "runden": r,
                         "pseudo_n": float(np.mean(n_used)), "alpha": ALPHA,
                         "macro_f1": np.mean(sc), "std": np.std(sc),
                         **{f"f1_{c}": round(float(v), 3) for c, v in enumerate(per_cls)}})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(config.OUT_DIR / "selftrain_compare.csv", index=False)


if __name__ == "__main__":
    main()
