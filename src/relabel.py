"""Meteorologen-Urteile aus der Fehlergalerie ins Training übernehmen und fair messen.

python -m src.relabel review/label_review.csv

label_wrong -> Label auf correct_label, ambiguous -> aus dem Training, label_ok -> unverändert.
Die CV trainiert mit den korrigierten Labels, gewertet wird gegen die ORIGINAL-Labels:
Die Wertungsdaten tragen ja auch die Original-Etiketten.
"""
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from . import config
from .cv import macro_f1, splits
from .train import ALPHA, N_GROUPS, load_X, make_model


def corrected_labels(review_csv, ids: pd.Series, y: np.ndarray):
    """-> (y_neu, keep-Maske, Review-Tabelle)."""
    rev = pd.read_csv(review_csv, dtype={"image_id": str})
    rev = rev[rev["verdict"].notna()].set_index("image_id")
    unknown = set(rev.index) - set(ids)
    assert not unknown, f"Unbekannte IDs in {review_csv}: {sorted(unknown)[:5]}"
    y_new, keep = y.copy(), np.ones(len(y), bool)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    for iid, r in rev.iterrows():
        i = pos[iid]
        if r.verdict == "label_wrong" and pd.notna(r.correct_label):
            y_new[i] = int(r.correct_label)
        elif r.verdict == "ambiguous":
            keep[i] = False
    return y_new, keep, rev


def main(review_csv):
    tag = config.BACKBONE
    X = load_X("train", tag)
    meta = pd.read_csv(config.OUT_DIR / "train_meta.csv")
    y = meta["label"].astype(int).values
    y_new, keep, rev = corrected_labels(review_csv, meta["id"], y)
    print(f"{len(rev)} Urteile: {rev.verdict.value_counts().to_dict()}")
    print(f"-> {int((y_new != y).sum())} Labels geändert, {int((~keep).sum())} Bilder aus dem Training genommen")

    # Folds wie src.train (Original-Labels für die Stratifizierung -> identische Folds)
    pred = np.empty_like(y)
    for tr, te in splits(load_X("train", "resnet18"), y, N_GROUPS):
        tr = tr[keep[tr]]
        pred[te] = make_model().fit(X[tr], y_new[tr]).predict(X[te])

    f1_orig, f1_corr = macro_f1(y, pred), macro_f1(y_new, pred)
    print(f"Macro-F1 gegen Original-Labels (fair, vergleichbar mit 0,900): {f1_orig:.4f}")
    print(f"Macro-F1 gegen korrigierte Labels (nur Info, geschönt):       {f1_corr:.4f}")

    # Für den Pitch: Urteile je Verwechslungspaar
    rev["paar"] = rev["label"].map(config.CLASSES) + " → " + rev["pred"].map(config.CLASSES)
    print(pd.crosstab(rev["paar"], rev["verdict"], margins=True).to_string())

    log = config.OUT_DIR / "experiments.csv"
    pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "backbone": tag,
                   "cv": f"group{N_GROUPS}" if N_GROUPS else "random",
                   "model": f"logreg_alpha{ALPHA:g}_balanced_relabel{len(rev)}",
                   "f1_macro": f1_orig, "f1_weighted": np.nan}]).to_csv(log, mode="a", header=False, index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else config.ROOT / "review" / "label_review.csv")
