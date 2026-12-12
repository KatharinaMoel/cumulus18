"""Auf allen Trainingsdaten fitten, EINE Submission für val + test schreiben.

python -m src.predict
RELABEL=review/label_review.csv python -m src.predict   # mit Meteorologen-Urteilen (src.relabel)
"""
import os

import numpy as np
import pandas as pd

from . import config
from .train import load_X, make_model


def main():
    tag = config.BACKBONE
    X = load_X("train", tag)
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    relabel = os.environ.get("RELABEL")
    suffix = ""
    if relabel:
        from .relabel import corrected_labels
        y, keep, _ = corrected_labels(relabel, pd.read_csv(config.OUT_DIR / "train_meta.csv")["id"], y)
        X, y, suffix = X[keep], y[keep], "_relabel"
    model = make_model().fit(X, y)
    parts = []
    for split in ("val", "test"):
        Xs = load_X(split, tag)
        meta = pd.read_csv(config.OUT_DIR / f"{split}_meta.csv")
        parts.append(pd.DataFrame({config.SUB_ID_COL: meta["id"],
                                   config.SUB_PRED_COL: model.predict(Xs).astype(int)}))
    sub = pd.concat(parts, ignore_index=True)
    sample = config.DATA_DIR / "sample_submission.csv"
    if sample.exists():  # Reihenfolge und ID-Menge exakt wie in der Beispiel-Datei
        order = pd.read_csv(sample)[config.SUB_ID_COL]
        assert set(order) == set(sub[config.SUB_ID_COL]), "IDs weichen von sample_submission ab"
        sub = sub.set_index(config.SUB_ID_COL).loc[order].reset_index()
    assert len(sub) == 175 + 177, f"Erwartet 352 Zeilen, habe {len(sub)}"
    assert sub[config.SUB_ID_COL].is_unique
    from .train import CLF
    suffix += "" if CLF == "logreg" else f"_{CLF}"
    out = config.OUT_DIR / f"submission_{tag}{suffix}.csv"
    sub.to_csv(out, index=False)
    print(f"{out}: {len(sub)} Zeilen")
    print(sub[config.SUB_PRED_COL].map(config.CLASSES).value_counts())


if __name__ == "__main__":
    main()
