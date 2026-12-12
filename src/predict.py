"""Auf allen Trainingsdaten fitten, EINE Submission für val + test schreiben.

python -m src.predict
"""
import numpy as np
import pandas as pd

from . import config
from .train import make_model


def main():
    tag = config.BACKBONE
    X = np.load(config.OUT_DIR / f"X_train_{tag}.npy")
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(str).values
    model = make_model().fit(X, y)
    parts = []
    for split in ("val", "test"):
        Xs = np.load(config.OUT_DIR / f"X_{split}_{tag}.npy")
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
    out = config.OUT_DIR / f"submission_{tag}.csv"
    sub.to_csv(out, index=False)
    print(f"{out}: {len(sub)} Zeilen")
    print(sub[config.SUB_PRED_COL].map(config.CLASSES).value_counts())


if __name__ == "__main__":
    main()
