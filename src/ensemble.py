"""Late Fusion: ein Klassifikator je Merkmalsblock, Wahrscheinlichkeiten gewichtet mitteln.

python -m src.ensemble                 # OOF-Vergleich -> outputs/ensemble_compare.csv
python -m src.ensemble --write NAME    # beste Kombination fitten -> outputs/submission_ens_NAME.csv

Bisher hängen wir alle Blöcke zu einem Vektor zusammen; dann bestimmt die Dimension das Gewicht
(phys: 95 von 1887 Werten). Hier bekommt jeder Block ein eigenes Modell, gemittelt wird über
Log-Wahrscheinlichkeiten (geometrisches Mittel) oder Wahrscheinlichkeiten (arithmetisch).
Folds wie in src/train.py (Ersatz-Tage aus ResNet18, 100 Gruppen), 3 Seeds.
Vergleich gepaart: Bootstrap über dieselben OOF-Vorhersagen (Hinweis aus der Fable-Prüfung).
"""
import itertools
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from . import config
from .cv import macro_f1, splits
from .train import load_X, make_model

STANDARD = config.BACKBONE  # konkateniertes Standardmodell als Referenz
SEEDS = (42, 0, 1)


def members() -> dict[str, str]:
    """Name -> Merkmals-Tag. Neue Blöcke nur, wenn ihre .npy existieren."""
    m = {
        "konk": STANDARD,
        "cnn": "resnet18_rot4+resnet18_quads",
        "dino": "dinov2_vits14_rot4+dinov2_vits14_quads",
        "vitb": "dinov2_vitb14_rot4",
        "phys": "phys",
    }
    for name, tag in {"pstat": "dinov2_vits14_pstat_rot4", "cnx": "convnext_small_rot4"}.items():
        if (config.OUT_DIR / f"X_train_{tag}.npy").exists():
            m[name] = tag
    return m


def oof_probs(tag, y, folds):
    return cross_val_predict(make_model(), load_X("train", tag), y, cv=folds, method="predict_proba", n_jobs=-1)


def combine(P: dict, w: dict, geo: bool):
    acc = 0
    for k, wk in w.items():
        if wk:
            acc = acc + wk * (np.log(np.clip(P[k], 1e-6, 1)) if geo else P[k])
    return acc


def main():
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    mem = members()
    print("Mitglieder:", mem)
    P = {s: {} for s in SEEDS}
    for s in SEEDS:
        folds = splits(load_X("train", "resnet18"), y, 100, seed=s)
        for name, tag in mem.items():
            P[s][name] = oof_probs(tag, y, folds)
            print(f"seed {s} {name}: {macro_f1(y, P[s][name].argmax(1)):.4f}", flush=True)
    np.save(config.OUT_DIR / "P_oof.npy", {s: P[s] for s in SEEDS}, allow_pickle=True)

    names = list(mem)
    grid = [0, 0.25, 0.5, 1]
    rows = []
    for ws in itertools.product(grid, repeat=len(names)):
        if sum(ws) == 0:
            continue
        w = dict(zip(names, ws))
        for geo in (False, True):
            f = [macro_f1(y, combine(P[s], w, geo).argmax(1)) for s in SEEDS]
            rows.append({**w, "geo": geo, "macro_f1": np.mean(f), "std": np.std(f)})
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(config.OUT_DIR / "ensemble_compare.csv", index=False)
    base = [macro_f1(y, P[s]["konk"].argmax(1)) for s in SEEDS]
    print(f"\nStandard (konkateniert, vote): {np.mean(base):.4f} ± {np.std(base):.4f}")
    print(df.head(15).to_string(index=False))

    # gepaarter Bootstrap: beste Kombination gegen Standard, über Bilder, je Seed
    best = df.iloc[0]
    wb = {k: best[k] for k in names}
    rng = np.random.default_rng(0)
    diffs = []
    for s in SEEDS:
        pa, pb = P[s]["konk"].argmax(1), combine(P[s], wb, bool(best["geo"])).argmax(1)
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            diffs.append(macro_f1(y[i], pb[i]) - macro_f1(y[i], pa[i]))
    d = np.array(diffs)
    print(f"\nBeste vs. Standard, gepaarter Bootstrap: Δ = {d.mean():+.4f}, 90 %: [{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}], P(Δ>0) = {(d > 0).mean():.2f}")


def write(name: str, w: dict, geo: bool):
    """Jedes Mitglied auf allen Trainingsdaten fitten, val + test kombinieren, Submission schreiben."""
    y = pd.read_csv(config.OUT_DIR / "train_meta.csv")["label"].astype(int).values
    mem = members()
    parts = []
    for split in ("val", "test"):
        Ps = {k: make_model().fit(load_X("train", mem[k]), y).predict_proba(load_X(split, mem[k]))
              for k, wk in w.items() if wk}
        meta = pd.read_csv(config.OUT_DIR / f"{split}_meta.csv")
        parts.append(pd.DataFrame({config.SUB_ID_COL: meta["id"],
                                   config.SUB_PRED_COL: combine(Ps, w, geo).argmax(1).astype(int)}))
    sub = pd.concat(parts, ignore_index=True)
    order = pd.read_csv(config.DATA_DIR / "sample_submission.csv")[config.SUB_ID_COL]
    assert set(order) == set(sub[config.SUB_ID_COL])
    sub = sub.set_index(config.SUB_ID_COL).loc[order].reset_index()
    assert len(sub) == 352 and sub[config.SUB_ID_COL].is_unique
    out = config.OUT_DIR / f"submission_ens_{name}.csv"
    sub.to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--write":
        df = pd.read_csv(config.OUT_DIR / "ensemble_compare.csv")
        best = df.iloc[0]
        names = [c for c in df.columns if c not in ("geo", "macro_f1", "std")]
        write(sys.argv[2], {k: best[k] for k in names}, bool(best["geo"]))
    else:
        main()
