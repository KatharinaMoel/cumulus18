"""Ehrliche Validierung: Ersatz-"Tage" per Clustering, StratifiedGroupKFold.

Der offizielle Split ist nach Beobachtungstag gruppiert (Starter-Notebook), die
IDs verraten aber keine Tage. Bilder desselben Tages ähneln sich stark (Licht,
Dunst, Wolkenlage) -> wir bündeln ähnliche Bilder und halten Bündel zusammen zurück.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config

N_CLASSES = len(config.CLASSES)


def macro_f1(y_true, y_pred) -> float:
    """Genau wie im Starter-Notebook / Leaderboard."""
    return f1_score(y_true, y_pred, labels=range(N_CLASSES), average="macro", zero_division=0)


def pseudo_days(X: np.ndarray, n_groups: int, seed: int = config.SEED) -> np.ndarray:
    """Ähnliche Bilder bündeln (L2-normierte Embeddings, KMeans)."""
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    return KMeans(n_groups, n_init=4, random_state=seed).fit_predict(Z)


def splits(X, y, n_groups: int | None = 100, n_splits: int = 5, seed: int = config.SEED):
    """n_groups=None -> zufällige (geschönte) Folds, sonst gruppierte."""
    if n_groups is None:
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y))
    g = pseudo_days(X, n_groups, seed)
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, g))
