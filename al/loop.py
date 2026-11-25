"""The active learning loop and learning-curve summary."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score

from .strategies import select


def run_active_learning(
    X_pool, y_pool, X_test, y_test,
    model_factory: Callable[[], ClassifierMixin],
    strategy: str,
    initial: int,
    budget: int,
    step: int,
    seed: int,
) -> tuple[list[int], list[float]]:
    """Run one active learning experiment.

    Starts from `initial` labelled samples (stratified-random, one per class
    first so every class is present), then repeatedly trains, queries `step`
    samples with `strategy` and adds them, until `budget` labels are used.

    Returns the number of labels used at each round and the test accuracy.
    """
    rng = np.random.default_rng(seed)
    n = len(y_pool)
    classes = np.unique(y_pool)

    labelled = [int(rng.choice(np.flatnonzero(y_pool == c))) for c in classes]
    rest = np.setdiff1d(np.arange(n), labelled)
    extra = max(0, initial - len(labelled))
    labelled += list(rng.choice(rest, size=extra, replace=False))
    labelled_mask = np.zeros(n, dtype=bool)
    labelled_mask[labelled] = True

    sizes, accs = [], []
    while True:
        model = model_factory()
        model.fit(X_pool[labelled_mask], y_pool[labelled_mask])
        sizes.append(int(labelled_mask.sum()))
        accs.append(float(accuracy_score(y_test, model.predict(X_test))))
        if labelled_mask.sum() >= budget or labelled_mask.all():
            break
        pool_idx = np.flatnonzero(~labelled_mask)
        proba = _full_proba(model, X_pool[pool_idx], classes)
        k = min(step, budget - int(labelled_mask.sum()), len(pool_idx))
        chosen = pool_idx[select(strategy, proba, k, rng)]
        labelled_mask[chosen] = True
    return sizes, accs


def _full_proba(model, X, classes) -> np.ndarray:
    """predict_proba aligned to all classes (some may be missing early on)."""
    proba = model.predict_proba(X)
    if proba.shape[1] == len(classes):
        return proba
    full = np.zeros((proba.shape[0], len(classes)))
    for j, c in enumerate(model.classes_):
        full[:, np.searchsorted(classes, c)] = proba[:, j]
    return full


def curve_auc(sizes: list[int], accs: list[float]) -> float:
    """Normalised area under the learning curve (mean accuracy over the budget)."""
    s, a = np.asarray(sizes, float), np.asarray(accs, float)
    if len(s) < 2:
        return float(a[0])
    return float(np.trapezoid(a, s) / (s[-1] - s[0]))
