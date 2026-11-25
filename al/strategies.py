"""Query strategies for pool-based active learning.

Every strategy takes the predicted class probabilities of the unlabelled
pool (shape: n_pool x n_classes) and returns the indices of the samples
that should be labelled next.
"""
from __future__ import annotations

import numpy as np


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores (ties broken by index for reproducibility)."""
    k = min(k, len(scores))
    order = np.lexsort((np.arange(len(scores)), -scores))
    return order[:k]


def random_sampling(proba: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(len(proba), size=min(k, len(proba)), replace=False)


def least_confidence(proba: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return _top_k(1.0 - proba.max(axis=1), k)


def margin_sampling(proba: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    part = np.sort(proba, axis=1)
    margin = part[:, -1] - part[:, -2] if proba.shape[1] > 1 else part[:, -1]
    return _top_k(-margin, k)  # smallest margin first


def entropy_sampling(proba: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    p = np.clip(proba, 1e-12, 1.0)
    return _top_k(-(p * np.log(p)).sum(axis=1), k)


STRATEGIES = {
    "random": random_sampling,
    "least_confidence": least_confidence,
    "margin": margin_sampling,
    "entropy": entropy_sampling,
}


def select(name: str, proba: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Choose from {sorted(STRATEGIES)}")
    return np.asarray(STRATEGIES[name](proba, k, rng))
