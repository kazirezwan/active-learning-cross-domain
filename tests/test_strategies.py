import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from al import STRATEGIES, curve_auc, run_active_learning, select
from al.datasets import load_tabular


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategy_returns_unique_valid_indices(name):
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(4), size=50)
    idx = select(name, proba, 10, rng)
    assert len(idx) == 10 and len(set(idx.tolist())) == 10
    assert idx.min() >= 0 and idx.max() < 50


def test_margin_prefers_ambiguous_samples():
    proba = np.array([[0.99, 0.01], [0.51, 0.49], [0.8, 0.2]])
    assert select("margin", proba, 1, np.random.default_rng(0))[0] == 1


def test_entropy_prefers_uniform_samples():
    proba = np.array([[0.9, 0.05, 0.05], [1 / 3, 1 / 3, 1 / 3]])
    assert select("entropy", proba, 1, np.random.default_rng(0))[0] == 1


def test_loop_respects_budget():
    X_tr, X_te, y_tr, y_te = load_tabular(0)
    sizes, accs = run_active_learning(
        X_tr, y_tr, X_te, y_te, lambda: LogisticRegression(max_iter=500),
        "margin", initial=10, budget=40, step=10, seed=0)
    assert sizes == [10, 20, 30, 40]
    assert all(0.0 <= a <= 1.0 for a in accs)
    assert 0.0 <= curve_auc(sizes, accs) <= 1.0


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        select("nope", np.ones((3, 2)) / 2, 1, np.random.default_rng(0))
