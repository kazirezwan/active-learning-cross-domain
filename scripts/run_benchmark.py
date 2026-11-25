"""Run every strategy on every domain for many seeds and summarise.

Example:
    python scripts/run_benchmark.py --seeds 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from al import STRATEGIES, curve_auc, run_active_learning  # noqa: E402
from al.datasets import DOMAINS  # noqa: E402

CONFIG = {  # initial labels, budget, query size per round
    "image": dict(initial=20, budget=300, step=20),
    "tabular": dict(initial=10, budget=150, step=10),
    "text": dict(initial=20, budget=500, step=20),
}


def model_factory():
    return LogisticRegression(max_iter=2000, C=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    args = ap.parse_args()

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    records, curves = [], {}
    t0 = time.time()
    for domain in args.domains:
        cfg = CONFIG[domain]
        for strat in STRATEGIES:
            all_accs = []
            for seed in range(args.seeds):
                X_tr, X_te, y_tr, y_te = DOMAINS[domain](seed)
                sizes, accs = run_active_learning(
                    X_tr, y_tr, X_te, y_te, model_factory, strat, seed=seed, **cfg)
                all_accs.append(accs)
                records.append(dict(domain=domain, strategy=strat, seed=seed,
                                    auc=curve_auc(sizes, accs), final_acc=accs[-1]))
            curves[(domain, strat)] = (sizes, np.mean(all_accs, axis=0))
        print(f"{domain:8s} done ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(records)
    df.to_csv(out / "runs.csv", index=False)
    summ = (df.groupby(["domain", "strategy"])
              .agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"),
                   final_mean=("final_acc", "mean"), final_std=("final_acc", "std"))
              .reset_index())
    summ["rank_in_domain"] = summ.groupby("domain")["auc_mean"].rank(ascending=False).astype(int)
    summ.to_csv(out / "summary.csv", index=False)

    # How often would a small study (3 seeds) crown a different winner than
    # the full study? Strategies that give identical results on every seed
    # (entropy, least confidence and margin coincide on binary tasks) are
    # merged first so that ties are not counted as disagreements.
    flips = {}
    rng = np.random.default_rng(123)
    for domain in args.domains:
        piv = df[df.domain == domain].pivot(index="seed", columns="strategy", values="auc")
        merged = {}
        for col in piv.columns:
            key = tuple(np.round(piv[col].values, 12))
            merged.setdefault(key, []).append(col)
        piv = pd.DataFrame({"/".join(v): piv[v[0]] for v in merged.values()})
        best_full = piv.mean().idxmax()
        trials = 2000
        diff = sum(piv.loc[rng.choice(piv.index, 3, replace=False)].mean().idxmax() != best_full
                   for _ in range(trials))
        flips[domain] = dict(distinct_strategies=list(piv.columns), best_full=best_full,
                             p_wrong_winner_3_seeds=round(diff / trials, 3))
    (out / "seed_sensitivity.json").write_text(json.dumps(flips, indent=2))

    fig, axes = plt.subplots(1, len(args.domains), figsize=(5 * len(args.domains), 4))
    axes = np.atleast_1d(axes)
    for ax, domain in zip(axes, args.domains):
        for strat in STRATEGIES:
            s, a = curves[(domain, strat)]
            ax.plot(s, a, label=strat, lw=2 if strat != "random" else 1.5,
                    ls="--" if strat == "random" else "-")
        ax.set_title(f"{domain} (mean of {args.seeds} seeds)")
        ax.set_xlabel("labelled samples")
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    print(summ.to_string(index=False))
    print(json.dumps(flips, indent=2))


if __name__ == "__main__":
    main()
