# Active Learning Across Domains

A small, reproducible study of **pool-based active learning** on three data domains (images, tabular data and text). It asks two questions:

1. Does the best query strategy depend on the domain?
2. How many repeated runs do you need before you can trust a comparison between strategies?

Both questions are inspired by *A Cross-Domain Benchmark for Active Learning* (Werner, Burchert, Stubbemann & Schmidt-Thieme, NeurIPS 2024 Datasets & Benchmarks), which argues that active learning methods must be compared across domains and over many repetitions. This repository reproduces that style of evaluation at a small scale on a laptop CPU.

## What is active learning?

Labelling data is expensive. Active learning starts from a few labelled samples, trains a model, and then asks a human to label only the samples the model finds most informative. The goal is to reach high accuracy with as few labels as possible.

## Setup

| Domain | Dataset | Size | Classes | Features |
|---|---|---|---|---|
| image | scikit-learn handwritten digits | 1,797 | 10 | 8×8 pixel intensities |
| tabular | Wisconsin breast cancer | 569 | 2 | 30 numeric features (standardised) |
| text | UCI Sentiment Labelled Sentences (Amazon, IMDb, Yelp) | 3,000 | 2 | TF-IDF, word 1–2-grams |

* **Model:** logistic regression (the same learner in every domain, so only the data changes).
* **Strategies:** random sampling (baseline), least confidence, margin sampling and entropy sampling.
* **Protocol:** 70/30 stratified split, one labelled sample per class plus random samples to start, then query rounds until the budget is spent.
  * image: 20 initial labels, 20 per round, budget 300
  * tabular: 10 initial labels, 10 per round, budget 150
  * text: 20 initial labels, 20 per round, budget 500
* **Repetitions:** **50 seeds** per domain–strategy pair (new split and new initial set per seed).
* **Main metric:** normalised area under the learning curve (AUC), i.e. the mean test accuracy over the whole labelling budget. Higher means the strategy learns faster.

## Results (50 seeds, mean ± std)

| Domain | Strategy | Learning-curve AUC | Final accuracy | Rank |
|---|---|---|---|---|
| image | **margin** | **0.918 ± 0.010** | 0.965 ± 0.006 | 1 |
| image | least confidence | 0.895 ± 0.012 | 0.965 ± 0.006 | 2 |
| image | random | 0.887 ± 0.013 | 0.937 ± 0.012 | 3 |
| image | entropy | 0.874 ± 0.012 | 0.959 ± 0.008 | 4 |
| tabular | **uncertainty** (margin = entropy = least confidence) | **0.968 ± 0.010** | 0.976 ± 0.012 | 1 |
| tabular | random | 0.956 ± 0.014 | 0.970 ± 0.011 | 2 |
| text | **uncertainty** (margin = entropy = least confidence) | **0.680 ± 0.014** | 0.756 ± 0.015 | 1 |
| text | random | 0.658 ± 0.022 | 0.735 ± 0.013 | 2 |

![Learning curves](results/learning_curves.png)

### What the numbers say

* **The best strategy depends on the domain.** On the 10-class image task, margin sampling is clearly best, but **entropy sampling does worse than random** over most of the budget (AUC 0.874 vs 0.887), even though it ends with a higher final accuracy. On the two binary tasks the three uncertainty strategies are mathematically identical (they rank samples the same way when there are only two classes), so their curves overlap and the only real comparison is uncertainty vs random.
* **Uncertainty sampling saves labels on every domain in this study**, but the size of the gain differs: about +1.2 AUC points on tabular data, +2.2 on text and +3.1 (margin) on images.
* **Few repetitions can mislead.** `results/seed_sensitivity.json` resamples 3 seeds out of 50, 2,000 times, and checks whether the 3-seed study would crown the same winner as the 50-seed study. It picks the wrong winner 0.7% of the time on tabular data and 2.9% on text. These gaps are large and clean; for strategies that are closer together, the risk would be higher. That is why the study uses 50 seeds.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py          # text domain (UCI sentences)
python scripts/run_benchmark.py --seeds 50
pytest -q
```

On a 2-core CPU the full run takes about 2 minutes. Outputs are written to `results/`:
`runs.csv` (every run), `summary.csv`, `seed_sensitivity.json` and `learning_curves.png`.

## Repository layout

```
al/
  strategies.py   random, least confidence, margin, entropy
  loop.py         active learning loop + learning-curve AUC
  datasets.py     image, tabular and text loaders
scripts/
  download_data.py
  run_benchmark.py
tests/            unit tests for strategies and the loop
results/          outputs of the 50-seed run
```

## Limitations and next steps

* One learner (logistic regression) and small datasets. Larger models (CNNs, transformers) may change the ranking.
* Batch queries are chosen greedily by uncertainty; diversity-aware methods (e.g. core-set, BADGE) are a natural next step.
* Planned: add a Bangla text domain and an educational dataset, to test whether the domain effect holds for low-resource languages and learning analytics.

## References

* T. Werner, J. Burchert, M. Stubbemann, L. Schmidt-Thieme. *A Cross-Domain Benchmark for Active Learning.* NeurIPS 2024, Datasets and Benchmarks Track. [arXiv:2408.00426](https://arxiv.org/abs/2408.00426)
* B. Settles. *Active Learning Literature Survey.* University of Wisconsin–Madison, Technical Report 1648, 2009.
* D. Kotzias, M. Denil, N. de Freitas, P. Smyth. *From Group to Individual Labels using Deep Features.* KDD 2015 (text dataset).

## Author

**Kazi Rezwan Rashid**, Lecturer in Computer Science and Engineering, Siddheswari University College, Dhaka.
[LinkedIn](https://www.linkedin.com/in/rezwan.rashid) · [Website](https://rezwanrashid.pythonanywhere.com/)

Licensed under the MIT License.
