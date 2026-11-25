"""Three small benchmark domains: image, tabular and text.

* image   : scikit-learn handwritten digits (8x8 grey images, 10 classes)
* tabular : Wisconsin breast cancer (30 numeric features, 2 classes)
* text    : UCI Sentiment Labelled Sentences (Kotzias et al., KDD 2015),
            3,000 sentences from Amazon, IMDb and Yelp, 2 classes.
            Run `python scripts/download_data.py` first.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def _split(X, y, seed):
    return train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)


def load_image(seed: int = 0):
    d = load_digits()
    X = d.data / 16.0
    return _split(X, d.target, seed)


def load_tabular(seed: int = 0):
    d = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = _split(d.data, d.target, seed)
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_te), y_tr, y_te


def load_text(seed: int = 0):
    files = sorted(DATA_DIR.glob("*_labelled.txt"))
    if not files:
        raise FileNotFoundError("Text data missing. Run: python scripts/download_data.py")
    rows = []
    for f in files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "\t" in line:
                text, label = line.rsplit("\t", 1)
                rows.append((text.strip(), int(label.strip())))
    df = pd.DataFrame(rows, columns=["text", "label"])
    tr_txt, te_txt, y_tr, y_te = _split(df["text"].values, df["label"].values, seed)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr_txt)
    return vec.transform(tr_txt), vec.transform(te_txt), np.asarray(y_tr), np.asarray(y_te)


DOMAINS = {"image": load_image, "tabular": load_tabular, "text": load_text}
