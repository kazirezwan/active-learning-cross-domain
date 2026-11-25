"""Download the UCI Sentiment Labelled Sentences files (text domain).

Source: Kotzias, D., Denil, M., De Freitas, N., & Smyth, P. (2015).
From Group to Individual Labels using Deep Features. KDD.
Original: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
Mirror used here: https://github.com/atharvajk98/UCI-Sentiment-Analysis
"""
from pathlib import Path
import urllib.request

BASE = "https://raw.githubusercontent.com/atharvajk98/UCI-Sentiment-Analysis/master/Dataset/"
FILES = ["amazon_cells_labelled.txt", "imdb_labelled.txt", "yelp_labelled.txt"]
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        if target.exists():
            print(f"exists  {target}")
            continue
        urllib.request.urlretrieve(BASE + name, target)
        print(f"saved   {target}")
