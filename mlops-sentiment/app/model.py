"""Versioned sentiment models. Trained locally, deterministic."""
import csv, hashlib
from functools import lru_cache
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
TRAIN, GOLDEN = ROOT / "data/train.csv", ROOT / "data/golden.csv"

VERSIONS = {
    "1.0.0": {"ngram_max": 1, "C": 1.0, "train_rows": 90, "flip_labels": False},   # baseline
    "1.1.0": {"ngram_max": 2, "C": 10.0, "train_rows": 120, "flip_labels": False},  # candidate
    "1.2.0": {"ngram_max": 1, "C": 1.0, "train_rows": 120, "flip_labels": True},   # bad on purpose
}

def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]

@lru_cache
def get_model(version):
    p = VERSIONS[version]
    x, y = load_csv(TRAIN)
    # take rows evenly from both classes
    half, mid = p["train_rows"] // 2, len(x) // 2
    idx = list(range(half)) + list(range(mid, mid + half))
    x, y = [x[i] for i in idx], [y[i] for i in idx]
    if p["flip_labels"]:  # simulates a labelling bug
        y = ["negative" if v == "positive" else "positive" for v in y]
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, p["ngram_max"])),
                          LogisticRegression(C=p["C"]))
    return model.fit(x, y)
