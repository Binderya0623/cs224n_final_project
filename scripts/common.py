"""Shared paths, loading, fold handling and evaluation helpers.

Every experiment script imports from here so that all comparisons use the same
rows, the same held-out project groups and the same metric definitions.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
EMBED_DIR = ARTIFACTS / "embeddings"
PRED_DIR = ARTIFACTS / "predictions"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FOLD_FILE = RESULTS / "project_folds.csv"

N_FOLDS = 10
INNER_FOLDS = 3
SEED = 224
PCA_DIM = 64


# --------------------------------------------------------------------------- data
def load_table():
    """Return (class_text rows as dict of numpy arrays, metric names, metric matrix).

    Rows of class_text.csv and metrics.csv are in the same order; this is checked.
    Empty strings are kept literally (one Neo4j class normalizes to empty text).
    """
    with (PROCESSED / "class_text.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (PROCESSED / "metrics.csv").open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        metric_rows = list(reader)
    if len(rows) != len(metric_rows):
        raise ValueError("class_text.csv and metrics.csv differ in length")
    for r, m in zip(rows, metric_rows):
        if r["class_id"] != m[0]:
            raise ValueError("class_text.csv and metrics.csv are not aligned")
    table = {k: np.array([r[k] for r in rows], dtype=object) for k in rows[0]}
    table["label"] = table["label"].astype(np.int64)
    X = np.array([[float(v) for v in m[1:]] for m in metric_rows], dtype=np.float64)
    return table, header[1:], X


def load_project_folds():
    with FOLD_FILE.open(encoding="utf8", newline="") as f:
        return {r["project"]: int(r["fold"]) for r in csv.DictReader(f)}


def row_folds(projects):
    mapping = load_project_folds()
    return np.array([mapping[p] for p in projects], dtype=np.int64)


def row_groups(projects):
    """Evaluation group per row (projects sharing code are merged, see make_folds.py)."""
    with FOLD_FILE.open(encoding="utf8", newline="") as f:
        mapping = {r["project"]: r["group"] for r in csv.DictReader(f)}
    return np.array([mapping[p] for p in projects], dtype=object)


def inner_group_folds(groups, k=INNER_FOLDS):
    """Deterministic group k-fold: largest groups first, each to the lightest fold.

    Used both for the outer split (k=10, over all projects) and for the inner
    split of a training set (k=3) used only to choose decision thresholds.
    Returns an integer fold id per row.
    """
    names, counts = np.unique(groups, return_counts=True)
    order = sorted(zip(names, counts), key=lambda t: (-t[1], t[0]))
    load = np.zeros(k, dtype=np.int64)
    assign = {}
    for name, count in order:
        target = int(np.argmin(load))
        assign[name] = target
        load[target] += count
    return np.array([assign[g] for g in groups], dtype=np.int64)


# --------------------------------------------------------------------- transforms
def signed_log1p(X):
    """Compress the heavy-tailed size/count metrics for the MLP (trees do not need it)."""
    return np.sign(X) * np.log1p(np.abs(X))


# ---------------------------------------------------------------------- metrics
def roc_auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def f1_mcc(y, pred):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = float(np.sum(y & pred))
    fp = float(np.sum(~y & pred))
    fn = float(np.sum(y & ~pred))
    tn = float(np.sum(~y & ~pred))
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return f1, mcc


def evaluate(y, prob, threshold):
    f1, mcc = f1_mcc(y, prob >= threshold)
    return {"auc": roc_auc(y, prob), "f1": f1, "mcc": mcc}


def best_threshold(y, prob):
    """Threshold maximizing MCC on (out-of-fold) predictions from training projects.

    Candidates are 199 quantiles of the predicted scores, which keeps the search
    cheap and independent of the score scale.
    """
    y = np.asarray(y)
    cands = np.unique(np.quantile(prob, np.linspace(0.005, 0.995, 199)))
    best_t, best_m = 0.5, -2.0
    for t in cands:
        _, m = f1_mcc(y, prob >= t)
        if m > best_m:
            best_t, best_m = float(t), m
    return best_t


# --------------------------------------------------------------------- outputs
def append_fold_result(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if new:
            writer.writeheader()
        writer.writerow(record)


def save_predictions(name, class_ids, folds, y, prob, thresholds):
    """Store held-out predictions so that any metric can be recomputed later."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    with (PRED_DIR / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "fold", "label", "prob", "threshold"])
        for cid, k, lab, p in zip(class_ids, folds, y, prob):
            writer.writerow([cid, int(k), int(lab), f"{p:.6f}", f"{thresholds[int(k)]:.6f}"])


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf8")
