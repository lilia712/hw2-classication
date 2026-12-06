"""Metrics shared by every route.

One definition for every model keeps the comparison fair: accuracy, precision, recall and
F1 at a fixed decision threshold, plus ROC-AUC over the continuous score. The project's
positive class is the *defaulting* loan (target = 1), so precision and recall below always
describe the defaulters, not the good loans.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.metrics import precision_recall_curve

DEFAULT_THRESHOLD = 0.5
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _validated(y_true, y_score, *, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).ravel()
    score = np.asarray(y_score, dtype=float).ravel()
    if truth.shape != score.shape:
        raise ValueError("truth and scores must have the same shape")
    if truth.size < 2:
        raise ValueError("need at least two rows")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("truth must contain only 0 and 1")
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    if score.min() < 0.0 or score.max() > 1.0:
        raise ValueError("scores must stay inside [0, 1]")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be inside [0, 1]")
    if np.unique(truth).size != 2:
        raise ValueError("ROC-AUC needs both classes in the evaluated rows")
    return truth.astype(np.int8), score


def classification_metrics(y_true, y_score, *, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Accuracy / precision / recall / F1 at `threshold`, plus ROC-AUC."""
    truth, score = _validated(y_true, y_score, threshold=threshold)
    predicted = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_rows": int(truth.size),
        "n_positive": int(truth.sum()),
        "predicted_positive_rate": float(predicted.mean()),
    }


def threshold_table(y_true, y_score, *, thresholds=None) -> list[dict]:
    """Sweep decision thresholds; the model itself never sees this table.

    A 7 % positive rate makes 0.5 an arbitrary choice: the default threshold is chosen on
    the validation part only, then frozen for the test part.
    """
    truth = np.asarray(y_true).ravel()
    score = np.asarray(y_score, dtype=float).ravel()
    if truth.shape != score.shape or truth.size < 2:
        raise ValueError("truth and scores must be aligned vectors of length >= 2")
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    rows = []
    for threshold in thresholds:
        metrics = classification_metrics(truth, score, threshold=float(threshold))
        rows.append({key: metrics[key] for key in
                     ("threshold", "accuracy", "precision", "recall", "f1")})
    return rows


def best_f1_threshold(y_true, y_score, *, thresholds=None) -> tuple[float, float]:
    """Return (threshold, f1) maximising F1 on the rows supplied -- validation only."""
    table = threshold_table(y_true, y_score, thresholds=thresholds)
    best = max(table, key=lambda row: (row["f1"], row["recall"]))
    return float(best["threshold"]), float(best["f1"])


def best_f1_threshold_exact(y_true, y_score) -> tuple[float, float]:
    """Return the maximum-F1 observed-score threshold, using validation rows only.

    The caller supplies the validation vectors; this pure function reads no dataset.
    Scores must be finite probabilities and truth must contain both binary classes.
    All unique observed scores are evaluated with the project's ``score >= threshold``
    rule. Equal F1 values prefer greater recall, then the lower threshold.
    """
    truth = np.asarray(y_true).ravel()
    scores = np.asarray(y_score, dtype=float).ravel()
    # Reuse the public metric validation for alignment, binary classes, finite scores
    # and probability bounds, rather than maintaining a second input contract.
    classification_metrics(truth, scores, threshold=0.5)
    _, recall, thresholds = precision_recall_curve(truth, scores)
    n_positive = int(truth.sum())
    # Integer counts avoid floating arithmetic making mathematically equal F1 values
    # unequal when precision and recall are combined in different proportions.
    true_positive = np.rint(recall[:-1] * n_positive).astype(np.int64)
    predicted_positive = len(scores) - np.searchsorted(np.sort(scores), thresholds, side="left")
    f1 = 2.0 * true_positive / (n_positive + predicted_positive)
    best = max(range(len(thresholds)),
               key=lambda index: (f1[index], recall[index], -thresholds[index]))
    return float(thresholds[best]), float(f1[best])
