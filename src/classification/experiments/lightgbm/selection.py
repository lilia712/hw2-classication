"""Training-only cross-validation selection and validation threshold selection.

Hyperparameters are ranked by mean out-of-fold Average Precision, then ROC-AUC.
Every fold fits a fresh complete Pipeline on its own training rows. This module
never requests the validation or test part while searching hyperparameters.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from classification.data import write_split_rows
from classification.experiment import classification_metrics
from classification.reporting import save_json
from classification.runner import predict_scores

from . import model

CV_SEED = 42


def verify_frozen_split(prepared, manifest):
    """Refuse a changed ID, target, part or source-row assignment before fitting."""
    expected = pd.read_csv(manifest)
    actual = write_split_rows(prepared.split)
    try:
        pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    except AssertionError as error:
        raise ValueError("split differs from the frozen split manifest") from error


def choose_threshold(y_true, y_score) -> tuple[float, float]:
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


def search_parameters(prepared, output, *, folds=3):
    """Rank the bounded configurations using only stratified training-set folds.

    ``fit_seconds`` includes the fold's preprocessing and estimator fit. Fold standard
    deviations are population standard deviations (``ddof=0``), not confidence intervals.
    Completed trials are saved after every configuration so interrupted searches remain
    inspectable. Validation and test data are never requested here.
    """
    if isinstance(folds, bool) or not isinstance(folds, Integral) or folds < 2:
        raise ValueError("folds must be an integer >= 2")
    folds = int(folds)
    if not model.SEARCH_PARAMETERS:
        raise ValueError("SEARCH_PARAMETERS must contain at least one configuration")
    train = prepared.split.part("train")
    target = np.asarray(train.target).ravel()
    if len(target) != len(train.frame) or not np.isin(target, (0, 1)).all():
        raise ValueError("training targets must be aligned binary labels")
    labels, counts = np.unique(target, return_counts=True)
    if len(labels) != 2 or counts.min() < folds:
        raise ValueError("each training class must have at least folds rows")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=CV_SEED)
    partitions = list(splitter.split(train.frame, target))
    trials = []
    rule = "max mean training-CV Average Precision, then mean ROC-AUC; first trial on ties"
    payload = {"stage": "train_cv", "fit_parts": ["train"], "cv_seed": CV_SEED,
               "n_splits": folds, "trials": trials, "selection_rule": rule}
    for index, parameters in enumerate(model.SEARCH_PARAMETERS):
        fold_rows = []
        for fit_positions, score_positions in partitions:
            estimator = model.build_model(prepared.columns, variant="baseline")
            estimator.set_params(**{f"classifier__{key}": value
                                    for key, value in parameters.items()})
            start = perf_counter()
            estimator.fit(train.frame.iloc[fit_positions], target[fit_positions])
            fit_seconds = perf_counter() - start
            scores = predict_scores(estimator, train.frame.iloc[score_positions])
            truth = target[score_positions]
            fold_rows.append({
                "average_precision": float(average_precision_score(truth, scores)),
                "roc_auc": float(roc_auc_score(truth, scores)),
                "fit_seconds": float(fit_seconds),
            })
        average_precision = [row["average_precision"] for row in fold_rows]
        auc = [row["roc_auc"] for row in fold_rows]
        trial = {
            "index": index,
            "parameters": dict(parameters),
            "folds": fold_rows,
            "mean_average_precision": float(np.mean(average_precision)),
            "std_average_precision": float(np.std(average_precision, ddof=0)),
            "mean_roc_auc": float(np.mean(auc)),
            "std_roc_auc": float(np.std(auc, ddof=0)),
            "fit_seconds": float(sum(row["fit_seconds"] for row in fold_rows)),
        }
        trials.append(trial)
        save_json(payload, Path(output) / "cv_selection.json")
        print(f"LightGBM training-CV trial {index + 1}/{len(model.SEARCH_PARAMETERS)} "
              f"AP={trial['mean_average_precision']:.4f} "
              f"AUC={trial['mean_roc_auc']:.4f} fit={trial['fit_seconds']:.1f}s", flush=True)
    payload["winner"] = max(trials, key=lambda trial: (
        trial["mean_average_precision"], trial["mean_roc_auc"]))
    save_json(payload, Path(output) / "cv_selection.json")
    return payload
