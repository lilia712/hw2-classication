"""CPU LightGBM candidate with a baseline and bounded training-CV alternatives.

The dependency is imported only when building this route. The shared preprocessor
supplies an encoded sparse matrix; these configurations therefore use no native
categorical-feature parameters. ``SEARCH_PARAMETERS`` contains complete estimator
parameter dictionaries: the previous optimized configuration and nine alternatives.
"""
from __future__ import annotations

from sklearn.pipeline import Pipeline

from classification.data import ResolvedColumns
from classification.features import build_preprocessor

VARIANTS = ("baseline", "optimized")
THRESHOLD_SELECTOR = "classification.experiments.lightgbm.selection:choose_threshold"

_COMMON = {
    "device_type": "cpu",
    "n_jobs": 4,
    "random_state": 42,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}

_TUNED_COMMON = {
    **_COMMON,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
}

VARIANT_PARAMETERS: dict[str, dict] = {
    "baseline": {
        **_COMMON,
        "n_estimators": 100,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "reg_lambda": 0.0,
        "class_weight": None,
    },
    # Retained after training-CV and validation comparison (2026-12-02).
    # The exact decision threshold is recorded in outputs/lightgbm/selection.json.
    "optimized": {
        **_TUNED_COMMON,
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 100,
        "class_weight": "balanced",
    },
}

# Snapshot independent of VARIANT_PARAMETERS: freezing a new winner must not alter
# the earlier comparison configuration or the first training-CV trial.
PREVIOUS_PARAMETERS = {
    **_TUNED_COMMON,
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 100,
    "class_weight": "balanced",
}

SEARCH_PARAMETERS: list[dict] = [
    dict(PREVIOUS_PARAMETERS),
    *[
        {
            **_TUNED_COMMON,
            "n_estimators": trees,
            "learning_rate": rate,
            "num_leaves": leaves,
            "min_child_samples": minimum,
            "max_depth": depth,
            "reg_lambda": penalty,
            "class_weight": weight,
            "scale_pos_weight": positive_weight,
        }
        for trees, rate, leaves, minimum, depth, penalty, weight, positive_weight in (
            (300, 0.05, 15, 50, 5, 2.0, None, 1.0),
            (600, 0.03, 15, 100, 5, 5.0, None, 1.0),
            (300, 0.05, 31, 100, 6, 5.0, None, 1.0),
            (600, 0.03, 31, 200, 6, 10.0, None, 1.0),
            (300, 0.05, 15, 100, -1, 5.0, "balanced", 1.0),
            (600, 0.03, 31, 100, 6, 5.0, "balanced", 1.0),
            (300, 0.05, 31, 50, 6, 2.0, None, 3.0),
            (600, 0.03, 15, 100, 5, 5.0, None, 3.0),
            (600, 0.03, 31, 200, -1, 10.0, None, 6.0),
        )
    ],
]


def build_model(columns: ResolvedColumns, *, variant: str = "baseline") -> Pipeline:
    """Return a fresh, unfitted raw-frame Pipeline for one named variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise ImportError(
            "LightGBM is required for this route; install its CPU wheel with "
            "python -m pip install lightgbm"
        ) from error
    return Pipeline([
        ("preprocess", build_preprocessor(columns, scale=False)),
        ("classifier", LGBMClassifier(**VARIANT_PARAMETERS[variant])),
    ])
