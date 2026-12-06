"""CPU LightGBM candidate consuming the team's frozen preprocessing export.

The dependency is imported only when building this route. The shared preprocessor
has already supplied imputed, one-hot-encoded, unscaled numeric columns. This module
only converts that matrix to CSR float32; it never repeats preprocessing or scaling.
``SEARCH_PARAMETERS`` defines the bounded parameter configurations for this experiment.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

VARIANTS = ("baseline", "optimized")
INPUT_KIND = "processed_export"
DATA_LOADER = "classification.data:load_processed"
THRESHOLD_SELECTOR = "classification.experiment:best_f1_threshold_exact"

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
    # Selected on validation using the team's frozen export (2026-12-06).
    # The exact decision threshold is recorded in outputs/lightgbm/selection.json.
    "optimized": {
        **_TUNED_COMMON,
        "n_estimators": 600,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 100,
        "max_depth": 5,
        "reg_lambda": 5.0,
        "class_weight": None,
        "scale_pos_weight": 3.0,
    },
}

# Fixed search configurations, independent of the selected optimized variant.
REFERENCE_PARAMETERS = {
    **_TUNED_COMMON,
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 100,
    "class_weight": "balanced",
}

SEARCH_PARAMETERS: list[dict] = [
    dict(REFERENCE_PARAMETERS),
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


def to_csr_float32(frame):
    """Convert an already prepared numeric matrix without learning any statistic."""
    matrix = sparse.csr_matrix(frame, dtype=np.float32)
    if not np.isfinite(matrix.data).all():
        raise ValueError("processed export matrix must contain only finite float32 values")
    return matrix


def build_model(columns=None, *, variant: str = "baseline") -> Pipeline:
    """Return a fresh, unfitted Pipeline accepting only the processed-export route."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if columns is not None:
        raise ValueError(
            "LightGBM consumes the processed export, not raw-frame column metadata; "
            "use classification.data.load_processed and pass columns=None"
        )
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise ImportError(
            "LightGBM is required for this route; install its CPU wheel with "
            "python -m pip install lightgbm"
        ) from error
    return Pipeline([
        ("matrix", FunctionTransformer(to_csr_float32, accept_sparse=True)),
        ("classifier", LGBMClassifier(**VARIANT_PARAMETERS[variant])),
    ])
