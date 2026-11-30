"""Direction A reference implementation: regularised logistic regression.

Direction A ("linear and probabilistic models") is a group decision; the concrete algorithm
inside it is the direction owner's call. This file is the starting point: it is the cheapest
interpretable baseline, and it already runs on this dataset. Swapping in a linear SVM, naive
Bayes or LDA means editing this module only -- `run.py` and the shared plumbing stay put.

Why this model: each encoded column receives one coefficient, so the sign of a coefficient
states the direction of the effect on the default odds, and L2 regularisation keeps the ~990
correlated one-hot columns from exploding.

Preprocessing (median/most-frequent imputation, one-hot encoding with rare-category
collapsing, standardisation) comes from `features.build_preprocessor` and sits inside the
Pipeline, so it is refitted on every training fold and never sees validation/test rows.

`baseline` and `optimized` differ in exactly two knobs:

* C            -- inverse L2 strength. Smaller C shrinks coefficients harder.
* class_weight -- `balanced` reweights the 7.3 % minority by n / (2 * n_class).

The optimized values below are the ones suggested by `experiments/robustness`; the owner may
replace them after the algorithm decision. `docs/analysis/direction-a.md` records the reasoning.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.data import ResolvedColumns
from classification.features import build_preprocessor

VARIANTS = ("baseline", "optimized")

VARIANT_PARAMETERS: dict[str, dict] = {
    "baseline": {"C": 1.0, "class_weight": None},
    "optimized": {"C": 0.3, "class_weight": "balanced"},
}


def build_model(columns: ResolvedColumns, *, variant: str = "baseline") -> Pipeline:
    """Return a fresh, unfitted Pipeline that accepts the prepared design frame."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    return Pipeline([
        ("preprocess", build_preprocessor(columns, scale=True)),
        ("classifier", LogisticRegression(
            solver="lbfgs", max_iter=3000, random_state=42, **VARIANT_PARAMETERS[variant])),
    ])
