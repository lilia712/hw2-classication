"""Candidate 1 (owner 2): L2-regularised logistic regression.

Family: linear / probabilistic. One global decision surface over the 978 encoded columns;
each coefficient states the direction of the effect on the default odds, and L2 keeps the
many correlated one-hot columns from blowing up.

Input: the frozen preprocessing export `outputs/data/processed_*.csv` (already imputed and
encoded, **not** scaled). Standardisation is therefore the only fitted step left, and it sits
inside this Pipeline so it is fitted on the training part only -- also inside any future
cross-validation fold.

Variants (values selected on the validation part; see `docs/analysis/logistic.md`):

* `baseline`  -- C=1.0, `class_weight=None`, threshold 0.5. The untouched reference point.
* `optimized` -- C=0.3, `class_weight=None`, threshold chosen on validation (0.15).

Reweighting the minority class was measured as an alternative to moving the threshold, and
it did **not** beat the threshold-only configuration; the grid is in
`outputs/logistic/selection.json`.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VARIANTS = ("baseline", "optimized")

VARIANT_PARAMETERS: dict[str, dict] = {
    "baseline": {"C": 1.0, "class_weight": None},
    "optimized": {"C": 0.3, "class_weight": None},
}

_RAW_INPUT_ERROR = (
    "candidate 'logistic' consumes outputs/data/processed_*.csv, not raw frames: "
    "the preprocessing export already contains the imputation and one-hot encoding. "
    "See src/classification/experiments/logistic/data.py and docs/analysis/logistic.md"
)


def build_model(columns=None, *, variant: str = "baseline") -> Pipeline:
    """Return a fresh, unfitted Pipeline for the already-encoded design matrix.

    `columns` exists only for signature compatibility with the shared entry points and is
    unused (pass `None`). Passing a raw-frame column map is an error: this candidate never
    reads raw CSVs.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if columns is not None:
        raise ValueError(_RAW_INPUT_ERROR)
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs", max_iter=3000, random_state=42,
            **VARIANT_PARAMETERS[variant])),
    ])
