"""Direction B reference implementation: a single decision tree, then a random forest.

Direction B ("tree and ensemble models") is a group decision; the concrete algorithm inside it
is the direction owner's call. This file is the starting point: a single tree for the
"before" number and a forest for the "after" number. Swapping in gradient boosting means
editing this module only -- `run.py` and the shared plumbing stay put.

Why trees: they split on thresholds, so monotone rescaling is irrelevant and interactions
between the 226 Master fields are learned automatically. The price is variance, which is what
the forest buys back by averaging many de-correlated trees.

`baseline` and `optimized` differ in structure, not only in a number:

* baseline  -- one depth-8 tree. Interpretable, high variance.
* optimized -- 300 trees, `max_features="sqrt"`, `min_samples_leaf=5`, balanced subsampling.

Both consume the same design frame; no scaling is needed, so the numeric block skips the
StandardScaler that the logistic route uses.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from classification.data import ResolvedColumns
from classification.features import build_preprocessor

VARIANTS = ("baseline", "optimized")

TREE_PARAMETERS = {
    "max_depth": 8,
    "min_samples_leaf": 100,
    "class_weight": "balanced",
    "random_state": 42,
}

FOREST_PARAMETERS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": 42,
}


def build_model(columns: ResolvedColumns, *, variant: str = "baseline") -> Pipeline:
    """Return a fresh, unfitted Pipeline that accepts the prepared design frame."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    estimator = (DecisionTreeClassifier(**TREE_PARAMETERS) if variant == "baseline"
                 else RandomForestClassifier(**FOREST_PARAMETERS))
    return Pipeline([
        ("preprocess", build_preprocessor(columns, scale=False)),
        ("classifier", estimator),
    ])
