"""Direction C candidate: the midterm's LightGBM configuration, re-fitted on this split.

This is the "reuse" half of the midterm audit: the hyperparameters and the preprocessing
decisions were already validated there, so they are transplanted instead of retuned. It is a
third, optional candidate -- the two graded directions are A (linear/probabilistic) and
B (tree/ensemble), and direction B's owner may choose this family instead.

The dependency is imported lazily so the logistic and tree routes keep working on a machine
without LightGBM. If a directory of offline wheels is available (the midterm ships Windows
CPython 3.11 wheels), point `PYTHONPATH` at it instead of installing anything:

    $env:PYTHONPATH = "src;<pylibs>"
"""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.pipeline import Pipeline

from classification.data import ResolvedColumns
from classification.features import build_preprocessor

PARAMS_PATH = Path(__file__).with_name("params.json")
VARIANTS = ("reuse",)

_INSTALL_HINT = (
    "LightGBM is not importable. Either\n"
    "  python -m pip install -r requirements.txt\n"
    "or reuse offline wheels without installing anything:\n"
    "  $env:PYTHONPATH = \"src;<pylibs>\""
)


def load_config() -> dict:
    """Read the adjacent parameter file; never reads a dataset."""
    config = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    if config.get("model") != "LGBMClassifier":
        raise ValueError("params.json must describe LGBMClassifier")
    parameters = config.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("params.json must contain a parameters object")
    return config


def build_model(columns: ResolvedColumns, *, variant: str = "reuse") -> Pipeline:
    """Return a fresh, unfitted Pipeline that accepts the prepared design frame."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:  # pragma: no cover - depends on the local environment
        raise ImportError(_INSTALL_HINT) from error
    return Pipeline([
        ("preprocess", build_preprocessor(columns, scale=False)),
        ("classifier", LGBMClassifier(**load_config()["parameters"])),
    ])
