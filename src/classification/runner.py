"""Shared experiment plumbing: one dataset preparation, one evaluation harness.

Raw-frame candidates share data preparation and stratified splits. The logistic candidate
consumes the data owner's frozen export, with its preprocessing differences documented in
docs/README.md. Model development never scores `Master_Test_Set.csv`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (BinaryDataset, ColumnTypes, ResolvedColumns, StratifiedSplit,
                   UnlabelledDataset, load_column_types, load_events, load_master,
                   load_master_unlabelled, make_split, resolve_columns)
from .experiment import classification_metrics
from .features import assemble_features
from .reporting import plot_confusion, plot_metric_bars, save_json, save_predictions

DEFAULT_DATA_DIR = Path("dataset_risk")
DEFAULT_OUTPUT_ROOT = Path("outputs")

# Event families that may be joined onto the Master rows.
EVENT_FILES = {
    "log": ("LogInfo_Training_Set.csv", "loginfo"),
    "update": ("Userupdate_Info_Training_Set.csv", "userupdate"),
}

# The unlabelled files are only for the optional `final --holdout` submission demo; the
# graded evaluation always uses the labelled test part of the split.
HOLDOUT_FILES = {
    "log": ("LogInfo_Test_Set.csv", "loginfo"),
    "update": ("Userupdate_Info_Test_Set.csv", "userupdate"),
}


@dataclass(frozen=True)
class Prepared:
    """The split, the resolved column groups and the provenance of the prepared dataset."""

    split: StratifiedSplit
    columns: ResolvedColumns
    types: ColumnTypes
    events: tuple[str, ...]
    sources: dict[str, str]

    @property
    def dataset(self) -> BinaryDataset:
        return self.split.dataset


def prepare_dataset(data_dir=None, *, seed: int = 42, val_fraction: float = 0.15,
                    test_fraction: float = 0.15,
                    events: tuple[str, ...] = ("log", "update")) -> Prepared:
    """Load Master (+ optional event aggregates), then split.

    The aggregates are row-local (see `features.assemble_features`), so building them before
    the split cannot leak: each listing's features depend only on its own `Idx`. Fitted
    transforms stay inside the Pipeline that `run_route` fits on the training part only.
    """
    directory = Path(data_dir or DEFAULT_DATA_DIR)
    unknown = set(events) - set(EVENT_FILES)
    if unknown:
        raise ValueError(f"unknown event families: {sorted(unknown)}")

    types = load_column_types(directory / "var_info.csv")
    master = load_master(directory / "Master_Training_Set.csv")

    tables = {}
    for name in events:
        filename, kind = EVENT_FILES[name]
        tables[name] = load_events(directory / filename, kind)

    design = assemble_features(master.frame, master.ids,
                               log=tables.get("log"), update=tables.get("update"))
    dataset = master.replace_frame(design)
    split = make_split(dataset, seed=seed, val_fraction=val_fraction,
                       test_fraction=test_fraction)
    columns = resolve_columns(design, types)

    sources = {"master": str(directory / "Master_Training_Set.csv"),
               "var_info": str(directory / "var_info.csv")}
    for name in events:
        sources[name] = str(directory / EVENT_FILES[name][0])
    return Prepared(split=split, columns=columns, types=types, events=tuple(events),
                    sources=sources)


def prepare_holdout(data_dir=None, *, events: tuple[str, ...] = ("log", "update")) -> UnlabelledDataset:
    """Assemble the unlabelled `Master_Test_Set.csv` design frame for `final --holdout`."""
    directory = Path(data_dir or DEFAULT_DATA_DIR)
    unknown = set(events) - set(HOLDOUT_FILES)
    if unknown:
        raise ValueError(f"unknown event families: {sorted(unknown)}")

    master = load_master_unlabelled(directory / "Master_Test_Set.csv")
    tables = {name: load_events(directory / HOLDOUT_FILES[name][0], HOLDOUT_FILES[name][1])
              for name in events}
    design = assemble_features(master.frame, master.ids,
                               log=tables.get("log"), update=tables.get("update"))
    return UnlabelledDataset(design, master.ids, str(directory / "Master_Test_Set.csv"))


def predict_scores(estimator, frame: pd.DataFrame) -> np.ndarray:
    """Positive-class probability; every route's estimator must expose `predict_proba`."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(f"{type(estimator).__name__} must implement predict_proba")
    probabilities = np.asarray(estimator.predict_proba(frame))
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("predict_proba must return one column per class")
    classes = list(getattr(estimator, "classes_", [0, 1]))
    return probabilities[:, classes.index(1)]


def add_data_arguments(parser) -> None:
    """The data/split flags shared by every route's command line."""
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--events", nargs="*", default=["log", "update"],
                        choices=["log", "update"],
                        help="event tables to aggregate onto the Master rows")


def compare_runs(results: list, output_dir, *, title: str) -> dict:
    """Write `comparison.json` + `comparison.png` for runs evaluated on the same part."""
    if not results:
        raise ValueError("no runs to compare")
    stages = {result.stage for result in results}
    if len(stages) != 1:
        raise ValueError(f"runs must share one evaluation part, got {sorted(stages)}")
    directory = Path(output_dir)
    payload = {
        "stage": results[0].stage,
        "rows": [{"name": result.name, "threshold": result.threshold,
                  **result.metrics} for result in results],
    }
    save_json(payload, directory / "comparison.json")
    plot_metric_bars([result.row for result in results], directory / "comparison.png",
                     title=title)
    return payload


@dataclass(frozen=True)
class RunResult:
    name: str
    stage: str
    metrics: dict
    threshold: float
    output_dir: Path
    y_true: np.ndarray = field(repr=False)
    y_score: np.ndarray = field(repr=False)
    ids: np.ndarray = field(repr=False)

    @property
    def row(self) -> dict:
        """One flat row for comparison tables and bar charts."""
        return {"name": self.name, **{key: value for key, value in self.metrics.items()
                                      if isinstance(value, float)}}


def run_route(name: str, estimator, split: StratifiedSplit, *, variant: str = "baseline",
              fit_parts: tuple[str, ...] = ("train",), eval_part: str = "validation",
              threshold: float = 0.5, output_dir=None, metadata: dict | None = None) -> RunResult:
    """Fit on `fit_parts`, score `eval_part`, write `metrics.json` / `predictions.csv` / plot."""
    if eval_part in fit_parts:
        raise ValueError(f"evaluation part {eval_part!r} must not be used for fitting")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be inside [0, 1]")

    frames = [split.part(part).frame for part in fit_parts]
    targets = [split.part(part).target for part in fit_parts]
    x_fit = pd.concat(frames, ignore_index=True)
    y_fit = np.concatenate(targets)

    estimator.fit(x_fit, y_fit)

    evaluated = split.part(eval_part)
    scores = predict_scores(estimator, evaluated.frame)
    metrics = classification_metrics(evaluated.target, scores, threshold=threshold)

    directory = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_ROOT / name
    save_predictions(evaluated.ids, evaluated.target, scores, threshold=threshold,
                     path=directory / "predictions.csv")
    save_json({
        "name": name,
        "variant": variant,
        "stage": eval_part,
        "fit_parts": list(fit_parts),
        "split_seed": split.seed,
        "threshold": float(threshold),
        "metrics": metrics,
        "data": dict(metadata or {}),
    }, directory / "metrics.json")
    plot_confusion(metrics, directory / "confusion.png", title=f"{name} ({eval_part})")

    return RunResult(name=name, stage=eval_part, metrics=metrics, threshold=float(threshold),
                     output_dir=directory, y_true=evaluated.target, y_score=scores,
                     ids=evaluated.ids)
