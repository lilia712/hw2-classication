"""Writing run artefacts: metrics, per-row scores and figures.

Figures use English labels on purpose: the default Matplotlib font has no CJK glyphs, so
Chinese titles would render as boxes. Written explanations stay in `docs/analysis/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import METRIC_KEYS


def save_json(payload: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def save_predictions(ids, y_true, y_score, *, threshold: float, path) -> Path:
    """Preserve scores at observed-score thresholds; read with float_precision='round_trip'."""
    ids = np.asarray(ids)
    truth = np.asarray(y_true).ravel()
    score = np.asarray(y_score, dtype=float).ravel()
    if not (len(ids) == len(truth) == len(score)):
        raise ValueError("ids, truth and scores must be aligned")
    frame = pd.DataFrame({
        "id": ids,
        "y_true": truth.astype(np.int8),
        "score": score,
        "y_pred": (score >= threshold).astype(np.int8),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", float_format="%.17g", lineterminator="\n")
    return path


def plot_confusion(metrics: dict, path, *, title: str) -> Path:
    """2x2 confusion matrix from an already computed `classification_metrics` result."""
    counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
    figure, axes = plt.subplots(figsize=(4.2, 3.8))
    image = axes.imshow(counts, cmap="Blues")
    for (row, column), value in np.ndenumerate(counts):
        share = value / counts[row].sum() if counts[row].sum() else 0.0
        axes.text(column, row, f"{value}\n{share:.1%}", ha="center", va="center",
                  color="white" if value > counts.max() / 2 else "black", fontsize=10)
    axes.set_xticks([0, 1], ["pred good", "pred default"])
    axes.set_yticks([0, 1], ["true good", "true default"])
    axes.set_title(title)
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_metric_bars(rows: list[dict], path, *, title: str,
                     metrics: tuple[str, ...] = METRIC_KEYS,
                     baseline: str | None = None) -> Path:
    """Grouped bar chart; `rows` need a `name` plus one key per metric."""
    if not rows:
        raise ValueError("no rows to plot")
    names = [row["name"] for row in rows]
    positions = np.arange(len(metrics))
    width = 0.8 / len(rows)

    figure, axes = plt.subplots(figsize=(7.6, 4.2))
    for offset, row in enumerate(rows):
        values = [row.get(metric, np.nan) for metric in metrics]
        axes.bar(positions + offset * width - 0.4 + width / 2, values, width, label=row["name"])
    axes.set_xticks(positions, [metric.replace("_", "-") for metric in metrics])
    axes.set_ylim(0, 1)
    axes.set_ylabel("score")
    axes.set_title(title)
    axes.axhline(0.5, color="grey", linewidth=0.6, linestyle=":")
    if baseline is not None:
        # A dotted reference line at the no-skill rate would be misleading for F1/recall,
        # so the noise floor is only annotated, never drawn.
        axes.annotate(f"baseline: {baseline}", xy=(0.01, 0.02), xycoords="axes fraction",
                      fontsize=7, color="dimgrey")
    axes.legend(fontsize=8)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_threshold_sweep(table: list[dict], path, *, title: str,
                         chosen: float | None = None) -> Path:
    """Precision / recall / F1 against the decision threshold on the validation part."""
    if not table:
        raise ValueError("empty threshold table")
    thresholds = [row["threshold"] for row in table]
    figure, axes = plt.subplots(figsize=(6.0, 4.0))
    for metric in ("precision", "recall", "f1", "accuracy"):
        axes.plot(thresholds, [row[metric] for row in table], label=metric)
    if chosen is not None:
        axes.axvline(chosen, color="black", linestyle="--", linewidth=0.8,
                     label=f"chosen={chosen:.2f}")
    axes.set_xlabel("decision threshold")
    axes.set_ylabel("score")
    axes.set_ylim(0, 1)
    axes.set_title(title)
    axes.legend(fontsize=8)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
