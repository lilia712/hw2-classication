"""Direction C entry point: imbalance and hyper-parameter analysis.

The grid below is written for direction A's reference implementation (logistic regression);
swapping in another algorithm means editing the estimator here, the analysis framework stays.

Sweeps the two knobs that matter for a 7.3 % positive rate:

* `C`            -- L2 strength (model complexity)
* `class_weight` -- none vs `balanced`
* threshold      -- 0.05 .. 0.95 in 0.05 steps

Only the training part is fitted and only the validation part is scored. The test part is
never opened here, so the final number in `experiments/final` stays honest.

Two selections happen on the same validation rows (C/weight, then threshold). That is mildly
optimistic; `docs/analysis/robustness.md` records the nested-CV alternative used in the
midterm and leaves it as follow-up work.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.experiment import classification_metrics, threshold_table
from classification.features import build_preprocessor
from classification.reporting import plot_threshold_sweep, save_json
from classification.runner import add_data_arguments, prepare_dataset, predict_scores

C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
WEIGHTS = (None, "balanced")
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def _jsonable(value):
    return value.item() if hasattr(value, "item") else value


def plot_grid(frame: pd.DataFrame, path: Path) -> None:
    """F1 at the tuned threshold against C, one line per class weight."""
    figure, axes = plt.subplots(figsize=(6.0, 4.0))
    for weight, group in frame.groupby("class_weight"):
        group = group.sort_values("C")
        axes.plot(group["C"], group["f1_at_chosen"], marker="o",
                  label=f"f1, weight={weight}")
        axes.plot(group["C"], group["roc_auc"], marker="s", linestyle="--",
                  label=f"roc-auc, weight={weight}")
    axes.set_xscale("log")
    axes.set_xlabel("C (inverse L2 strength)")
    axes.set_ylabel("validation score")
    axes.set_ylim(0, 1)
    axes.set_title("Regularisation and class weight (validation part)")
    axes.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output", default="outputs/robustness")
    args = parser.parse_args()

    prepared = prepare_dataset(args.data_dir, seed=args.seed, val_fraction=args.val_fraction,
                               test_fraction=args.test_fraction, events=tuple(args.events))
    train = prepared.split.part("train")
    validation = prepared.split.part("validation")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for C in C_GRID:
        for weight in WEIGHTS:
            model = Pipeline([
                ("preprocess", build_preprocessor(prepared.columns, scale=True)),
                ("classifier", LogisticRegression(C=C, class_weight=weight, solver="lbfgs",
                                                  max_iter=3000, random_state=args.seed)),
            ])
            model.fit(train.frame, train.target)
            score = predict_scores(model, validation.frame)
            at_half = classification_metrics(validation.target, score, threshold=0.5)
            table = threshold_table(validation.target, score, thresholds=THRESHOLDS)
            best = max(table, key=lambda row: (row["f1"], row["recall"]))

            label = f"C={C:g}, weight={weight or 'none'}"
            curves[label] = table
            rows.append({
                "label": label, "C": C, "class_weight": weight or "none",
                "roc_auc": at_half["roc_auc"],
                "accuracy_at_0.5": at_half["accuracy"],
                "precision_at_0.5": at_half["precision"],
                "recall_at_0.5": at_half["recall"],
                "f1_at_0.5": at_half["f1"],
                "chosen_threshold": best["threshold"],
                "precision_at_chosen": best["precision"],
                "recall_at_chosen": best["recall"],
                "f1_at_chosen": best["f1"],
            })
            print(f"{label:28s} auc={at_half['roc_auc']:.4f} f1@0.5={at_half['f1']:.4f} "
                  f"f1@tuned={best['f1']:.4f} (t={best['threshold']:.2f})")

    frame = pd.DataFrame(rows).sort_values(["class_weight", "C"]).reset_index(drop=True)
    frame.to_csv(output / "regularisation.csv", index=False, encoding="utf-8")
    plot_grid(frame, output / "regularisation.png")

    winner = frame.sort_values(["f1_at_chosen", "roc_auc"], ascending=False).iloc[0]
    plot_threshold_sweep(curves[winner["label"]], output / "threshold_curve.png",
                         title=f"Threshold sweep on validation ({winner['label']})",
                         chosen=float(winner["chosen_threshold"]))
    rows_out = [{key: _jsonable(value) for key, value in row.items()} for row in rows]
    save_json({
        "stage": "validation",
        "grid": {"C": list(C_GRID), "class_weight": [w or "none" for w in WEIGHTS],
                 "thresholds": [float(t) for t in THRESHOLDS]},
        "sweep": rows_out,
        "recommended": {key: _jsonable(value) for key, value in winner.to_dict().items()},
        "caveat": "C/weight and threshold were both selected on the same validation rows; "
                  "the test part stays untouched and the selection optimism is documented in "
                  "docs/analysis/robustness.md",
        "data": {"events": list(prepared.events), "split": prepared.split.summary(),
                 "sources": prepared.sources},
    }, output / "recommendation.json")
    print(f"recommended: {winner['label']} threshold={winner['chosen_threshold']:.2f} "
          f"f1={winner['f1_at_chosen']:.4f}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
