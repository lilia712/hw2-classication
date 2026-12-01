"""Candidate 1 entry point (owner 2): logistic regression on the frozen preprocessing export.

Two steps:

1. **Selection** (only when `optimized` is requested): fit one train-only model per
   `(C, class_weight)` cell, score the validation part, and pick the cell with the best F1 at
   its own best threshold. Written to `outputs/logistic/selection.json` as evidence.
2. **Variant runs**: `baseline` at threshold 0.5, `optimized` at the threshold selected in
   step 1; both go through the shared `runner.run_route`, so artefacts and metric definitions
   are identical to every other candidate.

The test part is never touched here; `experiments/final` owns the one-shot test evaluation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from classification.experiment import best_f1_threshold, classification_metrics
from classification.reporting import save_json
from classification.runner import compare_runs, predict_scores, run_route

from .data import load_processed
from .model import VARIANT_PARAMETERS, VARIANTS, build_model

C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
WEIGHTS = (None, "balanced")

CAVEAT = (
    "C, class_weight and the threshold are all selected on the same validation rows, so the "
    "reported F1 is mildly optimistic; the test part stays untouched and is used once by "
    "experiments/final at the frozen threshold"
)


def selection_grid(split, *, output_dir) -> dict:
    """Fit one train-only model per grid cell; rank by F1 at that cell's best threshold."""
    train = split.part("train")
    validation = split.part("validation")
    rows = []

    for C in C_GRID:
        for weight in WEIGHTS:
            started = time.time()
            model = build_model(variant="baseline").set_params(
                classifier__C=C, classifier__class_weight=weight)
            model.fit(train.frame, train.target)
            scores = predict_scores(model, validation.frame)

            at_half = classification_metrics(validation.target, scores, threshold=0.5)
            threshold, _ = best_f1_threshold(validation.target, scores)
            at_tuned = classification_metrics(validation.target, scores, threshold=threshold)
            rows.append({
                "C": C,
                "class_weight": weight or "none",
                "roc_auc": round(at_half["roc_auc"], 4),
                "accuracy_at_0.5": round(at_half["accuracy"], 4),
                "f1_at_0.5": round(at_half["f1"], 4),
                "threshold": threshold,
                "accuracy_at_tuned": round(at_tuned["accuracy"], 4),
                "precision_at_tuned": round(at_tuned["precision"], 4),
                "recall_at_tuned": round(at_tuned["recall"], 4),
                "f1_at_tuned": round(at_tuned["f1"], 4),
                "seconds": round(time.time() - started, 1),
            })
            print(f"  C={C:<5g} weight={str(weight):9s} auc={rows[-1]['roc_auc']:.4f} "
                  f"f1@0.5={rows[-1]['f1_at_0.5']:.4f} f1@{threshold:.2f}={rows[-1]['f1_at_tuned']:.4f}")

    winner = max(rows, key=lambda row: (row["f1_at_tuned"], row["roc_auc"]))
    payload = {
        "stage": "validation",
        "grid": {"C": list(C_GRID), "class_weight": [w or "none" for w in WEIGHTS]},
        "rows": rows,
        "winner": winner,
        "configured_optimized": VARIANT_PARAMETERS["optimized"],
        "matches_configured": (
            winner["C"] == VARIANT_PARAMETERS["optimized"]["C"]
            and winner["class_weight"] == str(VARIANT_PARAMETERS["optimized"]["class_weight"] or "none")
        ),
        "caveat": CAVEAT,
    }
    save_json(payload, Path(output_dir) / "selection.json")
    return payload


def family_comparison(split, *, output_dir) -> dict:
    """One-off check that logistic regression is the right pick inside the linear family.

    Optional (`--family-comparison`) because a calibrated linear SVM costs ~2 minutes for
    three internal calibration folds, ~60x a logistic fit. It answers a decision question,
    not a tuning question, so the numbers are recorded once in
    `outputs/logistic/family_comparison.json`.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    train = split.part("train")
    validation = split.part("validation")
    candidates = {
        "logistic (C=0.3)": build_model(variant="optimized"),
        "linear SVM (C=0.1, calibrated cv=3)": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", CalibratedClassifierCV(
                LinearSVC(C=0.1, max_iter=5000, random_state=42), cv=3)),
        ]),
    }

    rows = []
    for name, model in candidates.items():
        started = time.time()
        model.fit(train.frame, train.target)
        scores = predict_scores(model, validation.frame)
        at_half = classification_metrics(validation.target, scores, threshold=0.5)
        threshold, _ = best_f1_threshold(validation.target, scores)
        at_tuned = classification_metrics(validation.target, scores, threshold=threshold)
        rows.append({
            "algorithm": name,
            "roc_auc": round(at_half["roc_auc"], 4),
            "f1_at_0.5": round(at_half["f1"], 4),
            "threshold": threshold,
            "precision_at_tuned": round(at_tuned["precision"], 4),
            "recall_at_tuned": round(at_tuned["recall"], 4),
            "f1_at_tuned": round(at_tuned["f1"], 4),
            "seconds": round(time.time() - started, 1),
        })
        print(f"  {name:38s} auc={rows[-1]['roc_auc']:.4f} f1@0.5={rows[-1]['f1_at_0.5']:.4f} "
              f"f1@{threshold:.2f}={rows[-1]['f1_at_tuned']:.4f} ({rows[-1]['seconds']:.0f}s)")

    payload = {"stage": "validation", "rows": rows, "caveat": CAVEAT}
    save_json(payload, Path(output_dir) / "family_comparison.json")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="outputs/data",
                        help="directory holding processed_{train,validation,test}.csv")
    parser.add_argument("--output", default="outputs/logistic")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--family-comparison", action="store_true",
                        help="also compare logistic regression with a calibrated linear SVM (~2 min)")
    args = parser.parse_args()

    split, info = load_processed(args.data_dir)
    output = Path(args.output)

    thresholds = {"baseline": 0.5}
    if args.family_comparison:
        print("family comparison (train -> validation):")
        family_comparison(split, output_dir=output)
    if "optimized" in args.variants:
        print("selection grid (train -> validation):")
        selection = selection_grid(split, output_dir=output)
        thresholds["optimized"] = selection["winner"]["threshold"]
        if not selection["matches_configured"]:
            print("WARNING: validation picked a different (C, class_weight) than model.py "
                  "VARIANT_PARAMETERS['optimized']; update it before freezing parameters")

    results = []
    for variant in args.variants:
        metadata = {
            "route": "logistic",
            "family": "linear/probabilistic",
            "algorithm": "LogisticRegression (L2)",
            "parameters": VARIANT_PARAMETERS[variant],
            "input": info,
            "scaling": "StandardScaler fitted inside the Pipeline on the training part only",
            "threshold_rule": ("fixed 0.5 (reference)" if variant == "baseline"
                               else "max-F1 on the validation part"),
        }
        result = run_route(f"logistic-{variant}", build_model(variant=variant), split,
                           variant=variant, threshold=thresholds[variant],
                           output_dir=output / variant, metadata=metadata)
        results.append(result)
        metrics = result.metrics
        print(f"{result.name:22s} thr={result.threshold:.2f} acc={metrics['accuracy']:.4f} "
              f"prec={metrics['precision']:.4f} rec={metrics['recall']:.4f} "
              f"f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")

    if len(results) > 1:
        compare_runs(results, output, title="Logistic regression: baseline vs optimized")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
