"""Final entry point: the one evaluation that is allowed to look at the test part.

Flow:
1. fit on the training part, score the validation part;
2. pick the decision threshold on those validation scores only;
3. refit on training + validation, score the test part once, report at the frozen threshold.

`--route` is a directory name under `src/classification/experiments/`, so the direction owner
can drop in a new algorithm without editing this file. `--holdout` additionally scores the
unlabelled `Master_Test_Set.csv`; that output is a submission-style demo and is never used for
any reported metric, because those rows carry no target.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from classification.experiment import best_f1_threshold
from classification.reporting import save_json
from classification.runner import (add_data_arguments, prepare_dataset, prepare_holdout,
                                   predict_scores, run_route)


def _build(route: str, variant: str, columns):
    """Load `classification.experiments.<route>.model:build_model` by directory name.

    There is no registry to keep in sync: adding or dropping a candidate directory is enough
    (see `src/classification/experiments/README.md`).
    """
    module_name = f"classification.experiments.{route}.model"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"cannot import {module_name}: no such candidate, or a dependency is missing "
            f"({error}). See docs/model-selection.md and src/classification/experiments/README.md"
        ) from error
    builder = getattr(module, "build_model", None)
    if builder is None:
        raise SystemExit(f"{module_name} must expose build_model(columns, *, variant)")
    return builder(columns, variant=variant)


def _threshold_selector(route: str):
    """Use a candidate's declared threshold policy, preserving the default for others."""
    module = importlib.import_module(f"classification.experiments.{route}.model")
    selector = getattr(module, "THRESHOLD_SELECTOR", None)
    if selector is None:
        return best_f1_threshold
    module_name, function_name = selector.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--route", default="logistic",
                        help="candidate directory name under src/classification/experiments/ "
                             "(candidates: logistic, lightgbm; reference: boosting)")
    parser.add_argument("--variant", default="optimized", help="baseline / optimized / reuse")
    parser.add_argument("--output", default="outputs/final")
    parser.add_argument("--holdout", action="store_true",
                        help="also score the unlabelled Master_Test_Set.csv (no metrics)")
    args = parser.parse_args()

    prepared = prepare_dataset(args.data_dir, seed=args.seed, val_fraction=args.val_fraction,
                               test_fraction=args.test_fraction, events=tuple(args.events))
    output = Path(args.output)
    name = f"{args.route}-{args.variant}"
    metadata = {
        "route": args.route,
        "variant": args.variant,
        "events": list(prepared.events),
        "design_columns": int(prepared.dataset.frame.shape[1]),
        "sources": prepared.sources,
    }

    model = _build(args.route, args.variant, prepared.columns)
    validation_run = run_route(name, model, prepared.split, variant=args.variant,
                               fit_parts=("train",), eval_part="validation",
                               threshold=0.5, output_dir=output / "validation",
                               metadata=metadata)
    threshold, validation_f1 = _threshold_selector(args.route)(validation_run.y_true, validation_run.y_score)
    print(f"validation: best F1 {validation_f1:.4f} at threshold {threshold:.8g}")

    test_run = run_route(name, model, prepared.split, variant=args.variant,
                         fit_parts=("train", "validation"), eval_part="test",
                         threshold=threshold, output_dir=output / "test", metadata=metadata)
    metrics = test_run.metrics
    print(f"test:       acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
          f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")

    summary = {
        "run": name,
        "threshold_from_validation": threshold,
        "validation_f1_at_threshold": validation_f1,
        "validation": validation_run.metrics,
        "test": test_run.metrics,
        "split": prepared.split.summary(),
        "events": list(prepared.events),
        "note": "test part used exactly once, at a threshold frozen on validation",
    }

    if args.holdout:
        holdout = prepare_holdout(args.data_dir, events=tuple(prepared.events))
        scores = predict_scores(model, holdout.frame)
        frames = pd.DataFrame({"id": holdout.ids, "score": np.round(scores, 6)})
        frames.to_csv(output / "holdout_scores.csv", index=False, encoding="utf-8")
        summary["holdout"] = {"rows": int(len(frames)), "file": "holdout_scores.csv",
                              "note": "unlabelled; no metric is computed from it"}
        print(f"holdout:    scored {len(frames)} unlabelled rows")

    save_json(summary, output / "summary.json")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
