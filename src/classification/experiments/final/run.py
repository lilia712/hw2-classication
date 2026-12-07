"""Final entry point: evaluate frozen logistic or LightGBM configurations on the test split.

Both candidates consume the team's frozen preprocessing export (`outputs/data/processed_*.csv`,
978 float32 columns, verified against `split.csv` with SHA-256 hashes):
1. Check that target output does not already exist (no accidental repeat test evaluation).
2. Read the frozen threshold (`0.5` for `baseline`; saved validation `metrics.json` for `optimized`,
   verifying parameters match `model.py`).
3. Fit a fresh validation model on `train` and score `validation` at that threshold.
4. Fit a fresh final model on `train + validation` and score `test` once at the same threshold.
5. With `--holdout`, also score `processed_unlabelled.csv` (no metrics computed).
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from classification.data import UnlabelledDataset
from classification.experiment import best_f1_threshold
from classification.reporting import save_json
from classification.runner import add_data_arguments, predict_scores, run_route


def _build(route: str, variant: str, columns):
    """Load `classification.experiments.<route>.model:build_model` by directory name."""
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
    """Resolve the route's development threshold policy."""
    module = importlib.import_module(f"classification.experiments.{route}.model")
    selector = getattr(module, "THRESHOLD_SELECTOR", None)
    if selector is None:
        return best_f1_threshold
    module_name, function_name = selector.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def _prepare(route: str, args):
    """Load the team's shared frozen preprocessing export, including the test part."""
    module = importlib.import_module(f"classification.experiments.{route}.model")
    loader = getattr(module, "DATA_LOADER", "classification.data:load_processed")
    module_name, function_name = loader.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)(
        args.processed_dir, include_test=True,
    )


def _output_directory(output_root, route: str, variant: str = "optimized") -> Path:
    """Isolate final outputs by candidate route and variant."""
    return Path(output_root) / route / variant


def _ensure_output_available(output: Path) -> None:
    """Refuse repeat test evaluation after a completed or already written test run."""
    if (output / "summary.json").exists() or (output / "test" / "metrics.json").exists():
        raise FileExistsError(
            f"final results already exist in {output}; refusing to repeat or overwrite test evaluation"
        )


def _frozen_settings(route: str, variant: str, *, metrics_root: Path | None = None):
    """Return `(threshold, parameters, threshold_source)` checked against `model.py`."""
    module = importlib.import_module(f"classification.experiments.{route}.model")
    parameters = dict(module.VARIANT_PARAMETERS[variant])
    if variant == "baseline":
        return 0.5, parameters, "baseline: fixed 0.5"

    base = Path(metrics_root) if metrics_root is not None else Path("outputs")
    path = base / route / variant / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; run candidate validation first before final evaluation"
        )
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if (payload.get("stage") != "validation"
            or payload.get("variant") != variant
            or payload.get("fit_parts") != ["train"]
            or payload.get("split_seed") != 42
            or payload.get("data", {}).get("route") != route):
        raise ValueError(f"{path}: expected this model's frozen validation result")
    if payload["data"].get("parameters") != parameters:
        raise ValueError(f"{path}: saved parameters differ from the current model")
    threshold = float(payload["threshold"])
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{path}: threshold must be finite and inside [0, 1]")
    if payload.get("metrics", {}).get("threshold") != threshold:
        raise ValueError(f"{path}: threshold disagrees with the saved metrics")
    return threshold, parameters, str(path.resolve())


def _load_holdout(processed_dir, feature_columns) -> UnlabelledDataset:
    """Read `processed_unlabelled.csv` and verify column alignment with the training export."""
    path = Path(processed_dir) / "processed_unlabelled.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; cannot score unlabelled holdout")
    table = pd.read_csv(path)
    if "Idx" not in table or "target" in table:
        raise ValueError(f"{path}: expected Idx and encoded features without target")
    ids = table.pop("Idx").to_numpy()
    if list(table.columns) != list(feature_columns):
        raise ValueError(f"{path}: feature columns/order differ from the training export")
    frame = table.astype(np.float32)
    if pd.isna(ids).any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path}: missing IDs or non-finite encoded features")
    return UnlabelledDataset(frame, ids, str(path))


def _preprocessing_metadata(route: str) -> dict:
    if route == "logistic":
        return {
            "imputation_encoding_fit_parts": ["train"],
            "validation_scaler_fit_parts": ["train"],
            "final_scaler_fit_parts": ["train", "validation"],
        }
    return {
        "imputation_encoding_fit_parts": ["train"],
        "scaling": "none (CSR float32 adapter only)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--route", choices=("logistic", "lightgbm"), default="logistic")
    parser.add_argument("--variant", choices=("baseline", "optimized"), default="optimized")
    parser.add_argument("--processed-dir", default="outputs/data",
                        help="team frozen preprocessing export directory")
    parser.add_argument("--output", default="outputs/final",
                        help="output root; <route>/<variant> subdirectories are added")
    parser.add_argument("--holdout", action="store_true",
                        help="also score processed_unlabelled.csv (no metrics)")
    args = parser.parse_args()
    if (args.seed != 42 or args.val_fraction != 0.15 or args.test_fraction != 0.15
            or sorted(args.events) != ["log", "update"]):
        parser.error("final evaluation requires seed=42, validation/test=0.15, events=log update")

    output = _output_directory(args.output, args.route, args.variant)
    try:
        _ensure_output_available(output)
        threshold, parameters, threshold_source = _frozen_settings(args.route, args.variant)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    prepared = _prepare(args.route, args)
    train_columns = list(prepared.split.part("train").frame.columns)
    holdout = _load_holdout(args.processed_dir, train_columns) if args.holdout else None

    name = f"{args.route}-{args.variant}"
    metadata = {
        "route": args.route,
        "variant": args.variant,
        "input_kind": "processed_export",
        "input": prepared.info,
        "design_columns": len(train_columns),
        "events": ["log", "update"],
        "parameters": parameters,
        "threshold_source": threshold_source,
        "preprocessing": _preprocessing_metadata(args.route),
    }

    print(f"{name}: fixed threshold={threshold:.17g}")
    print("Fitting the validation model on the training partition...", flush=True)
    validation_model = _build(args.route, args.variant, prepared.columns)
    validation_run = run_route(
        name, validation_model, prepared.split, variant=args.variant,
        fit_parts=("train",), eval_part="validation",
        threshold=threshold, output_dir=output / "validation", metadata=metadata,
    )
    print(f"validation: F1={validation_run.metrics['f1']:.4f} "
          f"AUC={validation_run.metrics['roc_auc']:.4f}")

    print("Refitting a fresh final model on training + validation...", flush=True)
    final_model = _build(args.route, args.variant, prepared.columns)
    test_run = run_route(
        name, final_model, prepared.split, variant=args.variant,
        fit_parts=("train", "validation"), eval_part="test",
        threshold=threshold, output_dir=output / "test", metadata=metadata,
    )
    metrics = test_run.metrics
    print(f"test: acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
          f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")

    summary = {
        "run": name,
        "threshold": threshold,
        "threshold_from_validation": threshold,
        "threshold_source": threshold_source,
        "parameters": parameters,
        "validation_f1_at_threshold": validation_run.metrics["f1"],
        "validation": validation_run.metrics,
        "test": test_run.metrics,
        "split": prepared.split.summary(),
        "input_kind": "processed_export",
        "input": prepared.info,
        "data": metadata,
        "final_fit_parts": ["train", "validation"],
        "note": "test evaluated once at the frozen validation threshold after refitting a fresh model on train plus validation; team export preprocessing remains frozen",
    }

    if holdout is not None:
        scores = predict_scores(final_model, holdout.frame)
        if (not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)
                or len(scores) != len(holdout.ids)):
            raise ValueError("holdout predictions must be aligned probabilities in [0, 1]")
        pd.DataFrame({"id": holdout.ids, "score": scores}).to_csv(
            output / "holdout_scores.csv", index=False, encoding="utf-8", float_format="%.17g",
        )
        summary["holdout"] = {
            "rows": int(len(scores)),
            "file": "holdout_scores.csv",
            "source": holdout.source,
            "note": "unlabelled; no metrics",
        }
        print(f"holdout: scored {len(scores)} unlabelled rows")

    save_json(summary, output / "summary.json")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
