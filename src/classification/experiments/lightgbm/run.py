"""Train and tune candidate 2 (LightGBM), without evaluating the test set."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from classification.experiment import classification_metrics
from classification.reporting import plot_confusion, plot_threshold_sweep, save_json, save_predictions
from classification.runner import RunResult, compare_runs, predict_scores, prepare_dataset
from .model import PREVIOUS_PARAMETERS, VARIANT_PARAMETERS, build_model
from .selection import choose_threshold, search_parameters, verify_frozen_split


def write_result(name, scores, evaluated, threshold, output, metadata, *, variant):
    """Keep full score precision: the selected threshold can equal an observed score."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(evaluated.target, scores, threshold=threshold)
    metrics["average_precision"] = float(average_precision_score(evaluated.target, scores))
    save_predictions(evaluated.ids, evaluated.target, scores, threshold=threshold,
                     path=directory / "predictions.csv")
    metadata = dict(metadata)
    if name.endswith("-baseline") or name.endswith("-fixed"):
        metadata["threshold_rule"] = f"fixed {threshold:g} reference control"
    save_json({"name": name, "variant": variant, "stage": "validation", "fit_parts": ["train"],
               "split_seed": 42, "threshold": threshold, "metrics": metrics, "data": metadata},
              directory / "metrics.json")
    plot_confusion(metrics, directory / "confusion.png", title=f"{name} (validation)")
    return RunResult(name=name, stage="validation", metrics=metrics, threshold=threshold,
                     output_dir=directory, y_true=evaluated.target, y_score=scores, ids=evaluated.ids)


def fit_candidate(prepared, parameters):
    train, validation = prepared.split.part("train"), prepared.split.part("validation")
    estimator = build_model(prepared.columns, variant="baseline")
    estimator.set_params(**{f"classifier__{key}": value for key, value in parameters.items()})
    started = perf_counter()
    estimator.fit(train.frame, train.target)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    scores = predict_scores(estimator, validation.frame)
    predict_seconds = perf_counter() - started
    threshold, _ = choose_threshold(validation.target, scores)
    timing = {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
              "encoded_feature_count": len(estimator.named_steps["preprocess"].get_feature_names_out())}
    return estimator, scores, threshold, timing


def plot_curves(results, output):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for result in results:
        fpr, tpr, _ = roc_curve(result.y_true, result.y_score)
        precision, recall, _ = precision_recall_curve(result.y_true, result.y_score)
        axes[0].plot(fpr, tpr, label=f"{result.name} AUC={result.metrics['roc_auc']:.3f}")
        axes[1].plot(recall, precision, label=f"{result.name} AP={result.metrics['average_precision']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=.8)
    axes[1].axhline(results[0].y_true.mean(), color="grey", linestyle=":", linewidth=.8)
    for ax, title, xlabel, ylabel in zip(axes, ("Validation ROC", "Validation precision-recall"),
                                       ("False positive rate", "Recall"), ("True positive rate", "Precision")):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "ranking_curves.png", dpi=150)
    plt.close(figure)
    optimized = results[-1]
    precision, recall, thresholds = precision_recall_curve(optimized.y_true, optimized.y_score)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros_like(thresholds), where=(precision[:-1] + recall[:-1]) > 0)
    positives = int(optimized.y_true.sum())
    true_positive = np.rint(recall[:-1] * positives)
    predicted_positive = len(optimized.y_score) - np.searchsorted(np.sort(optimized.y_score), thresholds)
    accuracy = (2 * true_positive + len(optimized.y_true) - positives - predicted_positive) / len(optimized.y_true)
    plot_threshold_sweep([{"threshold": float(t), "precision": float(p), "recall": float(r),
                           "f1": float(f), "accuracy": float(a)}
                          for t, p, r, f, a in zip(thresholds, precision, recall, f1, accuracy)],
                         output / "thresholds.png", title="LightGBM: validation threshold",
                         chosen=optimized.threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="dataset_risk")
    parser.add_argument("--split-manifest", default="outputs/data/split.csv")
    parser.add_argument("--output", default="outputs/lightgbm")
    parser.add_argument("--search", action="store_true", help="training-only 3-fold AP/AUC parameter search")
    args = parser.parse_args()
    prepared = prepare_dataset(args.data_dir)
    verify_frozen_split(prepared, args.split_manifest)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json({"route": "lightgbm", "algorithm_selected_by_user": True,
               "environment": {"python": platform.python_version(), "packages": {
                   package: version(package) for package in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")}},
               "split": prepared.split.summary(), "test_evaluated": False,
               "hyperparameters": "training-only stratified 3-fold AP/AUC shortlist; validation F1 compares shortlist with incumbent",
               "threshold": "exact validation precision-recall breakpoints, F1 then recall then lower threshold",
               "input_policy": "shared raw-frame Pipeline fitted within every training fold; strict pre-listing events",
               "limitations": "validation used for final incumbent comparison and threshold selection; logistic export has different preprocessing"},
              output / "protocol.json")
    cv_path = output / "cv_selection.json"
    selected = (search_parameters(prepared, output) if args.search else
                json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else None)
    candidate_source = "training_cv_winner" if selected else "frozen_configuration"
    validation = prepared.split.part("validation")
    metadata = {"route": "lightgbm", "family": "tree/ensemble", "events": list(prepared.events),
                "sources": prepared.sources, "design_columns": prepared.dataset.n_features,
                "observation_policy": "strictly before listing date; same day excluded",
                "threshold_rule": "exact validation max-F1, then recall, then lower threshold"}
    results, timing = [], {}
    estimator, scores, threshold, timing["baseline"] = fit_candidate(prepared, VARIANT_PARAMETERS["baseline"])
    base_meta = {**metadata, "parameters": VARIANT_PARAMETERS["baseline"]}
    results.append(write_result("lightgbm-baseline", scores, validation, .5, output / "baseline",
                                base_meta, variant="baseline"))
    results.append(write_result("lightgbm-threshold_only", scores, validation, threshold,
                                output / "threshold_only", base_meta, variant="baseline"))
    previous_model, previous_scores, previous_threshold, timing["previous"] = fit_candidate(prepared, PREVIOUS_PARAMETERS)
    previous = write_result("lightgbm-previous", previous_scores, validation, previous_threshold,
                            output / "previous", {**metadata, "parameters": PREVIOUS_PARAMETERS}, variant="optimized")
    results.append(previous)
    write_result("lightgbm-previous-fixed", previous_scores, validation, .6,
                 output / "previous_fixed", {**metadata, "parameters": PREVIOUS_PARAMETERS}, variant="optimized")
    candidate_params = selected["winner"]["parameters"] if selected else VARIANT_PARAMETERS["optimized"]
    if candidate_params == PREVIOUS_PARAMETERS:
        candidate_model, candidate_scores, candidate_threshold = previous_model, previous_scores, previous_threshold
        timing["cv_candidate"] = {**timing["previous"], "reused_previous_fit": True}
    else:
        candidate_model, candidate_scores, candidate_threshold, timing["cv_candidate"] = fit_candidate(prepared, candidate_params)
    candidate = write_result("lightgbm-cv_candidate", candidate_scores, validation, candidate_threshold,
                             output / "cv_candidate", {**metadata, "parameters": candidate_params,
                                                        "parameter_source": candidate_source}, variant="optimized")
    key = lambda result: (result.metrics["f1"], result.metrics["roc_auc"], result.metrics["recall"])
    use_candidate = key(candidate) > key(previous)
    winner_model = candidate_model if use_candidate else previous_model
    winner_scores = candidate_scores if use_candidate else previous_scores
    winner_threshold = candidate_threshold if use_candidate else previous_threshold
    winner_parameters = candidate_params if use_candidate else PREVIOUS_PARAMETERS
    optimized = write_result("lightgbm-optimized", winner_scores, validation, winner_threshold,
                             output / "optimized", {**metadata, "parameters": winner_parameters}, variant="optimized")
    results.append(optimized)
    save_json(timing, output / "timing.json")
    save_json({"route": "lightgbm", "parameters": winner_parameters, "threshold": winner_threshold,
               "selection_rule": "max validation F1, then AUC, then recall; keep incumbent on ties",
               "chosen_from": candidate_source if use_candidate else "previous_configuration",
               "parameters_match_model_module": winner_parameters == VARIANT_PARAMETERS["optimized"],
               "validation_metrics": optimized.metrics, "test_evaluated": False}, output / "selection.json")
    joblib.dump(winner_model, output / "optimized" / "model.joblib")
    compare_runs(results, output, title="LightGBM: threshold and parameter controls")
    pd.DataFrame([{"name": result.name, "threshold": result.threshold, **result.metrics}
                  for result in results]).to_csv(output / "summary.csv", index=False, lineterminator="\n")
    ranking_results = [results[0], optimized]
    if not np.array_equal(previous.y_score, optimized.y_score):
        ranking_results.insert(1, previous)
    plot_curves(ranking_results, output)
    print(f"LightGBM optimized: threshold={winner_threshold:.8g} F1={optimized.metrics['f1']:.4f} "
          f"AUC={optimized.metrics['roc_auc']:.4f} AP={optimized.metrics['average_precision']:.4f}", flush=True)
    if winner_parameters != VARIANT_PARAMETERS["optimized"]:
        print("Freeze selection.json parameters into model.py optimized before final evaluation.", flush=True)


if __name__ == "__main__":
    main()
