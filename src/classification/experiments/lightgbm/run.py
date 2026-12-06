"""Train and tune candidate 2 (LightGBM), without evaluating the test set."""
from __future__ import annotations

import argparse
import json
import os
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

from classification.data import load_processed
from classification.experiment import best_f1_threshold_exact, classification_metrics
from classification.reporting import plot_confusion, plot_threshold_sweep, save_json, save_predictions
from classification.runner import RunResult, compare_runs, predict_scores
from .model import SEARCH_PARAMETERS, VARIANT_PARAMETERS, build_model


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
    threshold, _ = best_f1_threshold_exact(validation.target, scores)
    timing = {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
              "encoded_feature_count": train.frame.shape[1]}
    return estimator, scores, threshold, timing


def search_parameters(prepared, output):
    """Fit train, compare validation; the frozen export is not used for internal CV."""
    validation = prepared.split.part("validation")
    configurations = [dict(VARIANT_PARAMETERS["baseline"])]
    for parameters in SEARCH_PARAMETERS:
        if parameters not in configurations:
            configurations.append(dict(parameters))
    trials = []
    payload = {"stage": "validation", "fit_parts": ["train"],
               "input_kind": "processed_export", "input": prepared.info,
               "selection_rule": "max validation F1, then ROC-AUC, then recall; first configuration on ties",
               "trials": trials, "cross_validation": False}
    for index, parameters in enumerate(configurations):
        _, scores, threshold, timing = fit_candidate(prepared, parameters)
        fit_seconds = timing["fit_seconds"]
        metrics = classification_metrics(validation.target, scores, threshold=threshold)
        trials.append({"index": index, "parameters": parameters, "fit_seconds": fit_seconds,
                       "selected_metrics": metrics, "metrics_at_0_5": classification_metrics(validation.target, scores),
                       "average_precision": float(average_precision_score(validation.target, scores))})
        save_json(payload, Path(output) / "selection_grid.json")
        print(f"LightGBM validation trial {index+1}/{len(configurations)} F1={metrics['f1']:.4f} "
              f"AUC={metrics['roc_auc']:.4f} fit={fit_seconds:.1f}s", flush=True)
    payload["winner"] = max(trials, key=lambda row: (
        row["selected_metrics"]["f1"], row["selected_metrics"]["roc_auc"], row["selected_metrics"]["recall"]))
    save_json(payload, Path(output) / "selection_grid.json")
    return payload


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


def write_report(source, destination):
    """Build the analysis document from saved validation results; no training."""
    source, destination = Path(source), Path(destination)
    load = lambda name: json.loads((source / name).read_text(encoding="utf-8"))
    link = lambda name: Path(os.path.relpath(source / name, destination.parent)).as_posix()
    protocol, selected, timing = load("protocol.json"), load("selection.json"), load("timing.json")
    if protocol["input_kind"] != "processed_export" or selected["input_kind"] != "processed_export":
        raise ValueError("report requires the team's processed-export experiment")
    variants = ("baseline", "threshold_only", "optimized")
    records = {name: load(f"{name}/metrics.json") for name in variants}
    if selected["parameters"] != records["optimized"]["data"]["parameters"]:
        raise ValueError("selected parameters and optimized metrics disagree")
    lines = [
        "# 候选二：LightGBM", "", "## 方法", "",
        "本组采用 LightGBM 作为第二种分类方法，与逻辑回归进行对照。逻辑回归用全局线性关系描述违约风险，",
        "LightGBM 通过逐轮叠加树学习非线性和特征之间的交互。主要调整树数、叶子数、最小叶样本、",
        "正则化和类别权重，并在验证集上确定分类阈值。实验使用 CPU 4 线程，随机种子为 42。", "",
        "两种模型均使用 1 号提供的预处理导出。LightGBM 只将矩阵转换为 CSR float32，",
        "不再填补缺失值、独热编码或标准化。", "",
        "参考：[LightGBM 调参说明](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html)。", "",
        "## 设置", "",
        "输入为 outputs/data/processed_train.csv 和 processed_validation.csv，共 978 列。",
        "训练集 21,000 条、验证集 4,500 条，沿用 seed=42 的划分；载入时核对 split.csv 的 ID、顺序和标签。",
        "数值解析方式与逻辑回归一致，读取后统一转换为 float32，并记录输入文件校验和。", "",
        "数据已经由团队预处理：删除两列高缺失字段，事件计数缺失填 0，类别缺失记为独立类别，",
        "随后完成训练集拟合的缺失处理和独热编码。上述步骤不在 LightGBM 中重新执行。", "",
        "参数只在训练集拟合，在验证集比较。基线加十组有限配置按验证 F1 选择，平分时依次比较 AUC、Recall。",
        "阈值遍历验证分数对应的 PR 节点，选择 F1 最大值；平分时优先召回率更高的阈值。",
        "冻结导出的预处理器已经拟合整份训练数据，因此本轮不使用该导出做内部交叉验证。", "",
        "baseline 使用初始参数和 0.5 阈值；threshold_only 复用基线预测，只调整阈值；",
        "optimized 使用选定参数和阈值。测试集留给最终评估，LightGBM 开发入口不读取测试或无标签导出。", "",
        "```powershell", "$env:PYTHONPATH = 'src'",
        "python -m classification.experiments.lightgbm.run --search",
        "```", "",
        "运行后自动更新本文；只更新报告可加 --report-only。", "",
        "不加 --search 可复现已保存的选择结果。完整设置和搜索记录分别在 protocol.json、selection_grid.json；",
        "运行后可生成模型文件 optimized/model.joblib，仓库保留源码与可复核的指标、预测和图表。", "",
        "## 结果", "",
        "下表读取各变体 metrics.json 和 timing.json，均为验证集指标。耗时为本轮复跑的训练拟合时间。", "",
        "| 变体 | 阈值 | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | 拟合秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in variants:
        payload = records[name]
        metrics = payload["metrics"]
        seconds = "复用基线" if name == "threshold_only" else f"{timing[name]['fit_seconds']:.1f}"
        lines.append(f"| {name} | {payload['threshold']:.8f} | " + " | ".join(
            f"{metrics[key]:.4f}" for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"))
            + f" | {seconds} |")
    lines.extend(["", "选定的主要参数：", "",
                  "| 参数 | 取值 |", "| --- | --- |"])
    for key in ("n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples",
                "reg_lambda", "class_weight", "scale_pos_weight"):
        lines.append(f"| {key} | {selected['parameters'].get(key, '默认')} |")
    lines.extend(["", "AP 为 average_precision_score；它与梯形积分得到的 PR-AUC 定义不同。", "",
                  f"图表：[指标对照]({link('comparison.png')})、[ROC/PR]({link('ranking_curves.png')})、",
                  f"[阈值曲线]({link('thresholds.png')})、[混淆矩阵]({link('optimized/confusion.png')})。", "",
                  "## 讨论", ""])
    base = records["baseline"]["metrics"]
    threshold = records["threshold_only"]["metrics"]
    optimized = records["optimized"]["metrics"]
    lines.append(f"仅调整基线阈值后，F1 从 {base['f1']:.4f} 提高到 {threshold['f1']:.4f}，"
                 f"AUC 保持 {base['roc_auc']:.4f}。这部分变化来自决策阈值。")
    lines.append(f"选定参数后，验证 F1 为 {optimized['f1']:.4f}，AUC 为 {optimized['roc_auc']:.4f}，"
                 f"Recall 为 {optimized['recall']:.4f}。参数与阈值都参与了选择，不能把全部提升归因于参数调整。")
    lines.extend(["本轮 LightGBM 沿用团队冻结的特征与划分。跨模型比较时需同时说明各自的阈值选择策略。",
                  "验证集同时用于选参数、选阈值和报告结果，数值可能偏乐观。独立测试集尚未评估，",
                  "目前还不能据此判断最终泛化性能。冻结方案后，由最终评估流程统一报告测试集结果。", ""])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="outputs/data", help="team preprocessing export directory")
    parser.add_argument("--output", default="outputs/lightgbm")
    parser.add_argument("--search", action="store_true", help="select parameters and thresholds on validation")
    parser.add_argument("--report", default="docs/analysis/lightgbm.md", help="analysis document path")
    parser.add_argument("--report-only", action="store_true", help="refresh the report from saved outputs without training")
    args = parser.parse_args()
    if args.report_only:
        write_report(args.output, args.report)
        return
    prepared = load_processed(args.data_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    grid = output / "selection_grid.json"
    selected = (search_parameters(prepared, output) if args.search else
                json.loads(grid.read_text(encoding="utf-8")) if grid.exists() else None)
    if selected and {key: value for key, value in selected.get("input", {}).items() if key != "source"} != {key: value for key, value in prepared.info.items() if key != "source"}:
        raise ValueError("saved search input differs from current team export; rerun with --search")
    save_json({"route": "lightgbm", "input_kind": "processed_export", "input": prepared.info,
               "environment": {"python": platform.python_version(), "packages": {
                   package: version(package) for package in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")}},
               "split": prepared.split.summary(), "test_evaluated": False,
               "hyperparameters": "validation maximum F1, then ROC-AUC, then recall",
               "threshold": "exact validation precision-recall breakpoints",
               "preprocessing": "team frozen export; no second imputation, encoding or scaling",
               "cross_validation": False,
               "limitations": "validation used for parameter and threshold selection; frozen export not suitable for strictly isolated preprocessing CV"},
              output / "protocol.json")
    validation = prepared.split.part("validation")
    metadata = {"route": "lightgbm", "family": "tree/ensemble", "input_kind": "processed_export",
                "input": prepared.info, "design_columns": validation.frame.shape[1],
                "threshold_rule": "exact validation maximum F1, then recall, then lower threshold"}
    results, timing = [], {}
    baseline, scores, threshold, timing["baseline"] = fit_candidate(prepared, VARIANT_PARAMETERS["baseline"])
    base_meta = {**metadata, "parameters": VARIANT_PARAMETERS["baseline"]}
    results.append(write_result("lightgbm-baseline", scores, validation, .5, output / "baseline", base_meta, variant="baseline"))
    results.append(write_result("lightgbm-threshold_only", scores, validation, threshold,
                                output / "threshold_only", base_meta, variant="baseline"))
    parameters = selected["winner"]["parameters"] if selected else VARIANT_PARAMETERS["optimized"]
    estimator, scores, threshold, timing["optimized"] = fit_candidate(prepared, parameters)
    timing["optimized"]["metrics_at_0_5"] = classification_metrics(validation.target, scores, threshold=.5)
    optimized = write_result("lightgbm-optimized", scores, validation, threshold, output / "optimized",
                             {**metadata, "parameters": parameters}, variant="optimized")
    results.append(optimized)
    save_json(timing, output / "timing.json")
    save_json({"route": "lightgbm", "input_kind": "processed_export", "parameters": parameters,
               "threshold": threshold, "selection_rule": "max validation F1, then AUC, then recall; first configuration on ties",
               "parameters_match_model_module": parameters == VARIANT_PARAMETERS["optimized"],
               "validation_metrics": optimized.metrics, "test_evaluated": False}, output / "selection.json")
    joblib.dump(estimator, output / "optimized" / "model.joblib")
    compare_runs(results, output, title="LightGBM: team preprocessing export")
    pd.DataFrame([{"name": result.name, "threshold": result.threshold, **result.metrics}
                  for result in results]).to_csv(output / "summary.csv", index=False, lineterminator="\n")
    plot_curves([results[0], optimized], output)
    write_report(output, args.report)
    print(f"LightGBM (team export): threshold={threshold:.8g} F1={optimized.metrics['f1']:.4f} "
          f"AUC={optimized.metrics['roc_auc']:.4f} AP={optimized.metrics['average_precision']:.4f}", flush=True)
    if parameters != VARIANT_PARAMETERS["optimized"]:
        print("Freeze selection.json parameters into model.py before final evaluation.", flush=True)


if __name__ == "__main__":
    main()
