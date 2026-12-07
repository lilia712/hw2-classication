"""Training-size and input-noise analysis for logistic and LightGBM.

The default entry point runs paired, nested stratified subsets against a fixed
validation set and saves one comparison figure with Agg. The test part is not
used for fitting or scoring. Parameters and thresholds remain fixed.

Both models use the same owner-1 preprocessing rules (drop ListingInfo,
WeblogInfo_1 and WeblogInfo_3; zero-fill 14 event count columns; mark missing
categories as ``__MISSING__``; median impute + indicator and one-hot encode
fitted on each training subset only). Logistic additionally standardises inside
its model Pipeline; LightGBM converts the encoded matrix to CSR float32.

Use --experiment noise for input noise, or --experiment both for both analyses.
Use --route lightgbm for the frozen LightGBM validation threshold sensitivity
diagnostic retained from candidate 2.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from classification.data import load_processed, resolve_columns
from classification.experiment import (
    best_f1_threshold_exact,
    classification_metrics,
    threshold_table,
)
from classification.experiments.lightgbm import model as lightgbm_module
from classification.experiments.lightgbm.model import build_model as build_lightgbm
from classification.experiments.logistic import model as logistic_module
from classification.experiments.logistic.model import build_model as build_logistic
from classification.features import build_preprocessor
from classification.reporting import (
    plot_threshold_sweep,
    save_json,
    save_predictions,
)
from classification.runner import add_data_arguments, prepare_dataset, predict_scores


C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
WEIGHTS = (None, "balanced")
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)

_DROP_COLUMNS = ("ListingInfo", "WeblogInfo_1", "WeblogInfo_3")
_EVENT_COUNT_COLUMNS = (
    "log_events", "log_codes", "log_categories", "log_days",
    "log_n_7d", "log_n_30d", "log_n_90d", "log_n_180d", "log_n_365d",
    "uu_events", "uu_fields", "uu_days", "uu_n_7d", "uu_n_30d",
)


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


def _prepare_unified_frames(train_frame, validation_frame, types):
    """按 1 号导出规则完成行内清洗；此处不拟合填补、编码或标准化。"""
    drop_columns = list(_DROP_COLUMNS)
    count_columns = list(_EVENT_COUNT_COLUMNS)
    train_frame = train_frame.drop(columns=drop_columns).copy()
    validation_frame = validation_frame.drop(columns=drop_columns).copy()
    for frame in (train_frame, validation_frame):
        frame[count_columns] = frame[count_columns].fillna(0)

    columns = resolve_columns(train_frame, types)
    for column in columns.categorical:
        for frame in (train_frame, validation_frame):
            frame[column] = (
                frame[column].astype("string").fillna("__MISSING__").astype(str)
            )
    return train_frame, validation_frame, columns


def _load_frozen_threshold(project_root: Path, route: str, module) -> float:
    """从各模型已冻结的验证结果中读取阈值，并校验参数与当前代码一致。"""
    path = project_root / "outputs" / route / "optimized" / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    expected_params = dict(module.VARIANT_PARAMETERS["optimized"])
    if (payload.get("stage") != "validation"
            or payload.get("variant") != "optimized"
            or payload.get("fit_parts") != ["train"]
            or payload.get("split_seed") != 42
            or payload.get("data", {}).get("route") != route):
        raise ValueError(f"{path}: expected frozen validation result for {route}")
    if payload["data"].get("parameters") != expected_params:
        raise ValueError(f"{path}: saved parameters differ from {route}.model VARIANT_PARAMETERS")
    threshold = float(payload["threshold"])
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{path}: threshold must be finite and inside [0, 1]")
    if payload.get("metrics", {}).get("threshold") != threshold:
        raise ValueError(f"{path}: threshold disagrees with saved metrics")
    return threshold


def _to_dense_float32(matrix) -> np.ndarray:
    """对齐冻结导出的 float32 数值精度，供逻辑回归 StandardScaler 使用。"""
    array = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    return np.asarray(array, dtype=np.float32)


def _select_noise_scales(train_frame, numerical_columns):
    """仅根据训练输入筛选连续值候选；返回各列的训练标准差。"""
    scales = {}
    for column in numerical_columns:
        values = train_frame[column].to_numpy(dtype=float)
        observed = values[np.isfinite(values)]
        if np.unique(observed).size < 20:
            continue
        # 排除只含整数的列，避免直接对计数和离散编码加小数噪声。
        has_fraction = np.any(
            ~np.isclose(observed, np.round(observed), rtol=0, atol=1e-8)
        )
        std = float(np.std(observed, ddof=0))
        if has_fraction and np.isfinite(std) and std > 0:
            scales[column] = std
    if not scales:
        raise ValueError("没有符合筛选规则的数值列，请核对字段类型与训练数据")
    return pd.Series(scales, dtype=float)


def _add_validation_noise(frame, scales, standard_noise, strength):
    """只扰动副本中的已观测数值，保留缺失位置和所有未选中的列。"""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("noise strength must be finite and non-negative")
    noisy = frame.copy(deep=True)
    columns = list(scales.index)
    original = frame[columns].to_numpy(dtype=float)
    if standard_noise.shape != original.shape:
        raise ValueError("noise and selected validation inputs must have the same shape")
    if strength == 0:
        return noisy
    perturbation = strength * scales.to_numpy()[None, :] * standard_noise
    noisy[columns] = np.where(np.isfinite(original), original + perturbation, original)
    return noisy


def run_size_experiment(output_root: Path | None = None):
    """改变训练样本量；保存明细、汇总和图片，返回两张结果表。"""
    # 1. 固定实验设置，沿用两条路线已冻结的优化参数与阈值，不重新选参或选阈值。
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    seeds = [42, 43, 44]
    project_root = Path(__file__).resolve().parents[4]
    thresholds = {
        "Logistic": _load_frozen_threshold(project_root, "logistic", logistic_module),
        "LightGBM": _load_frozen_threshold(project_root, "lightgbm", lightgbm_module),
    }

    # 2. 读取固定划分。使用绝对路径，不依赖终端的工作目录。
    prepared = prepare_dataset(project_root / "dataset_risk", seed=42)
    train = prepared.split.part("train")
    valid = prepared.split.part("validation")
    X_train, y_train = train.frame, train.target
    X_val, y_val = valid.frame, valid.target

    print("训练输入：", X_train.shape)
    print("训练目标：", y_train.shape)
    print("验证输入：", X_val.shape)
    print("验证目标：", y_val.shape)
    print(f"训练集正类比例：{y_train.mean():.4%}")
    print(f"冻结阈值：Logistic={thresholds['Logistic']:.17g} | LightGBM={thresholds['LightGBM']:.17g}")

    # 3. 两模型统一按 1 号规则做行内清洗；不使用完整训练集的冻结 CSV，
    # 填补、编码和标准化统计参数将在每个训练子集上重新拟合。
    X_train_unified, X_val_unified, unified_columns = _prepare_unified_frames(
        X_train, X_val, prepared.types,
    )

    # 4. 分层抽样。每个种子内子集嵌套，两种模型使用相同的行与同一套预处理规则。
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        negative_indices = rng.permutation(np.flatnonzero(y_train == 0))
        positive_indices = rng.permutation(np.flatnonzero(y_train == 1))

        for fraction in fractions:
            # 100% 的训练数据和模型随机种子不变，只训练一次。
            if fraction == 1.0 and seed != seeds[0]:
                continue

            n_subset = round(len(y_train) * fraction)
            n_positive = round(n_subset * y_train.mean())
            n_negative = n_subset - n_positive
            subset_indices = np.sort(np.concatenate([
                negative_indices[:n_negative],
                positive_indices[:n_positive],
            ]))
            y_subset = y_train[subset_indices]
            X_subset = X_train_unified.iloc[subset_indices]

            print("\n" + "=" * 60)
            print(
                f"比例：{fraction:.0%} | 样本量：{n_subset} | "
                f"抽样种子：{seed} | 正类比例：{y_subset.mean():.4%}",
                flush=True,
            )

            for model_name in ("Logistic", "LightGBM"):
                print(f"开始训练：{model_name}", flush=True)
                with threadpool_limits(limits=4):
                    start_time = time.perf_counter()

                    preprocessor = build_preprocessor(
                        unified_columns, scale=False, min_frequency=50,
                    )
                    X_fit_encoded = preprocessor.fit_transform(X_subset)

                    if model_name == "Logistic":
                        # 逻辑回归在自身 Pipeline 内做标准化；每轮都是全新未训练实例。
                        X_fit_input = _to_dense_float32(X_fit_encoded)
                        model = build_logistic(variant="optimized")
                        model.fit(X_fit_input, y_subset)
                        fit_seconds = time.perf_counter() - start_time

                        # 验证集只转换，禁止重新拟合。
                        X_eval = _to_dense_float32(preprocessor.transform(X_val_unified))
                    else:
                        # LightGBM 只转 CSR float32，不做标准化；每轮都是全新未训练实例。
                        X_fit_input = X_fit_encoded
                        model = build_lightgbm(None, variant="optimized")
                        model.fit(X_fit_input, y_subset)
                        fit_seconds = time.perf_counter() - start_time

                        X_eval = preprocessor.transform(X_val_unified)

                    train_scores = predict_scores(model, X_fit_input)
                    scores = predict_scores(model, X_eval)

                train_metrics = classification_metrics(
                    y_subset, train_scores, threshold=thresholds[model_name],
                )
                metrics = classification_metrics(
                    y_val, scores, threshold=thresholds[model_name],
                )
                results.append({
                    "model": model_name,
                    "fraction": fraction,
                    "n_train": n_subset,
                    "seed": seed,
                    "n_positive": int(y_subset.sum()),
                    "threshold": thresholds[model_name],
                    "train_f1": train_metrics["f1"],
                    "train_roc_auc": train_metrics["roc_auc"],
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                    "f1_gap": train_metrics["f1"] - metrics["f1"],
                    "auc_gap": train_metrics["roc_auc"] - metrics["roc_auc"],
                    "fit_seconds": fit_seconds,
                })
                print(
                    f"完成：Train F1={train_metrics['f1']:.4f} / Val F1={metrics['f1']:.4f} | "
                    f"Train AUC={train_metrics['roc_auc']:.4f} / Val AUC={metrics['roc_auc']:.4f} | "
                    f"训练耗时={fit_seconds:.2f}秒",
                    flush=True,
                )

    # 5. 汇总；100% 只有一次运行，其标准差保留为 NaN。
    results_df = pd.DataFrame(results)
    summary_df = results_df.groupby(
        ["model", "fraction", "n_train"], as_index=False,
    ).agg(
        repeats=("seed", "count"),
        train_f1_mean=("train_f1", "mean"), train_f1_std=("train_f1", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        f1_gap_mean=("f1_gap", "mean"),
        train_auc_mean=("train_roc_auc", "mean"), train_auc_std=("train_roc_auc", "std"),
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
        auc_gap_mean=("auc_gap", "mean"),
        time_mean=("fit_seconds", "mean"), time_std=("fit_seconds", "std"),
    )
    print("\n" + "=" * 60 + "\n实验汇总：")
    print(summary_df.to_string(
        index=False, float_format=lambda value: f"{value:.4f}",
    ))
    print("\n20%～80%：三个抽样种子的均值和标准差。")
    print("100%：只训练一次，标准差为 NaN，不画误差棒。")
    print("标准差表示抽样波动，不是置信区间；gap = 训练集指标 - 验证集指标。")
    print("训练耗时包含统一 1 号预处理和模型拟合，不包含训练/验证预测。")
    print("两模型共享统一 1 号预处理规则（逐子集重拟合）；逻辑回归额外做标准化，LightGBM 不标准化。")
    print("参数和阈值沿用各自已冻结验证结果；这是开发集学习曲线与过拟合分析，不是最终测试。")

    # 6. 使用 Agg 保存组合图（含训练虚线 vs 验证实线），不弹出窗口。
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    colors = {"Logistic": "#2878B5", "LightGBM": "#D95319"}
    sample_counts = [round(len(y_train) * f) for f in fractions]

    learning_panels = [
        (axes[0], "train_f1_mean", "train_f1_std", "f1_mean", "f1_std", "F1 (Train vs Validation)"),
        (axes[1], "train_auc_mean", "train_auc_std", "auc_mean", "auc_std", "ROC-AUC (Train vs Validation)"),
    ]
    for ax, tr_mean, tr_std, val_mean, val_std, title in learning_panels:
        for model_name in ("Logistic", "LightGBM"):
            rows = summary_df[
                summary_df["model"] == model_name
            ].sort_values("n_train")
            repeated = rows[rows["repeats"] > 1]
            ax.plot(
                rows["n_train"], rows[tr_mean], marker="^", linestyle="--",
                alpha=0.75, color=colors[model_name], label=f"{model_name} (train)",
            )
            ax.errorbar(
                repeated["n_train"], repeated[tr_mean],
                yerr=repeated[tr_std], fmt="none", capsize=3, alpha=0.6,
                color=colors[model_name],
            )
            ax.plot(
                rows["n_train"], rows[val_mean], marker="o", linestyle="-",
                color=colors[model_name], label=f"{model_name} (val)",
            )
            ax.errorbar(
                repeated["n_train"], repeated[val_mean],
                yerr=repeated[val_std], fmt="none", capsize=4,
                color=colors[model_name],
            )
        ax.set_title(title)
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Score")
        ax.set_xticks(sample_counts)
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    time_ax = axes[2]
    for model_name in ("Logistic", "LightGBM"):
        rows = summary_df[
            summary_df["model"] == model_name
        ].sort_values("n_train")
        repeated = rows[rows["repeats"] > 1]
        time_ax.plot(
            rows["n_train"], rows["time_mean"], marker="o",
            color=colors[model_name], label=model_name,
        )
        time_ax.errorbar(
            repeated["n_train"], repeated["time_mean"],
            yerr=repeated["time_std"], fmt="none", capsize=4,
            color=colors[model_name],
        )
    time_ax.set_title("Training time (seconds)")
    time_ax.set_xlabel("Training samples")
    time_ax.set_ylabel("Seconds")
    time_ax.set_xticks(sample_counts)
    time_ax.tick_params(axis="x", rotation=30)
    time_ax.set_ylim(bottom=0)
    time_ax.grid(alpha=0.25)
    time_ax.legend(fontsize=8)

    fig.suptitle(
        "Learning curves (unified preprocessing): train (dashed) vs validation (solid)\n"
        "Mean and sample SD; full training set fitted once (no error bar)",
        fontsize=12,
    )
    fig.tight_layout()

    output_dir = Path(output_root) if output_root is not None else project_root / "outputs" / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(
        output_dir / "sample_size_runs.csv",
        index=False, encoding="utf-8-sig", float_format="%.17g",
    )
    summary_df.to_csv(
        output_dir / "sample_size_summary.csv",
        index=False, encoding="utf-8-sig", float_format="%.17g",
    )
    print(f"\n结果表已保存：{output_dir / 'sample_size_runs.csv'}")
    print(f"汇总表已保存：{output_dir / 'sample_size_summary.csv'}")
    image_path = output_dir / "sample_size_comparison.png"
    fig.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图片已保存：{image_path}")

    return results_df, summary_df


def run_noise_experiment(output_root: Path | None = None):
    """训练一次，扰动验证输入，保存明细、汇总和 Agg 噪声趋势图。"""
    strengths = [0.0, 0.05, 0.10, 0.20]
    seeds = [42, 43, 44]
    project_root = Path(__file__).resolve().parents[4]
    thresholds = {
        "Logistic": _load_frozen_threshold(project_root, "logistic", logistic_module),
        "LightGBM": _load_frozen_threshold(project_root, "lightgbm", lightgbm_module),
    }

    prepared = prepare_dataset(project_root / "dataset_risk", seed=42)
    train = prepared.split.part("train")
    valid = prepared.split.part("validation")
    X_train, y_train = train.frame, train.target
    X_val, y_val = valid.frame, valid.target
    X_train_unified, X_val_unified, unified_columns = _prepare_unified_frames(
        X_train, X_val, prepared.types,
    )

    # 仅根据干净训练集筛选连续数值列并计算标准差。
    scales = _select_noise_scales(X_train_unified, unified_columns.numerical)
    print("\n" + "=" * 60 + "\n输入噪声实验")
    print("训练输入：", X_train_unified.shape, "验证输入：", X_val_unified.shape)
    print(f"扰动列数：{len(scales)}")
    print("扰动列：", ", ".join(scales.index))
    print(f"冻结阈值：Logistic={thresholds['Logistic']:.17g} | LightGBM={thresholds['LightGBM']:.17g}")
    print("筛选规则：统一 1 号预处理保留的数值型列、训练集至少 20 个不同观测值、包含非整数值。")
    print("噪声标准差 = 强度 × 该特征的训练集标准差。")
    print("不裁剪越界值、不重算派生关系；这是合成压力测试，不保证业务可行性。")

    # 统一 1 号预处理器与两个模型均只在干净的完整训练集上拟合一次。
    models = {}
    fit_times = {}
    with threadpool_limits(limits=4):
        prep_started = time.perf_counter()
        preprocessor = build_preprocessor(
            unified_columns, scale=False, min_frequency=50,
        )
        X_fit_encoded = preprocessor.fit_transform(X_train_unified)
        prep_seconds = time.perf_counter() - prep_started

        print("开始训练干净数据上的 Logistic", flush=True)
        started = time.perf_counter()
        models["Logistic"] = build_logistic(variant="optimized")
        models["Logistic"].fit(_to_dense_float32(X_fit_encoded), y_train)
        fit_times["Logistic"] = prep_seconds + (time.perf_counter() - started)

        print("开始训练干净数据上的 LightGBM", flush=True)
        started = time.perf_counter()
        models["LightGBM"] = build_lightgbm(None, variant="optimized")
        models["LightGBM"].fit(X_fit_encoded, y_train)
        fit_times["LightGBM"] = prep_seconds + (time.perf_counter() - started)
        del X_fit_encoded

    results = []
    clean_metrics = {}
    for seed in seeds:
        # 同一个种子、不同强度使用同一份标准噪声，只改变幅度；
        # 两种模型也共享同一份扰动后的验证特征，避免比较被不同扰动影响。
        standard_noise = np.random.default_rng(seed).standard_normal(
            (len(X_val_unified), len(scales))
        )
        for strength in strengths:
            # 无噪声基准与种子无关，只评价一次。
            if strength == 0 and seed != seeds[0]:
                continue

            noisy_frame = _add_validation_noise(
                X_val_unified, scales, standard_noise, strength,
            )
            with threadpool_limits(limits=4):
                # 仅转换；禁止在有噪声的验证输入上重新 fit。
                X_eval_encoded = preprocessor.transform(noisy_frame)
                X_eval_dense = _to_dense_float32(X_eval_encoded)

                for model_name in ("Logistic", "LightGBM"):
                    X_eval = X_eval_dense if model_name == "Logistic" else X_eval_encoded
                    scores = predict_scores(models[model_name], X_eval)

                    metrics = classification_metrics(
                        y_val, scores, threshold=thresholds[model_name],
                    )
                    if strength == 0:
                        clean_metrics[model_name] = metrics
                    baseline = clean_metrics[model_name]
                    results.append({
                        "model": model_name,
                        "noise_strength": strength,
                        "seed": seed,
                        "n_features_noised": len(scales),
                        "threshold": thresholds[model_name],
                        "accuracy": metrics["accuracy"],
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1": metrics["f1"],
                        "roc_auc": metrics["roc_auc"],
                        "f1_drop": baseline["f1"] - metrics["f1"],
                        "auc_drop": baseline["roc_auc"] - metrics["roc_auc"],
                    })
                    print(
                        f"{model_name} | 噪声强度={strength:.0%} | 种子={seed} | "
                        f"F1={metrics['f1']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}",
                        flush=True,
                    )

    results_df = pd.DataFrame(results)
    summary_df = results_df.groupby(
        ["model", "noise_strength"], as_index=False,
    ).agg(
        repeats=("seed", "count"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
        f1_drop_mean=("f1_drop", "mean"),
        auc_drop_mean=("auc_drop", "mean"),
    )
    print("\n噪声实验汇总：")
    print(summary_df.to_string(
        index=False, float_format=lambda value: f"{value:.4f}",
    ))
    for model_name, seconds in fit_times.items():
        print(f"{model_name} 只训练一次（含统一预处理），耗时 {seconds:.2f} 秒。")
    print("drop 是相对无噪声结果的绝对降低量，正数表示下降，负数表示提高。")
    print("0% 只评价一次，标准差为 NaN；其他点的标准差不是置信区间。")
    print("缺失位置、类别、训练数据和标签不变；测试集未参与拟合或评分。")
    print("两模型共享统一 1 号预处理规则与相同验证扰动；逻辑回归额外做标准化，阈值沿用各自已冻结验证结果。")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"Logistic": "#2878B5", "LightGBM": "#D95319"}
    for ax, (mean_column, std_column, title) in zip(axes, [
        ("f1_mean", "f1_std", "Validation F1"),
        ("auc_mean", "auc_std", "Validation ROC-AUC"),
    ]):
        for model_name in ("Logistic", "LightGBM"):
            rows = summary_df[
                summary_df["model"] == model_name
            ].sort_values("noise_strength")
            ax.plot(
                rows["noise_strength"] * 100, rows[mean_column],
                marker="o", color=colors[model_name], label=model_name,
            )
            repeated = rows[rows["repeats"] > 1]
            ax.errorbar(
                repeated["noise_strength"] * 100, repeated[mean_column],
                yerr=repeated[std_column], fmt="none", capsize=4,
                color=colors[model_name],
            )
        ax.set_title(title)
        ax.set_xlabel("Noise SD / training feature SD (%)")
        ax.set_ylabel(title)
        ax.set_xticks([strength * 100 for strength in strengths])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(
        f"Gaussian input stress test ({len(scales)} selected numeric features, unified preprocessing)\n"
        "Mean and sample SD; clean baseline evaluated once",
        fontsize=11,
    )
    fig.tight_layout()
    output_dir = Path(output_root) if output_root is not None else project_root / "outputs" / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(
        output_dir / "noise_runs.csv",
        index=False, encoding="utf-8-sig", float_format="%.17g",
    )
    summary_df.to_csv(
        output_dir / "noise_summary.csv",
        index=False, encoding="utf-8-sig", float_format="%.17g",
    )
    print(f"\n结果表已保存：{output_dir / 'noise_runs.csv'}")
    print(f"汇总表已保存：{output_dir / 'noise_summary.csv'}")
    image_path = output_dir / "noise_comparison.png"
    fig.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图片已保存：{image_path}")

    return results_df, summary_df


def lightgbm_threshold_sensitivity(args):
    """Diagnose validation thresholds for the frozen LightGBM candidate only."""
    prepared = load_processed(args.processed_dir)
    train, validation = prepared.split.part("train"), prepared.split.part("validation")
    from classification.experiments.lightgbm import model as module
    estimator = module.build_model(None, variant="optimized")
    start = perf_counter()
    estimator.fit(train.frame, train.target)
    seconds = perf_counter() - start
    scores = predict_scores(estimator, validation.frame)
    chosen, _ = best_f1_threshold_exact(validation.target, scores)
    thresholds = np.unique(np.r_[np.arange(.01, 1, .01), chosen, .5])
    rows = threshold_table(validation.target, scores, thresholds=thresholds)
    output = Path(args.output) / args.route
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "thresholds.csv", index=False, lineterminator="\n")
    plot_threshold_sweep(rows, output / "thresholds.png", title=f"{args.route}: validation threshold sensitivity", chosen=chosen)
    save_predictions(validation.ids, validation.target, scores, threshold=chosen, path=output / "predictions.csv")
    save_json({"route": args.route, "stage": "validation", "fit_parts": ["train"],
               "parameters": module.VARIANT_PARAMETERS["optimized"], "input": prepared.info,
               "fit_seconds": seconds, "chosen_threshold": chosen,
               "metrics": classification_metrics(validation.target, scores, threshold=chosen),
               "metrics_at_0_5": classification_metrics(validation.target, scores, threshold=.5),
               "test_evaluated": False,
               "interpretation": "threshold sensitivity of a fixed model; supplementary diagnostic, not an additional hyperparameter experiment",
               "limitation": "threshold selected on validation; independent generalization requires final evaluation"},
              output / "summary.json")
    print(f"wrote {output}; validation only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument(
        "--experiment", choices=("size", "noise", "both"), default=None,
        help="size: 数据规模；noise: 输入噪声；both: 依次运行两项（未指定 --route 时默认 size）",
    )
    parser.add_argument(
        "--route", choices=("lightgbm",), default=None,
        help="lightgbm: 仅运行候选二冻结参数的验证阈值敏感性诊断",
    )
    parser.add_argument("--processed-dir", default="outputs/data",
                        help="frozen export directory for --route lightgbm")
    parser.add_argument("--output", default=None,
                        help="output directory (default: outputs/robustness)")
    args = parser.parse_args()

    if args.route == "lightgbm" and args.experiment is None:
        if args.output is None:
            args.output = "outputs/robustness"
        lightgbm_threshold_sensitivity(args)
        return

    experiment = args.experiment or "size"
    output_root = Path(args.output) if args.output is not None else None
    if experiment in ("size", "both"):
        run_size_experiment(output_root=output_root)
    if experiment in ("noise", "both"):
        run_noise_experiment(output_root=output_root)


if __name__ == "__main__":
    main()
