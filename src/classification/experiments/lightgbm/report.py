"""Generate the LightGBM experiment record from local training and validation artifacts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="outputs/lightgbm")
    parser.add_argument("--output", default="docs/analysis/lightgbm.md")
    args = parser.parse_args()
    source, destination = Path(args.input), Path(args.output)
    load = lambda name: json.loads((source / name).read_text(encoding="utf-8"))
    link = lambda name: Path(os.path.relpath(source / name, destination.parent)).as_posix()
    selection, protocol, timing = load("selection.json"), load("protocol.json"), load("timing.json")
    labels = (("baseline", "基线，固定 0.5"), ("threshold_only", "基线，仅调阈值"),
              ("previous_fixed", "旧配置，固定 0.60"), ("previous", "旧配置，精确阈值"),
              ("cv_candidate", "本轮备选，精确阈值"), ("optimized", "最终保留配置"))
    payloads = {name: load(f"{name}/metrics.json") for name, _ in labels}
    if selection["parameters"] != payloads["optimized"]["data"]["parameters"]:
        raise ValueError("selected parameters differ from the generated optimized metrics")
    lines = [
        "# 候选二：LightGBM", "", "## 方法", "",
        "用户已选定 LightGBM 为候选二，与候选一逻辑回归组成两类传统分类方法。",
        "LightGBM 逐轮按梯度叠加树，能学习非线性与特征交互；叶优先生长需要控制叶子数、叶样本、",
        "树深、采样和正则。关键参数还包括学习率、树数和类别权重。CPU 4 线程、种子 42，",
        "使用公共预处理后的稀疏输入，不使用原生类别处理或 GPU。", "",
        "依据：[LightGBM 调参](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html)、",
        "[防止预处理泄漏](https://scikit-learn.org/stable/common_pitfalls.html)。", "",
        "随机森林及两模型比较实现已精简移除；仅保留首轮简短证据 `initial_comparison.json`。",
        "详细旧代码和原始产物保存在已忽略的 `.local-checks/initial_candidates/`，不参与当前运行。", "",
        "## 设置", "",
        "固定训练/验证/测试为 21,000/4,500/4,500，seed=42。运行前核对冻结划分清单。",
        "训练集内部 StratifiedKFold 3 折，对十组预设配置按平均 Average Precision、平均 ROC-AUC 排序，",
        "保留第一个平分配置。每折重新拟合填补与独热编码，使用固定树数，不使用正式验证集早停。",
        "AP 是 sklearn 的 average_precision_score，与梯形积分 PR-AUC 的定义不同。", "",
        "交叉验证只筛出一个备选，再与既有配置分别在验证集选择阈值，按验证 F1、AUC、Recall",
        "保留较优者；完全平分时保留旧配置。验证集因而参与最后一次配置对照和阈值选择，",
        "以下属于开发结果，不能作为独立泛化估计。测试集未评分。", "",
        "阈值遍历 precision_recall_curve 的全部真实分数节点，最大化 F1；平分先取更高 Recall，",
        "再取更低阈值。输出保留完整分数精度，回读验收使用 pandas 的 float_precision='round_trip'。",
        "final 入口按模型的 THRESHOLD_SELECTOR 使用同一策略，本轮没有调用 final。", "",
        "事件只统计严格早于借据日期的记录，同日也排除。数值中位数填补、缺失指示、类别众数填补、",
        "训练频次低于 50 的类别合并后独热编码，全部在 Pipeline 训练部分拟合，不标准化。",
        "与逻辑回归冻结导出的删列、计数零填和类别缺失处理仍有差异，不将全部性能差异归因于算法。", "",
        "```powershell", "$env:PYTHONPATH = 'src'",
        ".\\.venv\\Scripts\\python.exe -m classification.experiments.lightgbm.run --search",
        ".\\.venv\\Scripts\\python.exe -m classification.experiments.lightgbm.report", "```", "",
        "不加 --search 时读取已有交叉验证候选并复现验证对照，不重复交叉验证；新目录无 CV 记录时使用冻结配置。",
        "已选参数见 selection.json，运行环境见 protocol.json；运行时可重建 optimized/model.joblib，该二进制仅本地生成，不随仓库提交。", "",
        "## 结果", "",
        "以下数值从相应 metrics.json 自动生成；均为同一验证集结果。", "",
        "| 对照 | 阈值 | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in labels:
        payload = payloads[name]
        metrics = payload["metrics"]
        values = [metrics[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")]
        lines.append(f"| {label} | {payload['threshold']:.8f} | "
                     + " | ".join(f"{value:.4f}" for value in values) + " |")
    cv_path = source / "cv_selection.json"
    if cv_path.exists():
        cv = load("cv_selection.json")
        lines.extend(["", "训练集交叉验证（标准差为三折总体标准差，不是置信区间）：", "",
                      "| 配置 | AP 均值 | AP 标准差 | AUC 均值 | 三折拟合总秒 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for trial in cv["trials"]:
            mark = "（筛选备选）" if trial["index"] == cv["winner"]["index"] else ""
            lines.append(f"| {trial['index'] + 1}{mark} | {trial['mean_average_precision']:.4f} | "
                         f"{trial['std_average_precision']:.4f} | {trial['mean_roc_auc']:.4f} | {trial['fit_seconds']:.1f} |")
    lines.extend(["", "最终参数：`" + json.dumps(selection["parameters"], ensure_ascii=False, sort_keys=True) + "`。", "",
                  "拟合耗时包含预处理与模型 fit，不含预测、绘图、写文件。复用的拟合不重复计时。", ""])
    for name in ("baseline", "previous", "cv_candidate"):
        row = timing[name]
        suffix = "（复用 previous，无新增拟合）" if row.get("reused_previous_fit") else ""
        lines.append(f"- {name}：fit {row['fit_seconds']:.1f} 秒；predict {row['predict_seconds']:.2f} 秒；"
                     f"{row['encoded_feature_count']} 列{suffix}。")
    lines.extend(["", f"图：[指标对照]({link('comparison.png')})、[ROC/PR]({link('ranking_curves.png')})、",
                  f"[阈值曲线]({link('thresholds.png')})、[混淆矩阵]({link('optimized/confusion.png')})。", "",
                  "## 讨论", ""])
    old = payloads["previous_fixed"]["metrics"]
    previous = payloads["previous"]["metrics"]
    candidate = payloads["cv_candidate"]["metrics"]
    optimized = payloads["optimized"]["metrics"]
    lines.append(f"旧配置仅将 0.60 网格阈值改为精确阈值，F1 从 {old['f1']:.4f} 变为 {previous['f1']:.4f}；"
                 f"AUC 保持 {previous['roc_auc']:.4f}，这部分收益来自阈值。")
    lines.append(f"训练 CV 备选在验证集 F1 为 {candidate['f1']:.4f}，最终保留配置 F1 为 {optimized['f1']:.4f}，"
                 f"AUC 为 {optimized['roc_auc']:.4f}。")
    lines.append("本轮新参数通过验证对照后保留。" if selection["chosen_from"] != "previous_configuration" else
                 "本轮交叉验证备选未超过旧配置，保留旧参数和精确阈值；不能把新增搜索称为参数性能提升。")
    lines.extend(["AP、AUC 与选阈值后的 F1 衡量不同方面，训练 CV 中的优势不保证验证 F1 同步提升。",
                  "类别加权会改变分数分布，选定阈值不是风险概率的业务校准结论。",
                  "单次划分、有限搜索及验证集选择均有局限；最终泛化指标留给方案冻结后的独立测试。",
                  "源码、指标、预测与图表按仓库目录交付，任务与公共改动分别见 Issue #2 和 #1。独立测试评估仍留给最终统一流程。", ""])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
