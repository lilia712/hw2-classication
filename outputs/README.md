# outputs：运行产物

只放**命令生成**的东西。结论写进 `docs/analysis/`，不要写在这里；数字不许手改。

| 目录 | 生成命令 | 内容 |
| --- | --- | --- |
| `data/` | `... .data.run` | `audit.json`（数据事实）、`feature_statistics.csv`、`split.csv`（`id,part,row,target`）、两张图 |
| `data/` | `... .data.preprocess` | 预处理后的训练、验证、测试及无标签 CSV、处理参数及转换器；细节见 `docs/analysis/data.md` |
| `<候选>/<variant>/` | `... .<候选>.run` | `metrics.json`、`predictions.csv`、`confusion.png`；两个变体时另有 `comparison.json` / `.png` |
| `lightgbm/` | `... .lightgbm.run --search` | 冻结输入的验证集 11 配置搜索、精确阈值、协议与环境、耗时与图表 |
| `lightgbm/<variant>/` | 同上 | `baseline/`、`threshold_only/`、`optimized/` 的指标、全精度概率与混淆矩阵 |
| `robustness/` | `... .robustness.run --experiment size` | `sample_size_runs.csv`、`sample_size_summary.csv`、`sample_size_comparison.png` |
| `robustness/` | `... .robustness.run --experiment noise` | `noise_runs.csv`、`noise_summary.csv`、`noise_comparison.png` |
| `robustness/lightgbm/` | `... .robustness.run --route lightgbm` | LightGBM 冻结参数的验证阈值敏感性结果（可选诊断） |
| `final/<route>/<variant>/{validation,test}/` | `... .final.run --route <route> --variant <variant>` | 统一 1 号冻结导出的验证核对与最终测试结果（`metrics.json`、`predictions.csv`、`confusion.png`） |
| `final/<route>/<variant>/summary.json` | 同上 | 冻结阈值、参数、输入 SHA-256 与测试集指标（报告"最终测试"的唯一数字来源）；已有结果时拒绝覆盖 |
| `final/<route>/<variant>/holdout_scores.csv` | 同上加 `--holdout` | 3 万条无标签借据打分，演示用，不算指标；已 git-ignore |

`<候选>` = `src/classification/experiments/` 下的目录名。当前已有：`data/`（1 号）、
`logistic/`（候选一，2 号）、`lightgbm/`（候选二，3 号）。
LightGBM 的新加载器 `classification.data.load_processed` 默认只读取冻结训练、验证导出，
使用与逻辑回归相同列顺序的 978 列 float32 特征；只转换 CSR，不重复预处理。
LightGBM 在验证集上选择参数与精确阈值，不在冻结导出上做内部 CV，threshold_only 复用基线概率。

LightGBM 训练结束自动更新分析文档；`... .lightgbm.run --report-only` 仅读取现有输出。
`final` 入口统一由公共 `classification.data.load_processed(..., include_test=True)` 加载 1 号冻结导出，已完成逻辑回归与 LightGBM 的 `optimized` 最终评估（位于 `outputs/final/{logistic,lightgbm}/optimized/`）。

## 拓展产物口径

- `--experiment both` 依次运行数据规模与输入噪声两项；不加参数默认运行 `size`。两模型均使用统一 1 号预处理规则并在当前训练子集/干净训练集上拟合。
- `sample_size_runs.csv`：26 条，记录模型、比例、训练样本数、抽样种子、正类数、冻结阈值、训练集与验证集 F1/ROC-AUC、训练-验证泛化差距（`f1_gap`/`auc_gap`）和训练耗时。
- `sample_size_summary.csv`：10 条，按模型和样本量汇总 `repeats`、训练/验证 F1 与 ROC-AUC 的均值和样本标准差（`ddof=1`）、平均泛化差距及训练耗时。
- `noise_runs.csv`：20 条，记录模型、噪声强度、种子、扰动列数（11 列）、冻结阈值、五项分类指标及相对无噪声基准的 F1/AUC 绝对下降量。
- `noise_summary.csv`：8 条，按模型和噪声强度汇总重复次数、F1/ROC-AUC 的均值与样本标准差、平均下降量。
- `f1_drop`、`auc_drop` = 无噪声指标 − 当前指标；正数表示下降，负数表示提高。100% 样本量与 0% 噪声只运行一次（`repeats=1`），标准差字段留空。
- 所有拓展指标均来自验证集，不能代替 `final` 的独立测试结果；细节见 `docs/analysis/robustness.md`。

## 格式

- `metrics.json`：`name / variant / stage / fit_parts / split_seed / threshold / metrics{...} / data{events, design_columns, sources}`。
- `predictions.csv`：四列 `id,y_true,score,y_pred`，行序与划分一致，`y_pred = score >= threshold`。
- 分数保留 17 位有效数字；精确回读用 `float_precision='round_trip'`，避免阈值边界舍入。
- 图用英文标注（默认字体没有中文字形），中文解释写在 md 里。

## 归谁

`data/` 归 1 号；两个候选目录各归 2、3 号；`robustness/` 归 4 号；`final/` 归 0 号。
