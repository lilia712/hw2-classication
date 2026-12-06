# outputs：运行产物

只放**命令生成**的东西。结论写进 `docs/analysis/`，不要写在这里；数字不许手改。

| 目录 | 生成命令 | 内容 |
| --- | --- | --- |
| `data/` | `... .data.run` | `audit.json`（数据事实）、`feature_statistics.csv`、`split.csv`（`id,part,row,target`）、两张图 |
| `data/` | `... .data.preprocess` | 预处理后的训练、验证、测试及无标签 CSV、处理参数及转换器；细节见 `docs/analysis/data.md` |
| `<候选>/<variant>/` | `... .<候选>.run` | `metrics.json`、`predictions.csv`、`confusion.png`；两个变体时另有 `comparison.json` / `.png` |
| `lightgbm/` | `... .lightgbm.run --search` | 冻结输入的验证集 11 配置搜索、精确阈值、协议与环境、耗时与图表 |
| `lightgbm/<variant>/` | 同上 | `baseline/`、`threshold_only/`、`optimized/` 的指标、全精度概率与混淆矩阵 |
| `robustness/` | `... .robustness.run` | 网格 `regularisation.csv`、`threshold_curve.png`、`recommendation.json` |
| `robustness/lightgbm/` | `... .robustness.run --route lightgbm` | LightGBM 冻结参数的验证阈值敏感性结果 |
| `final/validation/`、`final/test/` | `... .final.run` | 选阈值用的验证结果；一次性测试结果 |
| `final/summary.json` | 同上 | 阈值 + 测试集指标（报告"最终测试"的唯一数字来源） |
| `final/lightgbm/{validation,test}/` | `... .final.run --route lightgbm` | LightGBM 验证与一次性测试结果 |
| `final/lightgbm/summary.json` | 同上 | LightGBM 最终摘要；已有 summary 时拒绝覆盖 |
| `final/holdout_scores.csv` | 同上加 `--holdout` | 3 万条无标签借据打分，演示用，不算指标；已 git-ignore |

`<候选>` = `src/classification/experiments/` 下的目录名。当前已有：`data/`（1 号）、
`logistic/`（候选一，2 号）、`lightgbm/`（候选二，3 号）。
LightGBM 的新加载器 `classification.data.load_processed` 默认只读取冻结训练、验证导出，
使用与逻辑回归相同列顺序的 978 列 float32 特征；只转换 CSR，不重复预处理。
LightGBM 在验证集上选择参数与精确阈值，不在冻结导出上做内部 CV，threshold_only 复用基线概率。

LightGBM 训练结束自动更新分析文档；`... .lightgbm.run --report-only` 仅读取现有输出。
只有 LightGBM 最终评估请求新加载器的 `include_test=True`；非 LightGBM 公共入口行为不变。
当前没有运行真实测试集，也未据未运行的 LightGBM 拓展入口形成结论。

## 格式

- `metrics.json`：`name / variant / stage / fit_parts / split_seed / threshold / metrics{...} / data{events, design_columns, sources}`。
- `predictions.csv`：四列 `id,y_true,score,y_pred`，行序与划分一致，`y_pred = score >= threshold`。
- 分数保留 17 位有效数字；精确回读用 `float_precision='round_trip'`，避免阈值边界舍入。
- 图用英文标注（默认字体没有中文字形），中文解释写在 md 里。

## 归谁

`data/` 归 1 号；两个候选目录各归 2、3 号；`robustness/` 归 4 号；`final/` 归 0 号。
