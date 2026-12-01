# outputs：运行产物

只放**命令生成**的东西。结论写进 `docs/analysis/`，不要写在这里；数字不许手改。

| 目录 | 生成命令 | 内容 |
| --- | --- | --- |
| `data/` | `... .data.run` | `audit.json`（数据事实）、`feature_statistics.csv`、`split.csv`（`id,part,row,target`）、两张图 |
| `data/` | `... .data.preprocess` | 预处理后的训练、验证、测试及无标签 CSV、处理参数及转换器；细节见 `docs/analysis/data.md` |
| `<候选>/<variant>/` | `... .<候选>.run` | `metrics.json`、`predictions.csv`、`confusion.png`；两个变体时另有 `comparison.json` / `.png` |
| `robustness/` | `... .robustness.run` | 网格 `regularisation.csv`、`threshold_curve.png`、`recommendation.json` |
| `final/validation/`、`final/test/` | `... .final.run` | 选阈值用的验证结果；一次性测试结果 |
| `final/summary.json` | 同上 | 阈值 + 测试集指标（报告"最终测试"的唯一数字来源） |
| `final/holdout_scores.csv` | 同上加 `--holdout` | 3 万条无标签借据打分，演示用，不算指标；已 git-ignore |

`<候选>` = `src/classification/experiments/` 下的目录名。当前已有：`data/`（1 号）、`logistic/`（候选一，2 号）。

## 格式

- `metrics.json`：`name / variant / stage / fit_parts / split_seed / threshold / metrics{...} / data{events, design_columns, sources}`。
- `predictions.csv`：四列 `id,y_true,score,y_pred`，行序与划分一致，`y_pred = score >= threshold`。
- 图用英文标注（默认字体没有中文字形），中文解释写在 md 里。

## 归谁

`data/` 归 1 号；两个候选目录各归 2、3 号；`robustness/` 归 4 号；`final/` 归 0 号。
