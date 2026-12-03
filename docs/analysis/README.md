# analysis：实验记录

每个候选模型一篇。**先定模型，再建文件**；算法没定之前这里保持为空。

例外：`data.md` 由 1 号维护，写数据规模、缺失与不平衡、划分、特征方案与防泄漏论证（不是候选模型）。

用户已选定候选二为 LightGBM。记录保留为 `lightgbm.md`，由
`python -m classification.experiments.lightgbm.report` 从 `outputs/lightgbm/` 生成。
初轮与随机森林的简短选型证据在 `outputs/lightgbm/initial_comparison.json`；不再保留独立 RF 分析。

## 命名

- 用算法名：`logistic.md`、`lightgbm.md`……
- 若小组决定按方向组织，再统一改用 `direction-*.md`，并同步 `docs/README.md` 的索引。

## 每篇写什么

| 小节 | 内容 |
| --- | --- |
| 方法 | 原理（3–6 句）、关键超参、**为什么选它而不是同类其它算法** |
| 设置 | 用哪份划分、阈值怎么定、报哪些指标 |
| 结果 | 一张表：baseline 与 optimized 的 Accuracy / Precision / Recall / F1 / AUC / 训练耗时；数字取自 `outputs/<候选>/metrics.json` |
| 讨论 | 与另一候选对比、失败与过拟合的证据、这个模型在本数据上的局限 |

LightGBM 的设置需区分训练集内 3 折 AP/AUC 筛选、固定验证集比较和精确阈值选择；
结果表保留 `baseline`、`threshold_only`、`previous_fixed`、`previous`、`cv_candidate`、`optimized`。
报告须明确阈值控制复用基线概率、每折预处理独立拟合及测试集未参与选择。

## 规则

- 数字必须来自 `outputs/`，不许手写或估算；对不上就重跑。
- 不贴大段代码，命令写清即可；图放 `outputs/`，这里用路径引用。
- 负结果也要写：换算法、调参没提升，都要留一行结论，否则别人会重复踩。
