# 期中大作业可复用资产：结论与坑

数据是同一份，但期中的目标、指标、交付物都不同。**能复用环境、类型字典、超参数、特征思路；
不能复用已保存的特征矩阵和预测。**

## 1. 结论一览

| 资产 | 结论 | 说明 |
| --- | --- | --- |
| 离线 `pylibs`（lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10） | ✅ 直接用 | 本机 Python 3.11.9 实测可 import 并 `fit`；加进 `PYTHONPATH` 即可，不必安装 |
| `var_info.csv` | ✅ 直接用 | 37 个类别列 + 数值列的权威类型来源（本仓库已作为唯一类型字典） |
| `train_cv.py` 的 GBDT 参数与早停设置 | ✅ 复用配置 | 已移植到 `experiments/boosting/params.json`，改动写在 `adapted_changes` |
| `features.py` 的文本归一化、地址/运营商处理、Log/Userupdate 聚合 | ✅ 复用思路 | 行内统计，安全；本仓库 `features.py` 已重写实现 |
| `features3.py` 的 ThirdParty 跨期趋势（9 统计量 × 17 变量） | ✅ 可移植 | 期中实测 OOF AUC +0.007，行内统计 |
| `evaluate.py` 的贪心融合 + 嵌套验证 | ✅ 复用方法 | 做集成时用，目标换成 F1 |
| `features*.pkl`（约 351 MiB） | ❌ 不可用 | 建立在全量 3 万行 + 无标签测试集上，行集合与统计量都不属于本仓库划分；重建只要 8 秒 |
| `preds_*.npz` / `metrics.json` | ❌ 只作参考 | OOF 对齐 3 万行整表，且只有 AUC 口径 |
| `ref_pipeline.py` | ❌ 不要用 | 见下"三个坑" |

期中参考数字（3 万行 5 折 OOF AUC）：LightGBM 0.752、XGBoost 0.765、CatBoost 0.768、融合 0.773。
**不能当成本仓库结果**：本仓库只用 21,000 行训练、对类别列做独热、没有早停。

## 2. 三个坑

1. **`ref_pipeline.py` 把 train 和 test 拼起来做填补与编码**（`pd.concat([tr, te])` 后用全表均值/众数/类别）。
   本仓库不允许：预处理只在训练折 `fit`。
2. **它按 `target` 删极端值**（约 90 条规则，`y == 0/1` 参与筛选）。这是标签相关清洗，会改变正负比例，
   写进报告站不住。本仓库不做。
3. **它的删行规则只作用于训练表**（`n_nan < 5`，实测删 811 行 / 2.7 %），打分时又用没删过的测试表，
   训练与预测的缺失分布不一致。本仓库统一用"填补 + 缺失指示"。

另外：`features.py` 的"城市频次编码"是全表统计（含测试集），属于跨行统计，不要把这段直接抄过来。

## 3. 怎么复用

```powershell
$env:PYTHONPATH = "src;<pylibs>"      # <pylibs> 为离线 wheels 目录，按本机填，不写进文档
python -m classification.experiments.boosting.run
```

## 4. 口径差异（写报告时必须说明）

| 维度 | 期中 | 本次 |
| --- | --- | --- |
| 目标 | 给 3 万条无标签借据打排序分 | 完整分类流程 + 报告 |
| 指标 | 仅 AUC | Accuracy / Precision / Recall / F1（+ AUC） |
| 测试集 | 无标签，算不出指标 | 从有标签数据切 15 %，只评一次 |
| 不平衡 | 未处理 | 必须处理并对比 |
| 交付 | `submission.csv` | 代码 + 报告 + 运行说明 |

最容易踩的坑：直接套用期中模型会得到"AUC 0.77、F1 0.1"——0.5 阈值对 7.3 % 的正类完全不合适。
