# experiments：候选模型槽位

每个子目录 = 一个候选模型（或一个流程）。换算法 = 换目录，公共文件不动。

| 目录 | 性质 |
| --- | --- |
| `data/`、`robustness/`、`final/` | 流程（数据审计与导出、拓展分析、最终评估） |
| `logistic/` | 候选一（已定）：逻辑回归，读 `outputs/data/processed_*.csv` |
| `lightgbm/` | 候选二：冻结输入、验证集选参、精确阈值与报告生成 |
| `boosting/` | 独立保留的期中 LightGBM 参数复用参考 |

## 一个候选的组成

- `model.py`：`build_model(columns, *, variant)`，返回**未训练**的 Pipeline。
- `run.py`：argparse + 遍历变体 + `run_route`（+ 两个变体时 `compare_runs`）。
- `__init__.py`：空文件。

## 新增一个候选

1. 复制一个现有目录，改名为算法名（小写，如 `svm`、`lightgbm`）。
2. 只改 `model.py`：换 estimator 与变体参数；预处理仍用 `features.build_preprocessor`。
3. 只改 `run.py` 的 import 与 metadata 两处。
4. 跑 `python -m classification.experiments.<name>.run`，产物落 `outputs/<name>/`。
5. 在 `docs/model-selection.md` 第 3 节登记，并补 `docs/analysis/` 的记录。

`final` 不用改：`--route <目录名>` 会按目录名动态导入。

## 硬要求

- 不读 CSV、不划分数据、不做独热——这些在公共层。
  **例外**：候选一读 1 号冻结的 `outputs/data/processed_*.csv`（已编码），因此它只做标准化，
  并在收到原始帧列信息时显式报错。
- 变体名固定 `baseline` / `optimized`（复用实现可 `reuse`），`build_model` 会校验。
- `build_model` 里不许 `fit`，否则交叉验证会泄漏。
- 必须能给 `predict_proba`；只有 `decision_function` 的算法在 `model.py` 里包一层校准。
- 淘汰候选 = 删目录 + 在决策表记一行理由，不要留半成品。

## 原始帧公共流程

公共聚合已修正为严格 `event < listing`，同日也排除；空历史事件不移除借据。
预处理仍在训练 Pipeline 内拟合。与逻辑回归冻结导出的剩余差异见 `docs/README.md`。

## 候选二 LightGBM 命令

```powershell
$env:PYTHONPATH = 'src'
python -m classification.experiments.lightgbm.run --search
python -m classification.experiments.lightgbm.run --report-only
```

默认产物目录为 `outputs/lightgbm/`，分析写入 `docs/analysis/lightgbm.md`。
LightGBM 保留 `model.py + run.py`：模型和参数在 model.py，搜索、运行和报告在 run.py。
运行完成自动更新分析；`--report-only` 只读取现有结果，不加载数据或构建模型，
`--report <路径>` 指定文档位置。

LightGBM 使用公共 `classification.data.load_processed`，默认只读取
`outputs/data/processed_train.csv`、`processed_validation.csv`，核对冻结划分清单并记录输入哈希。
输入为 978 列 float32 冻结特征。
LightGBM 只转 CSR，不重复填补、独热或缩放；11 组配置只拟合训练导出，
参数与精确 F1 阈值在验证集选择，不在冻结导出上做内部 CV。

`baseline` 固定阈值 0.5；`threshold_only` 复用基线概率；`optimized` 为验证选定配置。
不加 `--search` 时复现已有搜索或冻结配置，重新选择验证阈值。
LightGBM 使用精确 PR 分数节点选择阈值。
公共预测保留 17 位有效数字，逐位回读使用 `float_precision='round_trip'`。

## 4 号拓展与 0 号最终评估命令

在项目根目录使用已安装依赖的解释器运行：

```powershell
$env:PYTHONPATH = 'src'
python -m classification.experiments.robustness.run --experiment size
python -m classification.experiments.robustness.run --experiment noise
python -m classification.experiments.robustness.run --experiment both
python -m classification.experiments.robustness.run --route lightgbm
python -m classification.experiments.final.run --route logistic --variant optimized
python -m classification.experiments.final.run --route lightgbm --variant optimized
```

- `robustness --experiment {size,noise,both}`：两模型共享统一 1 号预处理规则（样本量实验逐子集重拟合，噪声实验在干净训练集拟合后仅对验证扰动副本 `transform`），自动读取并校验 `outputs/<route>/optimized/metrics.json` 中的冻结参数与阈值，输出至 `outputs/robustness/`；说明见 [拓展分析](../../../docs/analysis/robustness.md)。
- `robustness --route lightgbm`：保留候选二冻结参数的验证阈值敏感性诊断，输出至 `outputs/robustness/lightgbm/`。
- `final --route {logistic,lightgbm} --variant {baseline,optimized}`：两条路线统一调用公共 `classification.data.load_processed(..., include_test=True)` 读取 1 号冻结导出，校对冻结参数与验证阈值，验证与测试两阶段分别新建模型，输出至 `outputs/final/<route>/<variant>/`，已有结果时拒绝覆盖。加 `--holdout` 可同时对 `processed_unlabelled.csv` 打分。
