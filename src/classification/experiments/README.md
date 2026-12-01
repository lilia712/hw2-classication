# experiments：候选模型槽位

每个子目录 = 一个候选模型（或一个流程）。换算法 = 换目录，公共文件不动。

| 目录 | 性质 |
| --- | --- |
| `data/`、`robustness/`、`final/` | 流程（数据审计与导出、拓展分析、最终评估） |
| `logistic/` | 候选一（已定）：逻辑回归，读 `outputs/data/processed_*.csv` |
| `tree/`、`boosting/` | 参考实现（候选二未定）：决策树/森林、复用期中的 LightGBM |

## 一个候选的组成

- `model.py`：`build_model(columns, *, variant)`，返回**未训练**的 Pipeline。
- `run.py`：argparse + 遍历变体 + `run_route`（+ 两个变体时 `compare_runs`）。
- `__init__.py`：空文件。

## 新增一个候选

1. 复制一个现有目录，改名为算法名（小写，如 `svm`、`random_forest`）。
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
