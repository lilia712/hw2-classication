# experiments：候选模型槽位

每个子目录 = 一个候选模型（或一个流程）。换算法 = 换目录，公共文件不动。

| 目录 | 性质 |
| --- | --- |
| `data/`、`robustness/`、`final/` | 流程（数据审计与导出、拓展分析、最终评估） |
| `logistic/` | 候选一（已定）：逻辑回归，读 `outputs/data/processed_*.csv` |
| `lightgbm/` | 候选二（用户已选定）：LightGBM、训练集内搜索、验证比较与报告生成 |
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

## 候选二 LightGBM 命令

```powershell
$env:PYTHONPATH = 'src'
python -m classification.experiments.lightgbm.run --search
python -m classification.experiments.lightgbm.report
```

默认产物目录为 `outputs/lightgbm/`，分析写入 `docs/analysis/lightgbm.md`。
运行前核对 `outputs/data/split.csv`。10 组有界配置仅在训练集内进行分层 3 折 CV，
按平均 AP、ROC-AUC 筛一个新配置；每折建立全新 Pipeline，重新拟合填补与独热编码。
固定树数，不以验证集早停。随后在固定验证集上比较该配置与旧 LightGBM 配置，
各自按精确 PR 阈值选择最大 F1，保留较优者；测试集不参与。

输出中的 `baseline` 固定阈值 0.5；`threshold_only` 复用 baseline 概率，只调整阈值；
`previous` 使用旧参数与精确验证阈值；`optimized` 使用保留配置与其验证阈值。
另存 `cv_candidate` 备选结果和 `previous_fixed` 旧阈值对照。阈值控制属于评价产物，不额外训练另一种模型。
LightGBM 的 `THRESHOLD_SELECTOR` 声明与最终入口共享精确 PR 阈值策略，其它候选仍用原阈值网格。
不加 `--search` 时复现模型模块冻结配置，重新在验证集选择阈值。
初轮比较简表留在 `outputs/lightgbm/initial_comparison.json`，完整 trial 留在 `.local-checks/` 历史；
RF、旧 tree 与两模型通用比较实现已移除。用户已授权按仓库流程提交，任务记录见 Issue #2。
公共预测导出保留 17 位有效数字，与精确 PR 阈值策略一致；公共变更及兼容性验收见 Issue #1。

公共聚合已修正为严格 `event < listing`，同日也排除；空历史事件不移除借据。
预处理仍在训练 Pipeline 内拟合。与逻辑回归冻结导出的剩余差异见 `docs/README.md`。
