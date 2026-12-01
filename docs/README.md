# docs：文档索引与写作约定

## 每篇文档放什么

| 文件 | 放什么 | 谁写 | 状态 |
| --- | --- | --- | --- |
| `README.md`（本文） | 索引、写作要求、硬约定 | 0 号 | — |
| `model-selection.md` | 模型层待定事项、候选清单、决策记录表 | 0 号维护，全员填 | 候选一已定，候选二/拓展待定 |
| `team.md` | 四人分工、验收标准、里程碑、协作规则 | 0 号 | 初稿 |
| `reuse.md` | 期中大作业可复用资产与不可复用的坑 | 0 号 | 已审计 |
| `analysis/` | 每个候选一篇实验记录 + 1 号的数据说明 `data.md` | 各负责人 | 已有 `data.md`、`logistic.md` |
| `agents/` | issue tracker、triage、domain 约定 | 0 号 | — |
| `PPT/` | 汇报材料（可选） | 0 号 | 空 |
| `机器学习-作业2-…pdf` | 课程作业要求原件 | — | — |

## analysis/ 怎么写

- **先定模型，再建文件**。算法没定之前不要建 `xx.md` 占位；定下来后文件名就用算法名
  （`logistic.md`、`random_forest.md`），若小组决定按方向组织，再统一改名并同步本文索引。
- 每篇固定四节：**方法**（原理 + 关键超参 + 为什么选它）、**设置**（划分、阈值、指标）、
  **结果**（表格，数字必须来自 `outputs/<候选>/metrics.json`）、**讨论**（与另一候选对比、失败原因、局限）。
- 不贴大段代码（命令写清即可），不放图（图在 `outputs/`，引用路径），不手写数字。

## 三条硬约定

1. **只切分，不拟合**：`data.py` 只读数据和划分；填补、独热、标准化必须在**训练部分**上拟合——
   原始帧路线把它们放进 `features.build_preprocessor()` 的 Pipeline（训练折内 `fit`）；
   导出路线由 1 号的 `experiments/data/preprocess.py` 拟合后导出 CSV，因此导出**不适合严格交叉验证**
   （折内不会重拟合，见 `docs/analysis/data.md`）。
2. **`build_model(columns, *, variant)`**：候选只暴露这一个函数，返回**未训练**的 Pipeline；变体名固定
   `baseline` / `optimized`（复用实现可用 `reuse`）。预处理必须走公共函数，不要自己读 CSV 或划分。
   **例外**：候选一读的是 1 号冻结的导出 `outputs/data/processed_*.csv`，所以它的 Pipeline 只有
   `StandardScaler + 分类器`；若被传入原始帧的列信息，它会显式报错，避免两套预处理混用。
3. **防泄漏三条**：训练/验证/测试三段互斥；阈值与超参只在 `validation` 上选；不允许用 `target` 删样本
   或做目标编码。

## 改公共模块的流程

改 `data.py` / `features.py` / `experiment.py` / `runner.py` 之前，先在 issue 里写"为什么改、影响谁"，
改完同步更新本文的约定与 `src/classification/experiments/README.md`，并跑一遍别人的候选。
