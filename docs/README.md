# docs：文档索引与写作约定

## 每篇文档放什么

| 文件 | 放什么 | 谁写 | 状态 |
| --- | --- | --- | --- |
| `README.md`（本文） | 索引、写作要求、硬约定 | 0 号 | — |
| `model-selection.md` | 候选清单、决策记录与剩余待定事项 | 0 号维护，全员填 | 逻辑回归、LightGBM 与拓展均已定 |
| `team.md` | 四人分工、验收标准、里程碑、协作规则 | 0 号 | 已同步最新进度 |
| `reuse.md` | 期中大作业可复用资产与不可复用的坑 | 0 号 | 已审计 |
| `analysis/` | 每个候选一篇实验记录 + `data.md` + `robustness.md` | 各负责人 | `data.md`、`logistic.md`、`lightgbm.md`、`robustness.md` |
| `analysis/lightgbm.md` | LightGBM 四节记录与优化对照，由运行产物生成 | 3 号 | 使用团队冻结输入 |
| `analysis/robustness.md` | 数据规模与输入噪声两项拓展实验记录（统一 1 号预处理） | 4 号 | 已完成 |
| `agents/` | issue tracker、triage、domain 约定 | 0 号 | — |
| `PPT/` | 汇报材料（可选） | 0 号 | 空 |
| `机器学习-作业2-…pdf` | 课程作业要求原件 | — | — |

## analysis/ 怎么写

- **先定模型，再建文件**。算法没定之前不要建 `xx.md` 占位；定下来后文件名就用算法名
  （`logistic.md`、`lightgbm.md`），若小组决定按方向组织，再统一改名并同步本文索引。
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
3. **防泄漏三条**：训练/验证/测试三段互斥；超参仅使用训练集内交叉验证与验证集选择，阈值仅在
   `validation` 上选，测试集不参与开发；不允许用 `target` 删样本或做目标编码。

## 候选二 LightGBM 输入与运行

LightGBM 通过 `classification.data.load_processed` 读取团队冻结的训练、验证导出，
共 978 列 float32。

LightGBM 只转换 CSR 表示，不再拟合填补、独热或缩放。公共新加载器核对冻结清单中的
ID、顺序与标签，记录输入文件 SHA-256，默认只加载训练和验证段；仅 LightGBM 最终评估
显式请求 `include_test=True`。

`python -m classification.experiments.lightgbm.run --search` 在验证集上比较 11 组配置，
并使用精确 PR 分数节点选择最大 F1 阈值；不在冻结导出上进行训练集 CV。
`baseline` 固定阈值 0.5；`threshold_only` 复用基线概率；`optimized` 为验证选定参数与阈值。
产物位于 `outputs/lightgbm/`，均为开发结果，测试集未评分。

LightGBM 保留 `model.py + run.py`：模型构建与参数在前者，训练、选参和报告在后者。
运行结束自动更新 `analysis/lightgbm.md`；`--report-only` 仅读取现有结果，
不加载数据或建模，`--report <路径>` 指定文档位置。

`final --route {logistic,lightgbm} --variant {baseline,optimized}` 统一使用公共 `load_processed(..., include_test=True)` 读取 1 号冻结导出，校对冻结参数与验证阈值，输出至 `outputs/final/<route>/<variant>/`，已有 `summary.json` 或 `test/metrics.json` 时拒绝覆盖。
`robustness --experiment {size,noise,both}` 在统一 1 号预处理规则下完成数据规模（逐子集重拟合）与输入噪声（干净训练集拟合 + 验证扰动）拓展实验；`robustness --route lightgbm` 保留冻结参数的验证阈值敏感性诊断。
注：统一预处理后已对独立测试集执行最终评估（结果见 `outputs/final/{logistic,lightgbm}/optimized/summary.json`）；该测试集在预处理统一前亦曾查看过旧结果，本轮仅因统一预处理与参数更新重新评估，未用测试分数反推调参。

公共接口与候选二任务分别见 [#1](https://github.com/lilia712/hw2-classication/issues/1)、
[#2](https://github.com/lilia712/hw2-classication/issues/2)。

## 公共原始帧接口

本次修复 `features.py` 的公共时间口径：两种事件聚合都只保留严格早于 `ListingInfo1` 的记录，
排除同日、未来和无效日期；没有历史事件的借据仍由左连接保留。该策略与 1 号冻结导出一致。
原始训练数据中被排除的实际记录均为同日事件：日志 42,942 条、资料修改 2,861 条，未发现未来记录。
行内聚合无需拟合；填补与编码仍只在训练部分拟合。

公共修复不改变已提交的逻辑回归导出；需用聚合测试及既有候选训练验证兼容性。

公共 `reporting.save_predictions` 统一保留 17 位有效数字，避免精确阈值因六位小数舍入而与标签冲突；
需要逐位回读时使用 `pd.read_csv(..., float_precision='round_trip')`。现有指标定义不变。

## 改公共模块的流程

改 `data.py` / `features.py` / `experiment.py` / `runner.py` 之前，先在 issue 里写"为什么改、影响谁"，
改完同步更新本文的约定与 `src/classification/experiments/README.md`，并跑一遍别人的候选。
