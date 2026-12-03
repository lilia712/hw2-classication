# docs：文档索引与写作约定

## 每篇文档放什么

| 文件 | 放什么 | 谁写 | 状态 |
| --- | --- | --- | --- |
| `README.md`（本文） | 索引、写作要求、硬约定 | 0 号 | — |
| `model-selection.md` | 候选清单、决策记录与剩余待定事项 | 0 号维护，全员填 | 逻辑回归与 LightGBM 已定，拓展待定 |
| `team.md` | 四人分工、验收标准、里程碑、协作规则 | 0 号 | 初稿 |
| `reuse.md` | 期中大作业可复用资产与不可复用的坑 | 0 号 | 已审计 |
| `analysis/` | 每个候选一篇实验记录 + 1 号的数据说明 `data.md` | 各负责人 | `data.md`、`logistic.md`、`lightgbm.md` |
| `analysis/lightgbm.md` | LightGBM 四节记录、初轮选型依据与优化对照，由运行产物生成 | 3 号 | 算法已选定，优化与验收完成，用户已授权提交 |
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

## 候选二 LightGBM 本地优化（2026-12-02）

用户已选定 LightGBM；随机森林实现与两模型通用比较流程移除。
首轮简短证据保存在 `outputs/lightgbm/initial_comparison.json`，完整原始 trial 留在已忽略的
`.local-checks/` 历史中供本地回退。历史结果保留原口径，不能当作新一轮优化结果。
运行 `python -m classification.experiments.lightgbm.run --search`，产物在 `outputs/lightgbm/`；
运行 `python -m classification.experiments.lightgbm.report`，从产物生成 `analysis/lightgbm.md`。

LightGBM 继续使用 `prepare_dataset` 原始帧与公共预处理 Pipeline，核对冻结划分清单。
新搜索只在固定训练集内做分层 3 折交叉验证，对 10 组有界配置按平均 Average Precision、ROC-AUC
筛出一个新配置；每折重新拟合填补与独热编码，固定树数，不使用验证集早停。
随后仅在验证集上比较新配置与上一轮配置，分别按精确 PR 阈值选择最大 F1，保留较优配置。
`baseline` 使用默认阈值 0.5；`threshold_only` 复用基线概率；`previous` 保留旧参数和其精确验证阈值；
`optimized` 为最终保留配置，另存 `cv_candidate` 作为备选证据；`previous_fixed` 保留旧阈值 0.60 对照。
该流程不调用 `final`；验证集仍参与最终配置与阈值选择，结果属于开发结果。
模型通过 `THRESHOLD_SELECTOR` 声明精确 PR 阈值函数，`final` 会按此声明选择验证阈值，未声明的候选
保持原阈值网格。`runner.py` 仅更新过时的目录与输入说明，公共运行逻辑不变。
公共 `reporting.save_predictions` 统一保留 17 位有效数字，避免精确阈值因六位小数舍入而与标签冲突；
需要逐位回读时使用 `pd.read_csv(..., float_precision='round_trip')`。现有指标定义不变。

本次修复 `features.py` 的公共时间口径：两种事件聚合都只保留严格早于 `ListingInfo1` 的记录，
排除同日、未来和无效日期；没有历史事件的借据仍由左连接保留。该策略与 1 号冻结导出一致。
原始训练数据中被排除的实际记录均为同日事件：日志 42,942 条、资料修改 2,861 条，未发现未来记录。
行内聚合无需拟合；填补与编码仍只在训练部分拟合。

候选二与逻辑回归导出还存在口径差异：原始帧保留两个高缺失字段，事件计数缺失由中位数填补，
类别缺失由众数填补；导出另有删列、计数零填和类别缺失占位符。
首轮 RF 与 LightGBM 使用相同原始输入；当前 LightGBM 与既有逻辑回归数字的差异仍不能完全归因于模型。
公共修复不改变已提交的逻辑回归导出；需用聚合测试及既有候选训练验证兼容性。
此前按用户要求仅本地开发；2026-12-03 用户已授权提交。公共变更原因、影响与验收见
[#1](https://github.com/lilia712/hw2-classication/issues/1)，候选二任务见
[#2](https://github.com/lilia712/hw2-classication/issues/2)。两项均登记后按仓库约定直接提交 main。

## 改公共模块的流程

改 `data.py` / `features.py` / `experiment.py` / `runner.py` 之前，先在 issue 里写"为什么改、影响谁"，
改完同步更新本文的约定与 `src/classification/experiments/README.md`，并跑一遍别人的候选。
