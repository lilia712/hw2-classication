# 四人分工

本组 4 人：0 号兼任 4 号，因此仍是四人。**候选一为逻辑回归，候选二为 LightGBM，拓展方向为数据规模与输入噪声；两候选均已统一 1 号预处理并完成最终测试**；
最新状态见 [模型层决策](model-selection.md)。

| 角色 | 负责目录 / 文件 | 交付物 | 验收 |
| --- | --- | --- | --- |
| **0 号**：仓库维护 + 整合 | `README.md`、`docs/`、`requirements.txt`、`src/classification/{experiment,reporting,runner}.py`、`src/tests/`、`experiments/final/` | 公共件、测试、最终评估、报告统稿 | 测试能跑；`final` 产出测试集指标；报告里每个数字都能在 `outputs/` 找到 |
| **1 号**：数据与特征 | `src/classification/{data,features}.py`、`experiments/data/`、`docs/analysis/data.md`、`dataset_risk/README.md` | 数据审计、固定划分、预处理导出、数据说明 | `outputs/data/preprocessing_metadata.json` 可复现；新特征能说清是行内统计或在 Pipeline 内拟合 |
| **2 号**：模型候选一（逻辑回归） | `experiments/logistic/`、`docs/analysis/logistic.md` | 已完成：baseline / optimized、选择网格、同族对照、分析四节 | `outputs/logistic/` 齐全；算法已登记；数字与 `metrics.json` 一致 |
| **3 号**：模型候选二（LightGBM） | `experiments/lightgbm/`、`docs/analysis/lightgbm.md` | 已完成：基于 1 号冻结导出的 baseline、threshold_only、optimized 对照与 11 配置验证选参 | 与候选一家族不同、输入一致；只在验证集选参与精确阈值，数字与产物一致 |
| **4 号**（0 号兼）：拓展 | `experiments/robustness/`、`docs/analysis/robustness.md` | 已完成：统一 1 号预处理下的数据规模与输入噪声两项拓展实验 | 有数字、有图、有结论、逐子集重拟合无泄漏 |

## 里程碑

| 节点 | 内容 | 谁 |
| --- | --- | --- |
| M1 | 数据与划分冻结（已完成），预处理导出已提交 | 1 号 |
| M2 | 两候选与拓展方向均已选定：逻辑回归、LightGBM、数据规模与输入噪声 | 全员 |
| M3 | 两候选基于 1 号冻结导出的 baseline 与优化对照均完成并提交 | 2、3 号 |
| M4 | 统一预处理拓展实验完成 + 参数与阈值冻结 | 4 号、0 号 |
| M5 | `final` 统一评估完成 + 报告与 PPT 统稿（待收尾） | 0 号 |

## 协作规则

1. 任务用 GitHub Issues 认领，标题写"角色 + 动作 + 对象"；完成后把命令与指标写进 issue。
2. 换算法只要在 `model-selection.md` 记一行；**换主方向**才需要全组同意。
3. 公共模块改动前先在 issue 说明影响，改完跑一遍别人的候选。
4. `outputs/` 里的数字只能由命令生成，不许手改；数字对不上就重跑。
5. `final` 只由 0 号在参数冻结后跑一次。
6. 2026-12-03 用户已授权将候选二实现与可复核产物提交到仓库；独立测试仍由 0 号最终统一评估。

## 报告里的分工写法

> 本组共 4 人。A 负责仓库维护与最终整合（目录与接口、公共评估与产物工具、单元测试、最终测试、报告统稿）；
> B 负责数据与特征（三表审计、划分、聚合特征、防泄漏校验）；C 与 D 各负责一个模型候选（算法选定、训练调参、
> 结果分析）；拓展方向由 A 兼。四人共同完成结果讨论与报告撰写。

把 A/B/C/D 换成姓名学号；C 与 D 的具体算法分别为逻辑回归和 LightGBM。
