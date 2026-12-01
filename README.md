# Classification：网贷借据违约二分类

机器学习课程项目 2。数据沿用网络数据风控期中大作业的网贷借据数据，预测一笔借据**是否违约**
（`target = 1`），正类占 7.33 %。

**模型层尚未选定**：用几个模型、各用什么算法、拓展做什么，都还没定，见
[模型层待定事项](docs/model-selection.md)。本文只规定"东西放哪、怎么跑"。

## 每个目录放什么

| 目录 / 文件 | 放什么 | 不放什么 |
| --- | --- | --- |
| `dataset_risk/` | 课程原始 CSV（约 104 MB，随仓库提交）、`description.txt`、`var_info.csv`、说明与校验和 | 派生特征、模型文件、改过的数据 |
| `docs/` | 文档（索引见 [docs/README.md](docs/README.md)） | 代码、数据 |
| `docs/analysis/` | 每个候选模型一篇实验记录（写法见 [该目录 README](docs/analysis/README.md)） | 还没定就先建空文件 |
| `docs/agents/` | issue tracker、triage、domain 约定 | — |
| `docs/PPT/` | 汇报幻灯片与素材（可选） | — |
| `outputs/` | 运行产物：`metrics.json`、`predictions.csv`、图、`audit.json`（约定见 [outputs/README.md](outputs/README.md)） | 手改过的数字、手工整理的表 |
| `src/` | **全部代码**（仓库里唯一的代码目录） | 数据、报告、临时脚本 |
| `src/classification/` | 5 个公共模块：`data / features / experiment / reporting / runner` | 某个算法专属的东西 |
| `src/classification/experiments/<name>/` | 一个候选模型：`model.py` + `run.py` | 公共逻辑的副本 |
| `src/classification/experiments/{data,final,robustness}/` | 流程脚本（数据审计、最终评估、拓展分析） | 候选模型 |
| `src/tests/` | 公共接口测试 | 模型精度断言 |

根目录只留：`README.md`、`AGENTS.md`、`GLOSSARY.md`、`requirements.txt`、`.gitignore`。

## 数据与实验约定

- 三张表：Master（30,000 × 228，唯一带 `target`）、LogInfo（580,551 行流水）、Userupdate（372,463 行流水）。后两张要按 `Idx` 聚合成一行才能入模。CSV 为 GBK。
- **无标签测试集不能算指标**（没有 `target`）。独立测试集从 30,000 条有标签数据里分层切：
  **21,000 / 4,500 / 4,500**（违约 1,538 / 330 / 330），`seed=42`，清单在 `outputs/data/split.csv`。
- 指标统一 **Accuracy / Precision / Recall / F1（正类 = 违约）+ ROC-AUC**。
- `validation` 用来选模型、选超参、选阈值；`test` 只在 `experiments/final` 用一次。
- **0.5 不是默认阈值**：7.33 % 正类下它会把召回压到 4 %，阈值必须在验证集上选。
- 预处理参数只能从训练数据学（填补、独热、标准化都放进 Pipeline，交叉验证时在每个训练折内拟合）。

## 现状

| 已建 | 说明 |
| --- | --- |
| 目录、数据、校验和 | `dataset_risk/` |
| 公共模块 | `data / features / experiment / reporting / runner` |
| 数据审计 | `outputs/data/`（`audit.json` 里有全部实测事实） |
| 参考实现 | 逻辑回归（`experiments/logistic/`）、决策树与森林（`experiments/tree/`）、复用期中参数的 LightGBM（`experiments/boosting/`） |

| 未定 / 待做 | 说明 |
| --- | --- |
| 模型层 | 用几个模型、各用什么算法、拓展做什么，都未定 → [model-selection.md](docs/model-selection.md) |
| 单元测试 | 清单见 [`src/tests/README.md`](src/tests/README.md) |
| 两个候选的实跑 | 由负责人选定算法后再跑 |
| 最终评估、报告、PPT | 参数冻结后由 0 号统一跑 |

参考实现已经跑出的一组数字（**只作起点，不是本组结论**）：逻辑回归 Accuracy 0.9233 / F1 0.0701 / AUC 0.7006；
加 `class_weight=balanced` 后 Accuracy 0.6871 / F1 0.2204 / AUC 0.6998。

## 怎么跑

需要 Python 3.10+（实测 3.11.9），依赖见 `requirements.txt`。在仓库根目录：

```powershell
$env:PYTHONPATH = 'src'

python -m classification.experiments.data.run                 # 数据审计 + 划分清单
python -m classification.experiments.data.preprocess          # 保守时间过滤、预处理与 CSV 导出
python -m classification.experiments.logistic.run             # 参考实现：逻辑回归
python -m classification.experiments.tree.run                 # 参考实现：决策树 / 森林
python -m classification.experiments.robustness.run           # 阈值与正则网格（只用训练+验证）
python -m classification.experiments.final.run --route logistic   # 参数冻结后的测试集评估
python -m unittest discover -s src/tests -v                   # 公共接口测试（待补）
```

`--route` 后写 `experiments/` 下的目录名，换算法就换目录；`final` 按目录名动态加载，不用改公共文件。
梯度提升候选需要 `lightgbm`：装上就 `pip install -r requirements.txt`，不装就把 `<pylibs>` 目录
（存放离线 wheels）加进 `PYTHONPATH`：`$env:PYTHONPATH = "src;<pylibs>"`。

## 四人分工

| 角色 | 负责 |
| --- | --- |
| 0 号 | 仓库维护、公共模块、测试、最终评估、报告统稿（兼拓展） |
| 1 号 | 数据与特征 |
| 2 号 | 模型候选一（算法待定） |
| 3 号 | 模型候选二（算法待定） |

0 号与 4 号同一人，所以仍是四人。任务、验收标准与里程碑见 [docs/team.md](docs/team.md)。
