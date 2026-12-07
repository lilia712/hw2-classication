# Classification：网贷借据违约二分类

机器学习课程项目 2。数据沿用网络数据风控期中大作业的网贷借据数据，预测一笔借据**是否违约**
（`target = 1`），正类占 7.33 %。

**当前进度**：候选一为逻辑回归（见 [分析](docs/analysis/logistic.md)），候选二为
LightGBM（见 [分析](docs/analysis/lightgbm.md)）；4 号已完成统一预处理下的数据规模与输入噪声两项拓展，见
[拓展分析](docs/analysis/robustness.md) 与 [模型层决策](docs/model-selection.md)。0 号已完成两候选在统一 1 号冻结导出上的最终测试评估（结果位于 `outputs/final/{logistic,lightgbm}/optimized/`）。

LightGBM:参数在验证集的 11 组配置中选择，阈值使用精确 F1 分数节点。
运行 `python -m classification.experiments.lightgbm.run --search`，产物保存在 `outputs/lightgbm/`。
任务见 [#2](https://github.com/lilia712/hw2-classication/issues/2)，测试集留给最终评估。
原始帧的公共事件聚合已统一为严格早于成交日，完整口径见 [文档约定](docs/README.md)。

## 每个目录放什么

| 目录 / 文件 | 放什么 | 不放什么 |
| --- | --- | --- |
| `dataset_risk/` | 课程原始 CSV（约 104 MB，随仓库提交）、`description.txt`、`var_info.csv`、说明与校验和 | 派生特征、模型文件、改过的数据 |
| `docs/` | 文档（索引见 [docs/README.md](docs/README.md)） | 代码、数据 |
| `docs/analysis/` | `data.md`（1 号）、`logistic.md`（2 号）、`lightgbm.md`（3 号）、`robustness.md`（4 号拓展）（写法见 [该目录 README](docs/analysis/README.md)） | 还没定就先建空文件 |
| `docs/agents/` | issue tracker、triage、domain 约定 | — |
| `docs/PPT/` | 汇报幻灯片与素材（可选） | — |
| `outputs/` | 运行产物：`metrics.json`、`predictions.csv`、图、`audit.json`、`processed_*.csv`（约定见 [outputs/README.md](outputs/README.md)） | 手改过的数字、手工整理的表 |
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
- LightGBM 只拟合训练导出，在 `validation` 上选参数与阈值；不在冻结导出上做训练集 CV。`test` 只在 `experiments/final` 用一次。
- **0.5 不是默认阈值**：7.33 % 正类下它会把召回压到 4 %，阈值必须在验证集上选。
- 预处理参数只能从训练数据学（填补、独热、标准化都放进 Pipeline，交叉验证时在每个训练折内拟合）。
- 候选一与候选二均读取 1 号的冻结导出 `outputs/data/processed_*.csv`（978 列 `float32`，已填补+独热、未缩放）；逻辑回归在其 Pipeline 内额外做标准化，LightGBM 仅转 CSR `float32`；最终评估通过公共 `classification.data.load_processed(..., include_test=True)` 加载测试段。
- 需要逐子集重拟合或原始特征级加噪的拓展实验（`experiments/robustness/run.py`）使用与 1 号一致的清洗、填补与编码规则，仅在当前训练子集/干净训练集上拟合预处理器。

## 现状

| 已建 | 说明 |
| --- | --- |
| 目录、数据、校验和 | `dataset_risk/` |
| 公共模块 | `data / features / experiment / reporting / runner` |
| 预处理导出 | `outputs/data/processed_*.csv`（1 号：978 列，已填补+独热、未缩放） |
| 候选一（已定） | 逻辑回归：`experiments/logistic/`，验证集 F1 0.0964 → 0.2463，AUC ≈ 0.687 |
| 候选二（已定） | LightGBM：`experiments/lightgbm/`，冻结输入、验证集选参、精确阈值与优化对照 |
| 期中参考 | `experiments/boosting/` 保留期中 LightGBM 参数复用，独立于候选二当前优化 |
| 拓展实验（已完成） | 统一 1 号预处理下的数据规模与输入噪声实验；结果位于 `outputs/robustness/`，分析见 `docs/analysis/robustness.md` |
| 最终测试（已完成） | 逻辑回归测试 F1 0.2248 / AUC 0.7057；LightGBM 测试 F1 0.2835 / AUC 0.7576（见 `outputs/final/{logistic,lightgbm}/optimized/summary.json`） |

| 未定 / 待做 | 说明 |
| --- | --- |
| 单元测试 | 清单见 [`src/tests/README.md`](src/tests/README.md) |
| 报告与 PPT 统稿 | 0 号汇总各节与最终结果 |

候选一在验证集上的结果（详见分析篇）：baseline（C=1.0，阈值 0.5）Accuracy 0.921 / F1 0.096 / AUC 0.687；
optimized（C=0.3，阈值 0.15）Accuracy 0.840 / F1 0.246 / AUC 0.687——**F1 的提升来自阈值，不是正则**。

## 怎么跑

原逻辑回归实测 Python 3.11.9，当前 LightGBM 本地实测 Python 3.13.17，依赖见 `requirements.txt`。在仓库根目录：

```powershell
$env:PYTHONPATH = 'src'

python -m classification.experiments.data.run                 # 数据审计 + 划分清单
python -m classification.experiments.data.preprocess          # 时间过滤、预处理并导出 processed_*.csv
python -m classification.experiments.logistic.run             # 候选一：逻辑回归（读导出，含选择网格）
python -m classification.experiments.lightgbm.run --search     # 候选二：验证集选参，运行后自动更新报告
python -m classification.experiments.lightgbm.run --report-only  # 只从现有 LightGBM 结果更新报告
python -m classification.experiments.robustness.run --experiment both        # 4 号：统一预处理的数据规模 + 输入噪声拓展
python -m classification.experiments.robustness.run --route lightgbm         # 候选二冻结参数的验证阈值敏感性诊断
python -m classification.experiments.final.run --route logistic --variant optimized   # 0 号：逻辑回归最终测试（冻结导出）
python -m classification.experiments.final.run --route lightgbm --variant optimized   # 0 号：LightGBM 最终测试（冻结导出）
python -m unittest discover -s src/tests -v                                  # 数据隔离与模型接口测试
```

`--route` 后写 `experiments/` 下的目录名；`final` 统一通过 `classification.data.load_processed(..., include_test=True)` 读取 1 号冻结导出，校验冻结参数与阈值，写入 `outputs/final/<route>/<variant>/`，已有结果时拒绝覆盖。
LightGBM 的 `run.py` 合并选参与报告生成；`--report-only` 不加载数据或训练，`--report <路径>` 指定分析文档位置。
候选一读的是已提交的 `outputs/data/processed_*.csv`，不跑 `preprocess` 也能直接训练；重新生成导出时先跑它（会覆盖同名文件）。
梯度提升候选需要 `lightgbm`：装上就 `pip install -r requirements.txt`，不装就把 `<pylibs>` 目录
（存放离线 wheels）加进 `PYTHONPATH`：`$env:PYTHONPATH = "src;<pylibs>"`。

## 四人分工

| 角色 | 负责 |
| --- | --- |
| 0 号 | 仓库维护、公共模块、测试、最终评估、报告统稿（兼拓展） |
| 1 号 | 数据与特征 |
| 2 号 | 模型候选一：逻辑回归（已定） |
| 3 号 | 模型候选二：LightGBM（已定） |

0 号与 4 号同一人，所以仍是四人。任务、验收标准与里程碑见 [docs/team.md](docs/team.md)。
