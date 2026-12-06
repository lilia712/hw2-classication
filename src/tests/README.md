# 公共接口测试

用 `unittest`，从公共接口调用，不依赖内部辅助函数。运行：

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s src/tests -v
```

## 公共导出与模型回归测试

`test_lightgbm.py` 使用合成数据覆盖：

- 登录与资料修改聚合只使用成交时间之前的有效事件，排除同日、未来及无效日期。
- 全部事件不可观测时保留聚合列名；左连接保留 Master 行数、顺序，且不修改输入。
- 填补中位数与独热类别只从训练数据学习；验证集新类别与极端值不改变拟合参数。
- 上述原始特征测试保留公共层回归覆盖；LightGBM 当前消费团队冻结的 processed 导出，
  模型只做 CSR/float32 存储转换，不重新拟合填补、编码或缩放。
- LightGBM 两个变体为全新、未拟合的同算法 Pipeline；原始列元信息及错误变体报错。
- LightGBM 运行入口使用 `classification.data.load_processed`，默认只打开合成训练、验证和划分清单，
  不读取测试或无标签导出；显式 `include_test=True` 才加载合成测试段，核对各段的 float32 特征、ID 和标签。
- LightGBM 的 `--report-only` 入口只调用报告生成，不加载数据或构建训练模型。
- 加载器拒绝缺列、特征列顺序变化、非有限或非数值特征、非二元标签、ID 重复或跨段重叠，
  并拒绝导出 ID/顺序/标签与冻结清单不一致。
- 用替身模型和禁止访问测试段的划分对象验证：参数搜索逐配置拟合完整训练段，
  只在完整验证段打分，每个配置使用全新模型；冻结导出不用于训练集内部交叉验证。
- 阈值选择遍历实际预测分数，确定性地获得最大 F1；同 F1 优先召回，非法概率和单类别输入报错。
- 最终入口仅为 LightGBM 解析公共 processed 加载器与 `best_f1_threshold_exact` 精确阈值策略；
  加载器解析测试用替身检查显式 `include_test=True`，不读取真实测试数据。其他候选保留原阈值网格。
- 临界阈值附近的预测分数以全精度写出，CSV 回读后重新判定仍与保存的预测类别一致。
- 公共 `run_route → save_predictions` 路径也用替身模型和精确选出的临界阈值验证完整往返：
  CSV 以 `float_precision="round_trip"` 回读后的类别、指标与原始运行结果一致。
  此测试只允许访问合成训练段和验证段，不调用真实测试集。

运行 LightGBM 测试需要安装其依赖 `lightgbm`。测试不读取课程数据，不训练真实模型，
不对性能数字或选中的参数作断言。

## 最终入口集成测试

`test_final.py` 在临时工作目录中使用合成划分和替身模型检查：

- LightGBM 默认结果写入 `outputs/final/lightgbm/`；其他候选的输出根目录规则不变。
- LightGBM 只用合成训练段拟合后打分验证段，随后用训练与验证段重拟合并打分合成测试段一次。
- 验证集选定阈值同步到预测 CSV、指标 JSON 和最终摘要，重新计算类别与指标保持一致。
- LightGBM 路径已存在 `summary.json` 或 `test/metrics.json` 时，在加载数据或构建模型之前拒绝覆盖。

这些测试不使用课程数据，不拟合真实模型，不生成仓库内的最终评估产物。

## 拓展入口回归测试

`test_robustness.py` 只为新增的 LightGBM 分支使用合成 processed 划分及替身模型检查：

- 通过 `--processed-dir` 和公共加载器读取开发数据；只访问训练和验证段，禁止访问测试段。
- 用 `columns=None, variant="optimized"` 构建冻结参数模型，恰好训练一次、验证打分一次。
- 输出写入 `lightgbm/` 子目录；摘要中的参数与输入来源正确，选定阈值、预测 CSV、指标和阈值曲线一致。

测试产物仅位于临时目录，不运行真实拓展实验或课程测试集。

## 公共层后续覆盖清单

| 层 | 测试 | 断言 |
| --- | --- | --- |
| 数据 | 读主表 | 特征表不含 `Idx`/`target`；`target` 只含 0/1；重复 `Idx` 报错 |
| 数据 | 读流水表 | `Listinginfo1` / `ListingInfo1` 两种写法都能读到；缺列报错 |
| 数据 | 列类型 | `ListingInfo` 归入日期；声明 Numerical 但解析成 object 的列进类别并记入 `mismatches` |
| 数据 | 划分 | 三段互斥、并集覆盖全部行、违约率接近；同 seed 可复现；比例和 ≥1 报错 |
| 特征 | 聚合 | 已知几条流水 → 事件数、近 7 天次数、最近一次距成交日天数正确；窗口无记录时为 0 |
| 特征 | 预处理 | 训练折拟合后，验证折含训练集未见类别也能 `transform`，列数固定 |
| 指标 | 已知混淆矩阵 | tn/fp/fn/tp 精确比对 accuracy / precision / recall / f1 |
| 指标 | 错误输入 | 单类别、分数越界、长度不一致都报错 |
| 产物 | 写预测 | CSV 四列齐全，`y_pred == (score >= threshold)` |

## 写法

- 合成 CSV 必须用 `encoding="gbk"` 写出，否则读不了。
- 用 `tempfile.TemporaryDirectory()` 隔离产物，不要往仓库里写测试文件。
- 替身模型只需 `fit/predict_proba`，不要用真实模型冒充验收。
