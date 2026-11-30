# 公共接口测试（待补）

用 `unittest`，从公共接口调用，不依赖内部辅助函数。运行：

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s src/tests -v
```

## 最少要覆盖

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
