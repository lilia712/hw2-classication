# 候选二：LightGBM

## 方法

本组采用 LightGBM 作为第二种分类方法，与逻辑回归进行对照。逻辑回归用全局线性关系描述违约风险，
LightGBM 通过逐轮叠加树学习非线性和特征之间的交互。主要调整树数、叶子数、最小叶样本、
正则化和类别权重，并在验证集上确定分类阈值。实验使用 CPU 4 线程，随机种子为 42。

两种模型均使用 1 号提供的预处理导出。LightGBM 只将矩阵转换为 CSR float32。

参考：[LightGBM 调参说明](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html)。

## 设置

输入为 outputs/data/processed_train.csv 和 processed_validation.csv，共 978 列。
训练集 21,000 条、验证集 4,500 条，沿用 seed=42 的划分；载入时核对 split.csv 的 ID、顺序和标签。
数值解析方式与逻辑回归一致，读取后统一转换为 float32，并记录输入文件校验和。

数据已经由团队预处理：删除两列高缺失字段，事件计数缺失填 0，类别缺失记为独立类别，
随后完成训练集拟合的缺失处理和独热编码。

参数只在训练集拟合，在验证集比较。基线加十组有限配置按验证 F1 选择，平分时依次比较 AUC、Recall。
阈值遍历验证分数对应的 PR 节点，选择 F1 最大值；平分时优先召回率更高的阈值。
冻结导出的预处理器已经拟合整份训练数据，因此本轮不使用该导出做内部交叉验证。

baseline 使用初始参数和 0.5 阈值；threshold_only 复用基线预测，只调整阈值；
optimized 使用选定参数和阈值。测试集留给最终评估，LightGBM 开发入口不读取测试或无标签导出。

```powershell
$env:PYTHONPATH = 'src'
python -m classification.experiments.lightgbm.run --search
```

运行后自动更新本文；只更新报告可加 --report-only。

不加 --search 可复现已保存的选择结果。完整设置和搜索记录分别在 protocol.json、selection_grid.json；
运行后可生成模型文件 optimized/model.joblib，仓库保留源码与可复核的指标、预测和图表。

## 结果

下表读取各变体 metrics.json 和 timing.json，均为验证集指标。耗时为本轮复跑的训练拟合时间。

| 变体 | 阈值 | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | 拟合秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.50000000 | 0.9256 | 0.3077 | 0.0121 | 0.0233 | 0.7361 | 0.1942 | 3.3 |
| threshold_only | 0.12001883 | 0.8500 | 0.2111 | 0.3818 | 0.2718 | 0.7361 | 0.1942 | 复用基线 |
| optimized | 0.25186206 | 0.8264 | 0.2164 | 0.5212 | 0.3058 | 0.7489 | 0.2355 | 7.5 |

选定的主要参数：

| 参数 | 取值 |
| --- | --- |
| n_estimators | 600 |
| learning_rate | 0.03 |
| num_leaves | 15 |
| max_depth | 5 |
| min_child_samples | 100 |
| reg_lambda | 5.0 |
| class_weight | None |
| scale_pos_weight | 3.0 |

AP 为 average_precision_score；它与梯形积分得到的 PR-AUC 定义不同。

图表：[指标对照](../../outputs/lightgbm/comparison.png)、[ROC/PR](../../outputs/lightgbm/ranking_curves.png)、
[阈值曲线](../../outputs/lightgbm/thresholds.png)、[混淆矩阵](../../outputs/lightgbm/optimized/confusion.png)。

## 讨论

仅调整基线阈值后，F1 从 0.0233 提高到 0.2718，AUC 保持 0.7361。这部分变化来自决策阈值。
选定参数后，验证 F1 为 0.3058，AUC 为 0.7489，Recall 为 0.5212。参数与阈值都参与了选择，不能把全部提升归因于参数调整。
本轮 LightGBM 沿用团队冻结的特征与划分。跨模型比较时需同时说明各自的阈值选择策略。
验证集同时用于选参数、选阈值和报告结果，数值可能偏乐观。独立测试集尚未评估
