# 数据预处理结果说明

原始数据位于项目的 dataset_risk，未修改。生成结果位于 outputs/data，运行命令为 `python -m classification.experiments.data.preprocess`（先设置 `PYTHONPATH=src`）。

- processed_train.csv、processed_validation.csv、processed_test.csv：有标签数据按 70% / 15% / 15% 分层划分的处理结果；Idx 用于关联，target 是标签，二者均不作为特征。
- processed_unlabelled.csv：原始无标签测试集，列结构与训练特征一致。
- feature_statistics.csv：聚合后、填补和编码前的各字段统计；split.csv：每笔训练样本的划分；两张 PNG 分别显示类别分布和缺失率。
- preprocessing_metadata.json：样本数、时间过滤和处理参数；preprocessor.joblib：在训练部分拟合的转换器。预处理脚本位于 `src/classification/experiments/data/preprocess.py`，需要安装项目依赖。转换前类别列需按脚本先转为字符串并将缺失填为 `__MISSING__`。

行为记录只使用成交日期之前的数据，成交当天记录因缺少时刻而排除；相同行为记录保留。行为次数等计数缺失填 0，其余数值缺失用训练集的中位数填充并添加缺失指示；类别缺失作为独立类别，训练集中低于 50 次的类别合并，未见类别按编码器处理。删除 WeblogInfo_1 和 WeblogInfo_3 两个高缺失特征。原始日期和 Idx 不作为模型输入。

导出未标准化，适合树模型；逻辑回归等模型应在训练集或交叉验证的每一训练折内拟合标准化器。导出未重采样，类别权重或重采样应在模型训练时处理。预先导出的数据不能直接用于严格交叉验证：每折应重新拟合填补和编码。

项目已有模型仍使用其原有的共享预处理代码，并不会自动读取此处 CSV，也尚未同步成交当天过滤策略。项目目录中原有 audit.json 是旧流程的历史结果，与本次行为特征不一致；本次应以 preprocessing_metadata.json 为准。
