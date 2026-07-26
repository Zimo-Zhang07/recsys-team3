"""
框架层 (framework)

⚠️ 该目录下的代码由教师提供，学生**不应修改**。

提供:
- config.py:        模型配置类 GRConfig
- data_pipeline.py: 数据 pipeline (build_inputs, item_id -> sid 查表注入, SID 哨兵清洗)
- train_runner.py:  训练/评估/推理逻辑封装 (GRRecallModel, CustomModel)
- metrics.py:       评估指标计算 (GRRecallCalculator)
"""

from framework.config import GRConfig

__all__ = ["GRConfig"]
