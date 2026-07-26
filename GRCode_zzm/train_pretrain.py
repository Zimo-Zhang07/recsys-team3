"""
文件名: train_pretrain.py
描述: HiGR 生成式推荐预训练脚本入口 - 教师提供，学生不改.

学生任务: 请在 model/gr_model.py 中实现 HiGRModel.
详细任务说明见 model/README.md.
"""

import logging
import numerous
import torch
from numerous.train.model import CreateNumerousRunner
from numerous.train.runner_config import RunnerConfig
from numerous.utils.config import get_custom_option

from framework.train_runner import GRRecallModel, CustomModel


is_eval = get_custom_option("mode") != "train"
torch.backends.mha.set_fastpath_enabled(is_eval)
torch.set_printoptions(precision=4)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)


if __name__ == "__main__":
    gr_recall_model = GRRecallModel()
    numerous.cluster.start(numerous.cluster.get_cluster_config(run_mode=numerous.cluster.RunMode.CLUSTER))

    config = RunnerConfig()
    config.run_mode_config.run_mode = "torch_ddp"
    runner = CreateNumerousRunner(CustomModel(gr_recall_model), config)
    print("-------> call run model")
    runner.run()
    print("-------> run model end")
    numerous.cluster.stop()
