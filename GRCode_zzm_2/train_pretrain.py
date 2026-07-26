"""
文件名: train_pretrain.py
描述: HiGR 生成式推荐统一训练入口。

training_stage=pretrain（默认）执行 Task2 CE 预训练；
training_stage=posttrain 或 orpo 执行 item 级 ORPO 后训练。
后训练权重可由 Numerous 任务原生恢复，也可通过 pretrained_checkpoint_path
加载标准 PyTorch state_dict。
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
