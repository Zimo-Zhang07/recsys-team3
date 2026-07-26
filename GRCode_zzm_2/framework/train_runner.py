"""
文件名: train_runner.py
描述: 训练 / 评估 / 推理逻辑封装 - 教师提供，学生不改。

对外提供:
    - GRRecallModel:  上层封装 (读 numerous config -> 构造 GRConfig -> 调 HiGRModel -> 算 metric)
    - CustomModel:    对接无量 NumerousModel (build_inputs / add_metric / optimizer)
"""

import logging
import os
from typing import Dict, List, Any

import numerous
import numpy as np
import torch
import torch.nn as nn
from numerous.train import Inputs
from numerous.train.model import NumerousModel
from numerous.utils.config import get_custom_option

from framework.config import GRConfig
from framework.metrics import GRRecallCalculator
from framework.data_pipeline import (
    build_inputs,
    load_item_id_to_sid,
    inject_sid_from_item_id,
    sanitize_invalid_items,
)
from model import HiGRModel  # 学生实现的 HiGRModel

logger = logging.getLogger(__name__)


class GRRecallModel(nn.Module):
    """HiGR 生成式推荐模型训练封装 (方案 A: 移除序列侧 SID)。"""

    def __init__(self):
        super().__init__()

        # ---------- 从 numerous config 读取超参 ----------
        self.eval_mode = int(get_custom_option("eval_mode", 0))
        self.training_stage = str(get_custom_option("training_stage", "pretrain")).strip().lower()
        if self.training_stage not in ("pretrain", "posttrain", "orpo"):
            raise ValueError(
                f"training_stage 只支持 pretrain/posttrain/orpo，当前为 {self.training_stage!r}"
            )
        self.posttrain_enabled = self.training_stage in ("posttrain", "orpo")
        self.pretrained_checkpoint_path = str(
            get_custom_option("pretrained_checkpoint_path", "")
        ).strip()

        # 后训练默认参数对应难度受控的 in-batch semi-hard negative 方案。
        self.orpo_alpha = float(get_custom_option("orpo_alpha", 0.1))
        self.orpo_alpha_warmup_steps = int(get_custom_option("orpo_alpha_warmup_steps", 1000))
        self.orpo_candidate_num = int(get_custom_option("orpo_candidate_num", 8))
        self.orpo_same_prefix_num = int(get_custom_option("orpo_same_prefix_num", 4))
        self.orpo_candidate_chunk_size = int(get_custom_option("orpo_candidate_chunk_size", 2))
        self.orpo_semi_hard_ratio = float(get_custom_option("orpo_semi_hard_ratio", 0.8))
        self.orpo_min_margin = float(get_custom_option("orpo_min_margin", -0.5))
        self.orpo_max_margin = float(get_custom_option("orpo_max_margin", 2.0))
        self.orpo_target_margin = float(get_custom_option("orpo_target_margin", 0.5))
        self.orpo_probability_epsilon = float(get_custom_option("orpo_probability_epsilon", 1e-6))
        self.orpo_log_odds_clip = float(get_custom_option("orpo_log_odds_clip", 20.0))
        if self.orpo_min_margin > self.orpo_max_margin:
            raise ValueError("orpo_min_margin 不能大于 orpo_max_margin")

        codebook_size_str = str(get_custom_option("codebook_size", "256,256,256"))
        self.codebook_size = [int(x.strip()) for x in codebook_size_str.split(",")]
        self.n_layers = int(get_custom_option("n_layers", 3))
        self.codebook_embeddings_dim = int(get_custom_option("codebook_embeddings_dim", 128))
        self.codebook_embeddings_path = str(
            get_custom_option("codebook_embeddings_path", "data/codebook_emb/sjnovel_256x128x4_sid_emb.npy"))
        self.embeddings_dim = int(get_custom_option("embeddings_dim", 64))
        self.max_seq_items = int(get_custom_option("max_seq_items", 20))
        default_dropout = 0.0 if self.posttrain_enabled else 0.1
        self.encoder_params = {
            "attention_dim": int(get_custom_option("encoder.attention_dim", 512)),
            "num_heads":     int(get_custom_option("encoder.num_heads", 8)),
            "num_layers":    int(get_custom_option("encoder.num_layers", 6)),
            "dropout":       float(get_custom_option("encoder.dropout", default_dropout))
        }
        self.decoder_params = {
            "attention_dim": int(get_custom_option("decoder.attention_dim", 512)),
            "num_heads":     int(get_custom_option("decoder.num_heads", 8)),
            "num_layers":    int(get_custom_option("decoder.num_layers", 6)),
            "dropout":       float(get_custom_option("decoder.dropout", default_dropout))
        }
        self.temperature = float(get_custom_option("temperature", 0.8))
        candidate_top_k_str = str(get_custom_option("candidate_top_k", "128,128,128"))
        self.candidate_top_k = [int(x.strip()) for x in candidate_top_k_str.split(",")]
        self.candidate_sampling_by_prob = bool(int(get_custom_option("candidate_sampling_by_prob", 0)))
        top_k_str = str(get_custom_option("top_k", "32,32,100"))
        self.top_k = [int(x.strip()) for x in top_k_str.split(",")]

        # item_id -> sid 映射表路径 (每行格式: <item_id>,<sid_layer_0>-<sid_layer_1>-...-<sid_layer_{n-1}>)
        self.item_id_to_sid_path = str(get_custom_option(
            "item_id_to_sid_path",
            "data/codebook_emb/qb_novel_256x3_sid.txt"
        ))

        self.gr_config = GRConfig(
            codebook_size=self.codebook_size,
            n_layers=self.n_layers,
            codebook_embeddings_dim=self.codebook_embeddings_dim,
            codebook_embeddings_path=self.codebook_embeddings_path,
            embeddings_dim=self.embeddings_dim,
            max_seq_items=self.max_seq_items,
            encoder_params=self.encoder_params,
            decoder_params=self.decoder_params,
            temperature=self.temperature,
            candidate_top_k=self.candidate_top_k,
            candidate_sampling_by_prob=self.candidate_sampling_by_prob,
            top_k=self.top_k,
            posttrain_enabled=self.posttrain_enabled,
            orpo_alpha=self.orpo_alpha,
            orpo_alpha_warmup_steps=self.orpo_alpha_warmup_steps,
            orpo_candidate_num=self.orpo_candidate_num,
            orpo_same_prefix_num=self.orpo_same_prefix_num,
            orpo_candidate_chunk_size=self.orpo_candidate_chunk_size,
            orpo_semi_hard_ratio=self.orpo_semi_hard_ratio,
            orpo_min_margin=self.orpo_min_margin,
            orpo_max_margin=self.orpo_max_margin,
            orpo_target_margin=self.orpo_target_margin,
            orpo_probability_epsilon=self.orpo_probability_epsilon,
            orpo_log_odds_clip=self.orpo_log_odds_clip,
        )
        logger.info("GR config is: {}".format(self.gr_config.to_dict()))

        if self.posttrain_enabled and not self.pretrained_checkpoint_path:
            logger.warning(
                "Post-training is enabled without pretrained_checkpoint_path; "
                "ensure the Numerous task is configured to restore the Task2 checkpoint."
            )
        self._init_model()

    def _init_model(self):
        # 学生实现的 HiGRModel
        self.model = HiGRModel(self.gr_config)
        if self.posttrain_enabled and self.pretrained_checkpoint_path:
            self._load_pretrained_checkpoint(self.pretrained_checkpoint_path)

        # item_id -> sid (n_layers 层) 映射表
        self.item_id_to_sid: Dict[str, List[int]] = load_item_id_to_sid(
            self.item_id_to_sid_path, self.n_layers
        )

    def _load_pretrained_checkpoint(self, path: str) -> None:
        """加载标准 PyTorch state_dict；Numerous 平台原生恢复则无需设置该参数。"""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"pretrained_checkpoint_path 不存在或不是文件: {path}")

        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    state_dict = value
                    break
        if not isinstance(state_dict, dict):
            raise TypeError(f"checkpoint 中未找到 state_dict: {path}")

        model_keys = set(self.model.state_dict().keys())
        normalized_state = {}
        prefixes = ("module.", "_orig_mod.", "model.")
        for key, value in state_dict.items():
            normalized_key = key
            stripped = True
            while stripped:
                stripped = False
                for prefix in prefixes:
                    if normalized_key.startswith(prefix):
                        normalized_key = normalized_key[len(prefix):]
                        stripped = True
            if normalized_key in model_keys:
                normalized_state[normalized_key] = value

        if not normalized_state:
            raise RuntimeError(f"checkpoint 与 HiGRModel 没有可匹配的参数: {path}")
        missing_keys, unexpected_keys = self.model.load_state_dict(
            normalized_state, strict=False
        )
        if missing_keys:
            raise RuntimeError(
                f"checkpoint 未覆盖完整 HiGRModel，缺少参数: {missing_keys[:20]}"
            )
        logger.info(
            "Loaded pretrained HiGRModel from %s, tensors=%d, unexpected=%d",
            path,
            len(normalized_state),
            len(unexpected_keys),
        )

    def _get_metric_keys(self, ks: List[int]) -> List[str]:
        return [f"exact_sem_hit@{k}" for k in ks]

    def _train(self, inputs: dict):
        output = self.model(inputs)

        outputs = {
            "generation_loss": output.generation_loss,
            "preference_loss": output.preference_loss,
            "valid_negative_rate": output.valid_negative_rate,
            "preference_margin": output.preference_margin,
            "orpo_alpha": output.orpo_alpha,
            "total_loss": output.total_loss,
        }
        print(
            f"total_loss: {output.total_loss}, generation_loss: {output.generation_loss}, "
            f"preference_loss: {output.preference_loss}, "
            f"valid_negative_rate: {output.valid_negative_rate}"
        )

        target_sids = output.sparse_ids
        recom_logits = output.sparse_logits
        device = target_sids.device

        # 排除被过滤样本 (n_layers 层全 0) 后再算 metric
        keep_mask = ~(target_sids == 0).all(dim=1)
        target_sids_valid = target_sids[keep_mask]
        recom_logits_valid = [logit[keep_mask] for logit in recom_logits]

        ks = [1, 5, 10, 20, 50, 100]
        recall_calculator = GRRecallCalculator(ks=ks)
        recall_calculator.reset()
        if target_sids_valid.shape[0] > 0:
            recall_calculator.accumulate_token_hit(target_sids_valid, recom_logits_valid)
        metrics = recall_calculator.reduce()
        if not metrics:
            metrics = {key: 0.0 for key in self._get_metric_keys(ks)}
        print("metrics:{}".format(metrics))

        keys_to_extract = self._get_metric_keys(ks)
        for key in keys_to_extract:
            outputs[key] = torch.tensor(metrics[key], dtype=torch.float32, device=device)

        return outputs

    def _generate(self, inputs: dict):
        generate_sids, generate_sid_scores, generate_sid_codebook_embs = self.model.generate_recommendations(inputs)
        # generate_recommendations 内部已完成 -1 偏移回退, 返回值已是原始域 [0, codebook_size-1], 此处不再重复减 1
        generate_sids = generate_sids.float()
        outputs = {
            "generate_sid": generate_sids,
            "generate_sid_codebook_embs": generate_sid_codebook_embs,
        }
        return outputs

    def _eval(self, inputs: dict):
        device = inputs["item_sid_0_vals"].device
        generate_sids, generate_sid_scores, generate_sid_codebook_embs = self.model.generate_recommendations(inputs)

        target_sids_list = [inputs["item_sid_{}_vals".format(i)] for i in range(self.gr_config.n_layers)]
        target_sids_stacked = torch.stack(target_sids_list, dim=1)
        target_sids_transposed = target_sids_stacked.permute(0, 2, 1)
        batch_size, item_len, n_layers = target_sids_transposed.shape
        target_sids = target_sids_transposed.reshape(batch_size, item_len * n_layers).long()

        keep_mask = ~(target_sids == 0).all(dim=1)
        target_sids_valid = target_sids[keep_mask]
        generate_sids_valid = generate_sids[keep_mask]
        # target_sids 取自 sanitize_invalid_items 处理后的 offset 域 [1, codebook_size]
        # generate_sids 是 generate_recommendations 回退后的原始域 [0, codebook_size-1]
        # 需在 padding mask (基于 offset 域的 0) 计算完成后, 再将 target_sids_valid 转换到原始域, 与 generate_sids_valid 对齐
        target_sids_valid = target_sids_valid - 1

        ks = [1, 5, 10, 20, 50, 100]
        recall_calculator = GRRecallCalculator(ks=ks)
        recall_calculator.reset()
        if target_sids_valid.shape[0] > 0:
            recall_calculator.accumulate(target_sids_valid, generate_sids_valid)
        metrics = recall_calculator.reduce()
        if not metrics:
            metrics = {key: 0.0 for key in self._get_metric_keys(ks)}

        keys_to_extract = self._get_metric_keys(ks)
        result = {key: torch.tensor(metrics[key], dtype=torch.float32, device=device) for key in keys_to_extract}
        return result

    def forward(self, inputs: dict):
        if not torch.compiler.is_compiling():
            # 1. 从 item_id 现查 target SID, 覆盖 inputs["item_sid_{i}_vals"]
            inputs = inject_sid_from_item_id(inputs, self.item_id_to_sid, self.n_layers)
            # 2. SID 哨兵清洗 + 索引 +1 偏移 (学生的 HiGRModel 收到的 target SID 已经干净)
            sanitize_invalid_items(inputs, "item_sid_", self.n_layers, self.codebook_size)

        if self.training:
            print("------- [Train Mode] -------")
            return self._train(inputs)
        else:
            if self.eval_mode == 1:
                print("------- [Offline Predict Mode] -------")
                return self._eval(inputs)
            else:
                print("------- [Online Predict Mode] -------")
                return self._generate(inputs)

    def compute_loss_and_metrics(self, labels: Dict[str, torch.Tensor], model_outputs: Any,
                                 sample_weights) -> tuple[torch.Tensor, dict]:
        if self.training:
            generation_loss = model_outputs["generation_loss"]
            total_loss = model_outputs["total_loss"]
            ks = [1, 5, 10, 20, 50, 100]
            keys_to_extract = self._get_metric_keys(ks)
            metrics = {key: model_outputs[key] for key in keys_to_extract}
            metrics.update({
                "generation_loss": generation_loss,
                "preference_loss": model_outputs["preference_loss"],
                "valid_negative_rate": model_outputs["valid_negative_rate"],
                "preference_margin": model_outputs["preference_margin"],
                "orpo_alpha": model_outputs["orpo_alpha"],
                "total_loss": total_loss,
            })
            return total_loss, metrics
        else:
            ks = [1, 5, 10, 20, 50, 100]
            keys_to_extract = self._get_metric_keys(ks)
            print(f"keys_to_extract: {keys_to_extract}")
            metrics = {key: model_outputs[key] for key in keys_to_extract}
            return 0, metrics


class CustomModel(NumerousModel):
    """对接无量框架 - build_inputs / add_metric / optimizer / etc."""

    def __init__(self, model: nn.Module):
        default_learning_rate = 1e-5 if model.posttrain_enabled else 1e-4
        default_weight_decay = 1e-4 if model.posttrain_enabled else 0.0
        self.emb_learning_rate = float(
            get_custom_option("emb_learning_rate", default_learning_rate)
        )
        self.dense_learning_rate = float(
            get_custom_option("dense_learning_rate", default_learning_rate)
        )
        self.dense_weight_decay = float(
            get_custom_option("dense_weight_decay", default_weight_decay)
        )

        # 从 model 直接读取字段, 保证与 GRRecallModel 的取值一致 (单一数据源)
        self.embeddings_dim = model.embeddings_dim
        self.max_seq_items  = model.max_seq_items

        super().__init__(model)

        self.add_metric("generation_loss", numerous.metrics.Mean(name="generation_loss"))
        self.add_metric("preference_loss", numerous.metrics.Mean(name="preference_loss"))
        self.add_metric("valid_negative_rate", numerous.metrics.Mean(name="valid_negative_rate"))
        self.add_metric("preference_margin", numerous.metrics.Mean(name="preference_margin"))
        self.add_metric("orpo_alpha", numerous.metrics.Mean(name="orpo_alpha"))
        self.add_metric("total_loss", numerous.metrics.Mean(name="total_loss"))

        self._add_recall_metrics()

    def _add_recall_metrics(self):
        ks = [1, 5, 10, 20, 50, 100]
        metric_names = [f"exact_sem_hit@{k}" for k in ks]
        for name in metric_names:
            self.add_metric(name, numerous.metrics.Mean(name=name))

    def get_dense_optimizer(self):
        return numerous.optimizers.Adam(
            learning_rate=self.dense_learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8,
            weight_decay=self.dense_weight_decay,
        )

    def build_inputs(self) -> Inputs:
        return build_inputs(
            embeddings_dim=self.embeddings_dim,
            max_seq_items=self.max_seq_items,
            emb_learning_rate=self.emb_learning_rate,
        )
