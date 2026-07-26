"""
文件名: gr_model.py
作者: <请填写你的姓名>
描述: ⭐ 学生任务 - 实现 HiGR 生成式推荐模型.

请阅读 README.md 了解:
    - 输入契约 (inputs 字典包含哪些字段, 每个字段的 shape / dtype / 语义)
    - 输出契约 (HiGROutput 每个字段 / generate_recommendations 返回值)
    - 提供的辅助模块 (GRSemIdEmbedder / GRUserEmbedder / GRConfig)
    - 自定义 Config 说明 (config 字段分组: 框架强依赖 / 数据侧强关联 / 参考实现专用)

Config 字段使用提示:
    - config.n_layers        [框架强依赖]  必须使用此值
    - config.codebook_size   [数据侧强关联] 必须使用此值 (与数据 pipeline 保持一致)
    - config.embeddings_dim  [数据侧强关联] 必须使用此值
    - config.max_seq_items   [数据侧强关联] 必须使用此值
    - 其他字段 (encoder / decoder / temperature / candidate_top_k / top_k / ...)
      均为参考实现专用, 学生可自由无视或复用, 详见 README.md "自定义 Config" 章节

实现指南:
    1. HiGRModel 是一个 Encoder-Decoder 架构:
       - Encoder: 编码用户静态画像 + 用户行为序列
       - Decoder: 自回归解码 target SID (n_layers 层)
    2. Encoder 侧只用 side feature (不用 SID)
    3. Decoder 侧对每层 SID 做 CE loss (ignore_index=0 屏蔽 padding)
    4. 推理时用 beam search 每层生成 top_k 候选
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from framework.config import GRConfig
from model.embedding import GRSemIdEmbedder


class HiGROutput(NamedTuple):
    """HiGR 模型输出.

    Fields:
        sparse_ids:      [B, n_layers]  target SID (供 metric 用)
        sparse_logits:   List of [B, codebook_size[i]+1] 每层 SID 的预测 logits
        generation_loss: 标量 tensor, 训练损失 (逐层加权 CE 之均值)
        total_loss:      标量 tensor, 总损失 (通常 = generation_loss)
    """
    sparse_ids: Tensor
    sparse_logits: List[Tensor]
    generation_loss: Optional[Tensor] = None
    total_loss: Optional[Tensor] = None


class HiGRModel(nn.Module):
    """HiGR 生成式推荐模型 - Encoder-Decoder 架构 (方案 A: 移除序列侧 SID).

    ⭐ 请实现下面三个方法.
    """

    STATIC_FEATURES = (
        "uid", "tag", "category", "shelf_tag", "shelf_category",
        "age", "gender", "education", "city_level", "login_city",
    )
    SEQUENCE_FEATURES = (
        "sequence_item_category", "sequence_item_pos", "sequence_item_dur",
        "sequence_item_active_day", "sequence_item_channelid",
        "sequence_item_readprogress",
    )

    def __init__(self, config: GRConfig):
        super().__init__()
        self.config = config
        self.n_layers = config.n_layers
        self.codebook_size = list(config.codebook_size)
        self.temperature = config.temperature

        self._validate_config()

        encoder_dim = config.encoder.attention_dim
        decoder_dim = config.decoder.attention_dim
        input_dim = config.embeddings_dim

        self.user_projection = nn.Sequential(
            nn.Linear(len(self.STATIC_FEATURES) * input_dim, encoder_dim),
            nn.GELU(),
            nn.LayerNorm(encoder_dim),
        )
        self.sequence_projection = nn.Sequential(
            nn.Linear(len(self.SEQUENCE_FEATURES) * input_dim, encoder_dim),
            nn.GELU(),
            nn.LayerNorm(encoder_dim),
        )
        self.encoder_positions = nn.Embedding(config.max_seq_items + 1, encoder_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=encoder_dim,
            nhead=config.encoder.num_heads,
            dim_feedforward=encoder_dim * 4,
            dropout=config.encoder.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.encoder.num_layers,
            norm=nn.LayerNorm(encoder_dim),
        )
        self.memory_projection = (
            nn.Identity() if encoder_dim == decoder_dim
            else nn.Linear(encoder_dim, decoder_dim)
        )

        self.sid_embedder = GRSemIdEmbedder(
            num_embeddings=self.codebook_size,
            sem_ids_dim=self.n_layers,
            embeddings_dim=decoder_dim,
        )
        self.bos_token = nn.Parameter(torch.empty(1, 1, decoder_dim))
        self.decoder_positions = nn.Embedding(self.n_layers, decoder_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim,
            nhead=config.decoder.num_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=config.decoder.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.decoder.num_layers,
            norm=nn.LayerNorm(decoder_dim),
        )
        self.output_heads = nn.ModuleList([
            nn.Linear(decoder_dim, size + 1) for size in self.codebook_size
        ])
        nn.init.normal_(self.bos_token, mean=0.0, std=decoder_dim ** -0.5)

    def _validate_config(self) -> None:
        if self.n_layers <= 0:
            raise ValueError("config.n_layers 必须大于 0")
        if len(self.codebook_size) != self.n_layers:
            raise ValueError("config.codebook_size 长度必须等于 config.n_layers")
        if len(self.config.candidate_top_k) != self.n_layers:
            raise ValueError("config.candidate_top_k 长度必须等于 config.n_layers")
        if len(self.config.top_k) != self.n_layers:
            raise ValueError("config.top_k 长度必须等于 config.n_layers")
        if self.temperature <= 0:
            raise ValueError("config.temperature 必须大于 0")
        if self.config.encoder.attention_dim % self.config.encoder.num_heads != 0:
            raise ValueError("encoder.attention_dim 必须能被 encoder.num_heads 整除")
        if self.config.decoder.attention_dim % self.config.decoder.num_heads != 0:
            raise ValueError("decoder.attention_dim 必须能被 decoder.num_heads 整除")
        if any(size <= 0 for size in self.codebook_size):
            raise ValueError("每层 codebook_size 必须大于 0")
        if any(k <= 0 for k in self.config.candidate_top_k):
            raise ValueError("每层 candidate_top_k 必须大于 0")
        if any(k <= 0 for k in self.config.top_k):
            raise ValueError("每层 top_k 必须大于 0")

    def _reshape_sequence_feature(self, value: Tensor) -> Tensor:
        if value.ndim == 3:
            if value.shape[1] != self.config.max_seq_items:
                raise ValueError("序列特征长度与 config.max_seq_items 不一致")
            return value
        if value.ndim != 2:
            raise ValueError("序列特征必须是 [B, S*D] 或 [B, S, D]")
        expected_dim = self.config.max_seq_items * self.config.embeddings_dim
        if value.shape[1] != expected_dim:
            raise ValueError(
                f"序列特征末维应为 {expected_dim}，实际为 {value.shape[1]}"
            )
        return value.reshape(
            value.shape[0], self.config.max_seq_items, self.config.embeddings_dim
        )

    def _encode(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        missing = [
            name for name in self.STATIC_FEATURES + self.SEQUENCE_FEATURES
            if name not in inputs
        ]
        if missing:
            raise KeyError(f"缺少 encoder 输入字段: {missing}")

        user_features = torch.cat(
            [inputs[name].reshape(inputs[name].shape[0], -1) for name in self.STATIC_FEATURES],
            dim=-1,
        )
        user_token = self.user_projection(user_features).unsqueeze(1)

        sequence_features = [
            self._reshape_sequence_feature(inputs[name])
            for name in self.SEQUENCE_FEATURES
        ]
        sequence_concat = torch.cat(sequence_features, dim=-1)
        sequence_tokens = self.sequence_projection(sequence_concat)

        encoder_tokens = torch.cat((user_token, sequence_tokens), dim=1)
        positions = torch.arange(
            encoder_tokens.shape[1], device=encoder_tokens.device
        ).unsqueeze(0)
        encoder_tokens = encoder_tokens + self.encoder_positions(positions)

        sequence_padding = (sequence_concat == 0).all(dim=-1)
        user_padding = torch.zeros(
            (sequence_padding.shape[0], 1),
            dtype=torch.bool,
            device=sequence_padding.device,
        )
        memory_padding_mask = torch.cat((user_padding, sequence_padding), dim=1)
        memory = self.encoder(
            encoder_tokens,
            src_key_padding_mask=memory_padding_mask,
        )
        return self.memory_projection(memory), memory_padding_mask

    def _build_decoder_inputs(self, previous_sids: Tensor) -> Tuple[Tensor, Tensor]:
        batch_size, previous_layers = previous_sids.shape
        tokens = [self.bos_token.expand(batch_size, -1, -1)]
        for layer_idx in range(previous_layers):
            tokens.append(
                self.sid_embedder.embed_with_layer(
                    previous_sids[:, layer_idx], layer_idx
                ).unsqueeze(1)
            )
        decoder_inputs = torch.cat(tokens, dim=1)
        positions = torch.arange(
            decoder_inputs.shape[1], device=decoder_inputs.device
        ).unsqueeze(0)
        decoder_inputs = decoder_inputs + self.decoder_positions(positions)

        bos_padding = torch.zeros(
            (batch_size, 1), dtype=torch.bool, device=previous_sids.device
        )
        target_padding_mask = torch.cat((bos_padding, previous_sids.eq(0)), dim=1)
        return decoder_inputs, target_padding_mask

    def _decode(
        self,
        previous_sids: Tensor,
        memory: Tensor,
        memory_padding_mask: Tensor,
    ) -> Tensor:
        decoder_inputs, target_padding_mask = self._build_decoder_inputs(previous_sids)
        target_length = decoder_inputs.shape[1]
        causal_mask = torch.full(
            (target_length, target_length),
            float("-inf"),
            dtype=decoder_inputs.dtype,
            device=decoder_inputs.device,
        ).triu(diagonal=1)
        return self.decoder(
            decoder_inputs,
            memory,
            tgt_mask=causal_mask,
            tgt_is_causal=True,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )

    def _get_targets(self, inputs: Dict[str, Tensor]) -> Tensor:
        targets = []
        for layer_idx in range(self.n_layers):
            key = f"item_sid_{layer_idx}_vals"
            if key not in inputs:
                raise KeyError(f"缺少 target SID 字段: {key}")
            value = inputs[key].long().reshape(inputs[key].shape[0], -1)
            if value.shape[1] != 1:
                raise ValueError(f"{key} 必须包含每个样本的一个 target SID")
            targets.append(value)
        return torch.cat(targets, dim=1)

    def forward(self, inputs: Dict[str, Tensor], training: bool = True) -> HiGROutput:
        """编码 side feature，并以 teacher forcing 逐层预测 target SID。"""
        memory, memory_padding_mask = self._encode(inputs)
        sparse_ids = self._get_targets(inputs)
        decoder_outputs = self._decode(
            sparse_ids[:, :-1], memory, memory_padding_mask
        )

        sparse_logits = [
            head(decoder_outputs[:, layer_idx]) / self.temperature
            for layer_idx, head in enumerate(self.output_heads)
        ]

        generation_loss: Optional[Tensor] = None
        total_loss: Optional[Tensor] = None
        if training:
            loss_sum = sparse_logits[0].new_zeros(())
            valid_count = sparse_logits[0].new_zeros(())
            for layer_idx, logits in enumerate(sparse_logits):
                target = sparse_ids[:, layer_idx]
                loss_sum = loss_sum + F.cross_entropy(
                    logits,
                    target,
                    ignore_index=0,
                    reduction="sum",
                )
                valid_count = valid_count + target.ne(0).sum()
            generation_loss = loss_sum / valid_count.clamp_min(1)
            total_loss = generation_loss

        return HiGROutput(
            sparse_ids=sparse_ids,
            sparse_logits=sparse_logits,
            generation_loss=generation_loss,
            total_loss=total_loss,
        )

    @torch.no_grad()
    def generate_recommendations(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        """使用层级 Beam Search 自回归生成完整 SID 路径。"""
        memory, memory_padding_mask = self._encode(inputs)
        batch_size = memory.shape[0]
        beam_sids = torch.empty(
            (batch_size, 1, 0), dtype=torch.long, device=memory.device
        )
        beam_scores = memory.new_zeros((batch_size, 1))

        for layer_idx in range(self.n_layers):
            beam_count = beam_sids.shape[1]
            flat_sids = beam_sids.reshape(batch_size * beam_count, layer_idx)
            expanded_memory = memory.unsqueeze(1).expand(
                -1, beam_count, -1, -1
            ).reshape(batch_size * beam_count, memory.shape[1], memory.shape[2])
            expanded_memory_mask = memory_padding_mask.unsqueeze(1).expand(
                -1, beam_count, -1
            ).reshape(batch_size * beam_count, memory_padding_mask.shape[1])

            decoder_outputs = self._decode(
                flat_sids, expanded_memory, expanded_memory_mask
            )
            logits = self.output_heads[layer_idx](decoder_outputs[:, -1])
            logits = logits / self.temperature
            logits[:, 0] = torch.finfo(logits.dtype).min
            token_log_probs = F.log_softmax(logits, dim=-1)

            candidate_count = min(
                self.config.candidate_top_k[layer_idx],
                self.codebook_size[layer_idx],
            )
            if self.config.candidate_sampling_by_prob:
                probabilities = token_log_probs[:, 1:].exp()
                sampled = torch.multinomial(
                    probabilities,
                    num_samples=candidate_count,
                    replacement=False,
                ) + 1
                candidate_tokens = sampled
                candidate_scores = token_log_probs.gather(1, sampled)
            else:
                candidate_scores, candidate_tokens = token_log_probs.topk(
                    candidate_count, dim=-1
                )

            candidate_tokens = candidate_tokens.reshape(
                batch_size, beam_count, candidate_count
            )
            candidate_scores = candidate_scores.reshape(
                batch_size, beam_count, candidate_count
            )
            combined_scores = candidate_scores + beam_scores.unsqueeze(-1)
            combined_scores = combined_scores.reshape(batch_size, -1)

            keep_count = min(
                self.config.top_k[layer_idx], combined_scores.shape[1]
            )
            beam_scores, selected = combined_scores.topk(keep_count, dim=-1)
            parent_beams = torch.div(
                selected, candidate_count, rounding_mode="floor"
            )
            selected_candidates = selected.remainder(candidate_count)

            if layer_idx > 0:
                gathered_prefix = beam_sids.gather(
                    1,
                    parent_beams.unsqueeze(-1).expand(-1, -1, layer_idx),
                )
            else:
                gathered_prefix = beam_sids.expand(-1, keep_count, -1)
            selected_tokens = candidate_tokens.gather(
                1,
                parent_beams.unsqueeze(-1).expand(-1, -1, candidate_count),
            ).gather(2, selected_candidates.unsqueeze(-1))
            beam_sids = torch.cat((gathered_prefix, selected_tokens), dim=-1)

        original_domain_sids = beam_sids - 1
        sid_embs = memory.new_zeros(
            (
                batch_size,
                beam_sids.shape[1],
                self.config.codebook_embeddings_dim,
            )
        )
        return original_domain_sids, beam_scores, sid_embs
