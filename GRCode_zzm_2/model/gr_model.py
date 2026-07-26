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

实现说明 (对应 HiGR 论文 HSD 模块):
    论文中 HSD (Hierarchical Slate Decoder) 将"列表生成"拆分为
    "粗粒度列表规划 (List Planner)" + "细粒度物品生成 (Item Generator)" 两层.
    本任务数据已简化为 item 级 (列表长度视为 1), 因此 HSD 退化为单个
    "物品生成器": 一个 Transformer Decoder, 自回归地逐层 (n_layers) 生成
    该 item 的语义 ID (SID), 每层输出通过独立的线性头 (共享同一份 decoder
    hidden state) 投影为该层 codebook 上的 logits, 与论文中"生成器对每层
    SID token 做 next-token 预测 CE loss"的设计一致.
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from framework.config import GRConfig
from model.embedding import GRSemIdEmbedder, GRUserEmbedder


class HiGROutput(NamedTuple):
    """HiGR 模型输出.

    Fields:
        sparse_ids:          [B, n_layers] target SID (供 metric 用)
        sparse_logits:       List of [B, codebook_size[i]+1] 每层 SID 的预测 logits
        generation_loss:     标量 tensor, chosen item 的逐层 CE loss
        total_loss:          标量 tensor, 预训练为 CE，后训练为 CE + alpha * ORPO
        preference_loss:     标量 tensor, item 级 ORPO loss
        valid_negative_rate: 标量 tensor, batch 内成功构造合法 rejected 的比例
        preference_margin:   标量 tensor, 有效样本 chosen/rejected 平均挖掘分差
        orpo_alpha:          标量 tensor, 当前 warmup 后的 ORPO 权重
    """
    sparse_ids: Tensor
    sparse_logits: List[Tensor]
    generation_loss: Optional[Tensor] = None
    total_loss: Optional[Tensor] = None
    preference_loss: Optional[Tensor] = None
    valid_negative_rate: Optional[Tensor] = None
    preference_margin: Optional[Tensor] = None
    orpo_alpha: Optional[Tensor] = None


class HiGRModel(nn.Module):
    """HiGR 生成式推荐模型 - Encoder-Decoder 架构 (方案 A: 移除序列侧 SID).

    ⭐ 请实现下面三个方法.
    """

    # 用户静态画像 10 个 sparse feature (见 model/README.md 3.1)
    # 注: 必须用 tuple 而非 list —— torch.export/dynamo 追踪导出模型时不支持
    # nn.Module 的 list 类型属性 (会报 "Unsupported nn.Module attribute type: list")
    USER_SPARSE_NAMES = (
        "uid", "tag", "category", "shelf_tag", "shelf_category",
        "age", "gender", "education", "city_level", "login_city",
    )

    # 用户行为序列 6 个 varlen sparse feature (见 model/README.md 3.2)
    SEQ_VARLEN_NAMES = (
        "sequence_item_category", "sequence_item_pos", "sequence_item_dur",
        "sequence_item_active_day", "sequence_item_channelid", "sequence_item_readprogress",
    )

    def __init__(self, config: GRConfig):
        super().__init__()
        self.config = config
        # TODO: 请在这里初始化你的模型子模块 (embedder / encoder / decoder / projections / ...)

        self.n_layers = config.n_layers
        # 注: 用 tuple 而非 list —— 同上, 避免 torch.export/dynamo 追踪时报错
        self.codebook_size = tuple(config.codebook_size)
        self.embeddings_dim = config.embeddings_dim
        self.max_seq_items = config.max_seq_items
        self.codebook_embeddings_dim = config.codebook_embeddings_dim
        self.temperature = config.temperature

        # beam search 用到的超参提前算好存成 tuple/标量属性 (不在 forward/generate 里
        # 再访问 self.config.xxx, 因为 self.config 里嵌套的 list 属性同样会导致
        # torch.export/dynamo 追踪报错)
        self.candidate_top_k = tuple(self._align_list(list(config.candidate_top_k), self.n_layers))
        self.keep_top_k = tuple(self._align_list(list(config.top_k), self.n_layers))
        self.sampling_by_prob = bool(config.candidate_sampling_by_prob)

        # item 级 ORPO 后训练超参。全部转成标量属性，避免 torch.export 访问
        # GRConfig 中的动态 Python 容器。
        self.posttrain_enabled = bool(config.posttrain_enabled)
        self.orpo_alpha_max = max(0.0, float(config.orpo_alpha))
        self.orpo_alpha_warmup_steps = max(0, int(config.orpo_alpha_warmup_steps))
        self.orpo_candidate_num = max(1, int(config.orpo_candidate_num))
        self.orpo_same_prefix_num = min(
            self.orpo_candidate_num, max(0, int(config.orpo_same_prefix_num))
        )
        self.orpo_candidate_chunk_size = max(1, int(config.orpo_candidate_chunk_size))
        self.orpo_semi_hard_ratio = min(1.0, max(0.0, float(config.orpo_semi_hard_ratio)))
        self.orpo_min_margin = float(config.orpo_min_margin)
        self.orpo_max_margin = float(config.orpo_max_margin)
        self.orpo_target_margin = float(config.orpo_target_margin)
        self.orpo_probability_epsilon = min(
            1e-2, max(1e-12, float(config.orpo_probability_epsilon))
        )
        self.orpo_log_odds_clip = max(1.0, float(config.orpo_log_odds_clip))
        self.register_buffer(
            "orpo_step", torch.zeros((), dtype=torch.long), persistent=False
        )

        enc_cfg = config.encoder
        dec_cfg = config.decoder
        self.enc_dim = enc_cfg.attention_dim
        self.dec_dim = dec_cfg.attention_dim

        # ---------------- Encoder 侧 ---------------- #
        # 用户静态画像 -> [B, enc_dim]
        self.user_embedder = GRUserEmbedder(
            attribute_names=list(self.USER_SPARSE_NAMES),  # GRUserEmbedder 要求 list, 仅构造期临时转换
            input_dim=self.embeddings_dim * len(self.USER_SPARSE_NAMES),
            output_dim=self.enc_dim,
            output_activation="gelu",
        )

        # 用户行为序列: 6 个 varlen feature 在最后一维 concat 后投影为单个 token -> [B, S, enc_dim]
        self.seq_item_proj = nn.Sequential(
            nn.Linear(self.embeddings_dim * len(self.SEQ_VARLEN_NAMES), self.enc_dim),
            nn.GELU(),
        )

        # encoder token 序列 = [user_profile_token, seq_item_0_token, ..., seq_item_(S-1)_token]
        self.encoder_pos_emb = nn.Parameter(torch.zeros(1, 1 + self.max_seq_items, self.enc_dim))
        nn.init.normal_(self.encoder_pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.enc_dim,
            nhead=enc_cfg.num_heads,
            dim_feedforward=self.enc_dim * 4,
            dropout=enc_cfg.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=enc_cfg.num_layers)

        # 若 encoder / decoder 维度不同, 用一个线性层把 memory 桥接到 decoder 维度
        self.enc2dec = nn.Linear(self.enc_dim, self.dec_dim) if self.enc_dim != self.dec_dim else nn.Identity()

        # ---------------- Decoder 侧 (HSD 的"细粒度物品生成器", item 级退化实现) ---------------- #
        # target SID (已由框架层清洗 + 偏移到 [0, codebook_size[i]], 0=padding) 的逐层 embedding
        # 直接复用: nn.Embedding(codebook_size[i] + 1, dec_dim, padding_idx=0)
        self.sid_embedder = GRSemIdEmbedder(
            num_embeddings=list(self.codebook_size),  # GRSemIdEmbedder 要求 list, 这里仅构造期临时转换
            sem_ids_dim=self.n_layers,
            embeddings_dim=self.dec_dim,
        )

        # BOS token (自回归解码起始 token, 对应 README 流程图里的 [BOS, sid_0, sid_1, sid_2])
        self.bos_emb = nn.Parameter(torch.zeros(1, 1, self.dec_dim))
        nn.init.normal_(self.bos_emb, std=0.02)

        # decoder 侧位置编码 (n_layers 个位置)
        self.decoder_pos_emb = nn.Parameter(torch.zeros(1, self.n_layers, self.dec_dim))
        nn.init.normal_(self.decoder_pos_emb, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.dec_dim,
            nhead=dec_cfg.num_heads,
            dim_feedforward=self.dec_dim * 4,
            dropout=dec_cfg.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_cfg.num_layers)

        # 每层 SID 各自的输出头: decoder hidden state -> codebook_size[i]+1 logits
        self.output_heads = nn.ModuleList([
            nn.Linear(self.dec_dim, self.codebook_size[i] + 1) for i in range(self.n_layers)
        ])

    # ------------------------------------------------------------------ #
    # 内部工具函数
    # ------------------------------------------------------------------ #
    def _encode(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        """Encoder 前向: 用户静态画像 + 用户行为序列 -> memory 表征.

        Returns:
            memory:               [B, 1+S, dec_dim]
            src_key_padding_mask: [B, 1+S]  True 表示该位置是 padding
        """
        device = inputs[self.USER_SPARSE_NAMES[0]].device
        batch_size = inputs[self.USER_SPARSE_NAMES[0]].shape[0]

        # 1. 用户静态画像 [B, enc_dim]
        user_attrs = {name: inputs[name] for name in self.USER_SPARSE_NAMES}
        user_emb = self.user_embedder(user_attrs)

        # 2. 用户行为序列: 6 个 [B, S, D] -> concat -> [B, S, 6D] -> 投影 -> [B, S, enc_dim]
        seq_feats = [inputs[name] for name in self.SEQ_VARLEN_NAMES]
        seq_concat = torch.cat(seq_feats, dim=-1)  # [B, S, 6D]
        seq_token = self.seq_item_proj(seq_concat)  # [B, S, enc_dim]

        # padding 判定: 某 item 的 emb 范数 < 1e-8 视为 padding
        seq_norm = seq_concat.norm(dim=-1)  # [B, S]
        seq_padding_mask = seq_norm < 1e-8  # [B, S]

        # 3. 拼成 encoder token 序列: [user_profile_token, seq_item_0_token, ..., seq_item_(S-1)_token]
        encoder_tokens = torch.cat([user_emb.unsqueeze(1), seq_token], dim=1)  # [B, 1+S, enc_dim]
        seq_len = encoder_tokens.shape[1]
        encoder_tokens = encoder_tokens + self.encoder_pos_emb[:, :seq_len, :]

        user_padding = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        src_key_padding_mask = torch.cat([user_padding, seq_padding_mask], dim=1)  # [B, 1+S]

        # 4. Transformer Encoder
        memory = self.encoder(encoder_tokens, src_key_padding_mask=src_key_padding_mask)  # [B, 1+S, enc_dim]
        memory = self.enc2dec(memory)  # [B, 1+S, dec_dim]

        return memory, src_key_padding_mask

    @staticmethod
    def _align_list(values: List[int], n: int) -> List[int]:
        """把长度不足 n 的 list 用最后一个值补齐, 长度超过 n 的截断."""
        values = list(values)
        if len(values) < n:
            values = values + [values[-1]] * (n - len(values))
        elif len(values) > n:
            values = values[:n]
        return values

    def _decode_sids(
        self,
        memory: Tensor,
        src_key_padding_mask: Tensor,
        sids: Tensor,
    ) -> List[Tensor]:
        """使用 teacher forcing 计算完整 item SID 每一层的 logits."""
        batch_size = sids.shape[0]
        decoder_tokens = [self.bos_emb.expand(batch_size, 1, -1)]
        for layer_idx in range(self.n_layers - 1):
            decoder_tokens.append(
                self.sid_embedder.embed_with_layer(
                    sids[:, layer_idx].unsqueeze(1), layer_idx=layer_idx
                )
            )
        decoder_input = torch.cat(decoder_tokens, dim=1) + self.decoder_pos_emb
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            self.n_layers, device=decoder_input.device
        )
        decoder_out = self.decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_is_causal=True,
        )
        return [
            self.output_heads[layer_idx](decoder_out[:, layer_idx, :])
            for layer_idx in range(self.n_layers)
        ]

    def _generation_loss(self, logits: List[Tensor], sids: Tensor) -> Tensor:
        """逐层 CE；即使整个 batch 都是 padding 也返回可导的 0，避免 NaN."""
        layer_losses: List[Tensor] = []
        for layer_idx in range(self.n_layers):
            per_sample_loss = F.cross_entropy(
                logits[layer_idx] / self.temperature,
                sids[:, layer_idx],
                ignore_index=0,
                reduction="none",
            )
            valid = sids[:, layer_idx].ne(0).to(per_sample_loss.dtype)
            layer_losses.append(
                (per_sample_loss * valid).sum() / valid.sum().clamp_min(1.0)
            )
        return torch.stack(layer_losses).mean()

    def _sequence_statistics(
        self, logits: List[Tensor], sids: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """返回平均 token log-prob 与完整 item 的 token log-odds 之和."""
        token_log_probs: List[Tensor] = []
        token_log_odds: List[Tensor] = []
        for layer_idx in range(self.n_layers):
            log_probs = F.log_softmax(
                logits[layer_idx] / self.temperature, dim=-1, dtype=torch.float32
            )
            target_log_prob = torch.gather(
                log_probs, dim=1, index=sids[:, layer_idx].unsqueeze(1)
            ).squeeze(1)
            probability = target_log_prob.exp().clamp(
                min=self.orpo_probability_epsilon,
                max=1.0 - self.orpo_probability_epsilon,
            )
            token_log_probs.append(target_log_prob)
            token_log_odds.append(torch.log(probability) - torch.log1p(-probability))

        valid = sids.ne(0).to(token_log_probs[0].dtype)
        log_prob_matrix = torch.stack(token_log_probs, dim=1) * valid
        log_odds_matrix = torch.stack(token_log_odds, dim=1) * valid
        token_count = valid.sum(dim=1).clamp_min(1.0)
        return log_prob_matrix.sum(dim=1) / token_count, log_odds_matrix.sum(dim=1)

    def _build_in_batch_candidates(self, chosen_sids: Tensor) -> Tuple[Tensor, Tensor]:
        """构造真实、完整 SID 候选：同第一层前缀优先，其余随机 batch 错位."""
        device = chosen_sids.device
        batch_size = chosen_sids.shape[0]
        chosen_valid = chosen_sids.ne(0).all(dim=1)

        if batch_size <= 1:
            candidates = chosen_sids.unsqueeze(1)
            candidate_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
            return candidates, candidate_mask

        candidate_indices: List[Tensor] = []
        candidate_masks: List[Tensor] = []

        same_prefix_k = min(self.orpo_same_prefix_num, batch_size)
        if same_prefix_k > 0:
            pair_valid = chosen_valid.unsqueeze(1) & chosen_valid.unsqueeze(0)
            exact_same = (
                chosen_sids.unsqueeze(1) == chosen_sids.unsqueeze(0)
            ).all(dim=-1)
            same_prefix = (
                chosen_sids[:, :1].unsqueeze(1) == chosen_sids[:, :1].unsqueeze(0)
            ).all(dim=-1)
            fallback_eligible = pair_valid & ~exact_same
            same_prefix_eligible = fallback_eligible & same_prefix
            # 同前缀候选优先级为 2；不足时自动回退到其他合法完整 SID。
            prefix_priority = (
                fallback_eligible.to(torch.float32)
                + same_prefix_eligible.to(torch.float32)
            )
            same_indices = torch.topk(
                prefix_priority, k=same_prefix_k, dim=1
            ).indices
            same_masks = torch.gather(
                fallback_eligible, dim=1, index=same_indices
            )
            candidate_indices.append(same_indices)
            candidate_masks.append(same_masks)

        random_num = self.orpo_candidate_num - self.orpo_same_prefix_num
        if random_num > 0:
            random_k = min(random_num, batch_size)
            random_eligible = chosen_valid.unsqueeze(1) & chosen_valid.unsqueeze(0)
            random_eligible = random_eligible & ~(
                chosen_sids.unsqueeze(1) == chosen_sids.unsqueeze(0)
            ).all(dim=-1)
            random_priority = torch.rand(
                batch_size, batch_size, device=device
            ).masked_fill(~random_eligible, -1.0)
            random_indices = torch.topk(
                random_priority, k=random_k, dim=1
            ).indices
            random_masks = torch.gather(
                random_eligible, dim=1, index=random_indices
            )
            candidate_indices.append(random_indices)
            candidate_masks.append(random_masks)

        indices = torch.cat(candidate_indices, dim=1)
        candidate_mask = torch.cat(candidate_masks, dim=1)
        candidates = chosen_sids[indices]
        return candidates, candidate_mask

    @torch.no_grad()
    def _mine_rejected_sids(
        self,
        memory: Tensor,
        src_key_padding_mask: Tensor,
        chosen_sids: Tensor,
        chosen_score: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """按平均 token log-prob 从 K 个真实 SID 中选择受控 semi-hard rejected."""
        candidates, candidate_mask = self._build_in_batch_candidates(chosen_sids)
        batch_size, candidate_count, _ = candidates.shape
        score_chunks: List[Tensor] = []

        for start in range(0, candidate_count, self.orpo_candidate_chunk_size):
            end = min(start + self.orpo_candidate_chunk_size, candidate_count)
            chunk_size = end - start
            chunk_sids = candidates[:, start:end, :].reshape(
                batch_size * chunk_size, self.n_layers
            )
            chunk_memory = memory.detach().unsqueeze(1).expand(
                -1, chunk_size, -1, -1
            ).reshape(batch_size * chunk_size, memory.shape[1], memory.shape[2])
            chunk_padding_mask = src_key_padding_mask.unsqueeze(1).expand(
                -1, chunk_size, -1
            ).reshape(batch_size * chunk_size, src_key_padding_mask.shape[1])
            chunk_logits = self._decode_sids(
                chunk_memory, chunk_padding_mask, chunk_sids
            )
            chunk_scores, _ = self._sequence_statistics(chunk_logits, chunk_sids)
            score_chunks.append(chunk_scores.reshape(batch_size, chunk_size))

        candidate_scores = torch.cat(score_chunks, dim=1)
        margins = chosen_score.unsqueeze(1) - candidate_scores
        semi_hard_mask = (
            candidate_mask
            & (margins >= self.orpo_min_margin)
            & (margins <= self.orpo_max_margin)
        )

        distance = (margins - self.orpo_target_margin).abs()
        semi_indices = distance.masked_fill(~semi_hard_mask, float("inf")).argmin(dim=1)
        fallback_indices = distance.masked_fill(~candidate_mask, float("inf")).argmin(dim=1)
        has_semi_hard = semi_hard_mask.any(dim=1)
        selected_hard_indices = torch.where(
            has_semi_hard, semi_indices, fallback_indices
        )

        random_priority = torch.rand_like(candidate_scores).masked_fill(
            ~candidate_mask, -1.0
        )
        random_indices = random_priority.argmax(dim=1)
        use_semi_hard = torch.rand(batch_size, device=chosen_sids.device) < self.orpo_semi_hard_ratio
        selected_indices = torch.where(
            use_semi_hard, selected_hard_indices, random_indices
        )

        gather_sid_index = selected_indices.view(batch_size, 1, 1).expand(
            -1, 1, self.n_layers
        )
        rejected_sids = torch.gather(candidates, 1, gather_sid_index).squeeze(1)
        preference_mask = torch.gather(
            candidate_mask, 1, selected_indices.unsqueeze(1)
        ).squeeze(1)
        selected_margins = torch.gather(
            margins, 1, selected_indices.unsqueeze(1)
        ).squeeze(1)
        return rejected_sids, preference_mask, selected_margins

    def forward(self, inputs: Dict[str, Tensor], training: bool = True) -> HiGROutput:
        """训练前向: 吃 inputs 出 HiGROutput.

        Args:
            inputs:   见 model/README.md 输入契约
            training: 是否在训练模式 (通常固定为 True)

        Returns:
            HiGROutput
        """
        # TODO: 实现 encoder + decoder + 逐层 CE loss 计算

        batch_size = inputs[self.USER_SPARSE_NAMES[0]].shape[0]

        # ---------------- Encoder ---------------- #
        memory, src_key_padding_mask = self._encode(inputs)  # [B, 1+S, dec_dim]

        # ---------------- target SID (框架层已完成清洗 + +1 偏移) ---------------- #
        # 值域 [0, codebook_size[i]], 0 表示 padding；偏好比较单位是完整 item。
        sparse_ids = torch.stack([
            inputs[f"item_sid_{layer_idx}_vals"].long().reshape(batch_size)
            for layer_idx in range(self.n_layers)
        ], dim=1)

        # chosen item 的可导 teacher-forcing 前向，同时作为预训练 CE 主目标。
        sparse_logits = self._decode_sids(memory, src_key_padding_mask, sparse_ids)
        generation_loss = self._generation_loss(sparse_logits, sparse_ids)

        zero = generation_loss.new_zeros(())
        preference_loss = zero
        valid_negative_rate = zero
        preference_margin = zero
        current_alpha = zero
        total_loss = generation_loss

        if self.posttrain_enabled:
            chosen_score, chosen_log_odds = self._sequence_statistics(
                sparse_logits, sparse_ids
            )

            # 候选筛选不保留梯度；选定一个 rejected 后会重新执行可导前向。
            rejected_sids, preference_mask, selected_margins = self._mine_rejected_sids(
                memory,
                src_key_padding_mask,
                sparse_ids,
                chosen_score.detach(),
            )
            rejected_logits = self._decode_sids(
                memory, src_key_padding_mask, rejected_sids
            )
            _, rejected_log_odds = self._sequence_statistics(
                rejected_logits, rejected_sids
            )

            preference_logits = (chosen_log_odds - rejected_log_odds).clamp(
                min=-self.orpo_log_odds_clip,
                max=self.orpo_log_odds_clip,
            )
            per_sample_preference_loss = -F.logsigmoid(preference_logits)
            preference_weight = preference_mask.to(per_sample_preference_loss.dtype)
            valid_count = preference_weight.sum()
            preference_loss = (
                per_sample_preference_loss * preference_weight
            ).sum() / valid_count.clamp_min(1.0)
            valid_negative_rate = preference_weight.mean()
            preference_margin = (
                selected_margins * preference_weight
            ).sum() / valid_count.clamp_min(1.0)

            orpo_step = self.get_buffer("orpo_step")
            if self.training:
                orpo_step.add_(1)
            if self.orpo_alpha_warmup_steps > 0:
                warmup_scale = (
                    orpo_step.to(generation_loss.dtype)
                    / float(self.orpo_alpha_warmup_steps)
                ).clamp(max=1.0)
            else:
                warmup_scale = generation_loss.new_ones(())
            current_alpha = warmup_scale * self.orpo_alpha_max
            total_loss = generation_loss + current_alpha * preference_loss

        return HiGROutput(
            sparse_ids=sparse_ids,
            sparse_logits=sparse_logits,
            generation_loss=generation_loss,
            total_loss=total_loss,
            preference_loss=preference_loss,
            valid_negative_rate=valid_negative_rate,
            preference_margin=preference_margin,
            orpo_alpha=current_alpha,
        )

    @torch.no_grad()
    def generate_recommendations(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        """推理: beam search 逐层生成 target SID top-K 候选.

        Args:
            inputs: 见 model/README.md 输入契约 (推理时可以只用 encoder 侧字段)

        Returns:
            top_k_sids: [B, top_k, n_layers]  每个样本 top_k 个候选 SID (值域 [0, codebook_size[i]-1])
            log_probs:  [B, top_k]            对应的 log 概率
            sid_embs:   [B, top_k, codebook_embeddings_dim]  候选的码本 emb (可返回全零占位)
        """
        # TODO: 实现 beam search 推理

        device = inputs[self.USER_SPARSE_NAMES[0]].device
        batch_size = inputs[self.USER_SPARSE_NAMES[0]].shape[0]

        # ---------------- Encoder (只用一次, beam 扩展时复用) ---------------- #
        memory, src_key_padding_mask = self._encode(inputs)  # [B, 1+S, dec_dim]
        mem_len = memory.shape[1]

        # 使用 __init__ 里预先算好的 tuple 属性 (不直接访问 self.config.xxx,
        # 避免 torch.export/dynamo 追踪导出模型时因 list 属性报错)
        candidate_top_k = self.candidate_top_k
        keep_top_k = self.keep_top_k
        sampling_by_prob = self.sampling_by_prob

        # beam_seqs: [B, beam, t]  已生成的 SID (shifted 域, 1..codebook_size[i])
        beam_seqs = torch.zeros(batch_size, 1, 0, dtype=torch.long, device=device)
        # beam_logprob: [B, beam]  beam 累积 log 概率
        beam_logprob = torch.zeros(batch_size, 1, device=device)

        for layer_idx in range(self.n_layers):
            cur_beam = beam_seqs.shape[1]

            # 1. 构造该层 decoder 输入: [BOS, sid_0, ..., sid_{layer_idx-1}]  -> [B*beam, layer_idx+1, dec_dim]
            flat_bos = self.bos_emb.expand(batch_size * cur_beam, 1, -1)
            decoder_tokens = [flat_bos]
            for t in range(layer_idx):
                sid_t = beam_seqs[:, :, t].reshape(batch_size * cur_beam, 1)
                emb_t = self.sid_embedder.embed_with_layer(sid_t, layer_idx=t)
                decoder_tokens.append(emb_t)
            decoder_input = torch.cat(decoder_tokens, dim=1)  # [B*beam, layer_idx+1, dec_dim]
            decoder_input = decoder_input + self.decoder_pos_emb[:, :layer_idx + 1, :]

            causal_mask = nn.Transformer.generate_square_subsequent_mask(layer_idx + 1).to(device)

            # 2. 把 memory / padding mask 按 beam 展开
            mem_expand = memory.unsqueeze(1).expand(batch_size, cur_beam, mem_len, self.dec_dim)
            mem_expand = mem_expand.reshape(batch_size * cur_beam, mem_len, self.dec_dim)
            mask_expand = src_key_padding_mask.unsqueeze(1).expand(batch_size, cur_beam, mem_len)
            mask_expand = mask_expand.reshape(batch_size * cur_beam, mem_len)

            decoder_out = self.decoder(
                tgt=decoder_input,
                memory=mem_expand,
                tgt_mask=causal_mask,
                memory_key_padding_mask=mask_expand,
                tgt_is_causal=True,
            )  # [B*beam, layer_idx+1, dec_dim]
            last_hidden = decoder_out[:, -1, :]  # [B*beam, dec_dim]

            logits = self.output_heads[layer_idx](last_hidden)  # [B*beam, codebook_size[layer_idx]+1]
            logits = logits / self.temperature
            logits[:, 0] = float("-inf")  # 屏蔽 padding token (index 0), 不允许生成为推荐结果

            log_probs = F.log_softmax(logits, dim=-1)
            vocab_size = log_probs.shape[-1]
            log_probs = log_probs.view(batch_size, cur_beam, vocab_size)  # [B, beam, V]

            # 3. 每层候选池: candidate_top_k[layer_idx] 个候选 (top-k 或按概率采样)
            pool_k = min(candidate_top_k[layer_idx], vocab_size - 1)
            if sampling_by_prob:
                probs_flat = log_probs.exp().reshape(batch_size * cur_beam, vocab_size)
                cand_idx = torch.multinomial(probs_flat, pool_k, replacement=False)
                cand_idx = cand_idx.view(batch_size, cur_beam, pool_k)
            else:
                cand_idx = torch.topk(log_probs, k=pool_k, dim=-1).indices  # [B, beam, pool_k]
            cand_logprob = torch.gather(log_probs, dim=-1, index=cand_idx)  # [B, beam, pool_k]

            # 4. 累积 log 概率, 从 beam * pool_k 个候选里选出该层保留的 top_k[layer_idx] 个新 beam
            total_logprob = beam_logprob.unsqueeze(-1) + cand_logprob  # [B, beam, pool_k]
            total_logprob_flat = total_logprob.reshape(batch_size, cur_beam * pool_k)
            cand_idx_flat = cand_idx.reshape(batch_size, cur_beam * pool_k)

            new_beam_size = min(keep_top_k[layer_idx], cur_beam * pool_k)
            top_vals, top_pos = torch.topk(total_logprob_flat, k=new_beam_size, dim=-1)  # [B, new_beam]

            src_beam_idx = torch.div(top_pos, pool_k, rounding_mode="floor")  # [B, new_beam] 来自哪个旧 beam
            chosen_sid = torch.gather(cand_idx_flat, dim=1, index=top_pos)  # [B, new_beam]

            beam_seqs = torch.gather(
                beam_seqs, dim=1,
                index=src_beam_idx.unsqueeze(-1).expand(-1, -1, beam_seqs.shape[2]),
            )  # [B, new_beam, t]
            beam_seqs = torch.cat([beam_seqs, chosen_sid.unsqueeze(-1)], dim=-1)  # [B, new_beam, t+1]
            beam_logprob = top_vals  # [B, new_beam]

        # beam_seqs 目前是 shifted 域 [1, codebook_size[i]], 减 1 还原到 [0, codebook_size[i]-1]
        top_k_sids = beam_seqs - 1  # [B, top_k, n_layers]
        log_probs = beam_logprob  # [B, top_k]

        final_beam = top_k_sids.shape[1]
        sid_embs = torch.zeros(
            batch_size, final_beam, self.codebook_embeddings_dim,
            dtype=memory.dtype, device=device,
        )

        return top_k_sids, log_probs, sid_embs
