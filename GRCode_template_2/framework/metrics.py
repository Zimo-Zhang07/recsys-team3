from collections import defaultdict
from typing import Dict, List

import torch
from torch import Tensor


class GRRecallCalculator:
    """GR 模型召回率计算器 (仅统计 exact_sem_hit@K)"""

    def __init__(self, ks=[1, 5, 10, 20, 50, 100]):
        self.ks = ks
        self.reset()

    def reset(self) -> None:
        """重置统计"""
        self.total: int = 0
        self.metrics: Dict[str, float] = defaultdict(int)

    def accumulate_token_hit(self, actual_sem_ids: Tensor, recom_sem_logits: List[Tensor]) -> None:
        """
        累积召回率统计 (基于每层 logits 的 top-k)

        Args:
            actual_sem_ids:   真实物品的稀疏ID [B, n], n 通常为 n_items * n_layers
            recom_sem_logits: 预估的稀疏ID的 logits, List[Tensor],
                              每个元素形状为 [B, codebook_size[i]+1], 列表长度 = n
        """
        B, n = actual_sem_ids.shape

        max_k = max(self.ks)
        # 逐层做 topk, 再拼接为 [B, n, max_k]
        topk_list = []
        for logits_i in recom_sem_logits:
            # logits_i: [B, codebook_size_i+1]
            k_i = min(max_k, logits_i.shape[-1])
            topk_i = torch.topk(logits_i, k=k_i, dim=-1).indices  # [B, k_i]
            if k_i < max_k:
                # 用 -1 填充到 max_k, -1 不会命中任何真实 id
                pad = torch.full((B, max_k - k_i), -1, dtype=topk_i.dtype, device=topk_i.device)
                topk_i = torch.cat([topk_i, pad], dim=-1)  # [B, max_k]
            topk_list.append(topk_i.unsqueeze(1))  # [B, 1, max_k]
        recom_topk = torch.cat(topk_list, dim=1)  # [B, n, max_k]

        # 扩展维度并计算匹配
        actual_sem_expanded = actual_sem_ids.unsqueeze(-1).expand(-1, -1, max_k)  # [B, n, max_k]
        matches = (recom_topk == actual_sem_expanded)  # [B, n, max_k]

        # 计算每个 top-k 的 exact hit (所有层都命中)
        for k in self.ks:
            # 保证 metric key 存在 (候选数不够 k 时命中率视为 0)
            self.metrics[f"exact_sem_hit@{k}"] += 0.0
            if k > max_k:
                continue
            hit_at_k = matches[:, :, :k].any(dim=-1)  # [B, n]
            exact_hit = hit_at_k.all(dim=1).float()  # [B]
            self.metrics[f"exact_sem_hit@{k}"] += exact_hit.sum().item()

        self.total += B

    def accumulate(self, actual_sem_ids: Tensor, recom_sem_ids: Tensor) -> None:
        """
        累积召回率统计 (基于已排序的候选 sid)

        Args:
            actual_sem_ids: 真实物品的稀疏ID [B, n_layers]
            recom_sem_ids:  推荐结果的稀疏ID [B, n, n_layers] 所有候选的稀疏 ID (已排序)
        """
        B = actual_sem_ids.shape[0]
        n = recom_sem_ids.shape[1]  # 候选总数

        for k in self.ks:
            # 保证 metric key 存在 (候选数不够 k 时命中率视为 0)
            self.metrics[f"exact_sem_hit@{k}"] += 0.0
            if k > n:
                continue  # 如果 k 大于候选总数, 跳过 (metric 保持 0)

            # 截取前 k 个推荐结果
            top_k_sparse_ids = recom_sem_ids[:, :k, :]  # [B, k, n_layers]

            # 扩展 actual_sem_ids 以便比较 [B, 1, n_layers] -> [B, k, n_layers]
            actual_sem_expanded = actual_sem_ids.unsqueeze(1).expand(-1, k, -1)

            # 稀疏ID完全匹配 (所有层都匹配)
            exact_sem_match = (top_k_sparse_ids == actual_sem_expanded).all(dim=2)  # [B, k]
            exact_sem_hit_at_k = exact_sem_match.any(dim=1).float()  # [B]

            self.metrics[f"exact_sem_hit@{k}"] += exact_sem_hit_at_k.sum().item()

        self.total += B

    def reduce(self) -> Dict[str, float]:
        """计算最终的召回率指标"""
        if self.total == 0:
            return {}

        return {metric_name: count / self.total for metric_name, count in self.metrics.items()}
