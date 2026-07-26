"""
文件名: data_pipeline.py
描述: 数据 pipeline - 教师提供，学生不改。

主要职责:
    1. build_inputs(): 向无量框架注册所有 sparse / varlen / dense feature (slot 定义)
    2. load_item_id_to_sid(): 加载 item_id -> sid 映射表 (由 target item_id 现查, 保证 SID 与当前码本一致)
    3. inject_sid_from_item_id(): 每 batch 从 item_id 查表, 覆盖 inputs["item_sid_{i}_vals"]
    4. sanitize_invalid_items(): SID 哨兵清洗 + 索引偏移 (0 保留给 padding, 有效 id 从 1 开始)

处理完 pipeline 后, 学生的 HiGRModel 收到的 inputs 有如下约定:
    - target SID (item_sid_{0..n-1}_vals): 已经过清洗与 +1 偏移, 值域 [1, codebook_size[i]],
      0 表示 padding (CE loss 用 ignore_index=0 屏蔽)
"""

import logging
import os
from typing import Dict, List

import numpy as np
import torch
from numerous.layers import Concat, ConcatOption, ExceedPolicy, Sum
from numerous.train import Inputs
import numerous

logger = logging.getLogger(__name__)

# SID 哨兵值: 未命中 / 无效 item_id -> 用此值填充, 后续会被 sanitize_invalid_items 清洗为 padding
INVALID_SID_SENTINEL: int = 10000


def build_inputs(embeddings_dim: int, max_seq_items: int, emb_learning_rate: float) -> Inputs:
    """向无量框架注册所有 sparse / varlen / dense feature (对应 slot 定义)"""
    emb_initializer = numerous.initializers.Uniform(minval=-0.001, maxval=0.001)
    emb_optimizer = numerous.optimizers.Adam(learning_rate=emb_learning_rate)
    inputs = Inputs(optimizer=emb_optimizer, initializer=emb_initializer)

    # ---------------- 用户静态画像 (10 个 sparse feature) ---------------- #
    sparse_features = {
        "uid":            {"slot_id": 10000, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "tag":            {"slot_id": 10001, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "category":       {"slot_id": 10002, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "shelf_tag":      {"slot_id": 10017, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "shelf_category": {"slot_id": 10018, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "age":            {"slot_id": 10035, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "gender":         {"slot_id": 10036, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "education":      {"slot_id": 10037, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "city_level":     {"slot_id": 10038, "embedding_dim": embeddings_dim, "combiner": Sum()},
        "login_city":     {"slot_id": 10039, "embedding_dim": embeddings_dim, "combiner": Sum()},
    }
    for feature_name, params in sparse_features.items():
        inputs.add_sparse_feature(feature_name=feature_name, **params)

    # ---------------- 用户行为序列 (6 个 varlen sparse feature) ---------------- #
    varlen_sparse_features = {
        "sequence_item_category":    {"slot_id": 30121, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
        "sequence_item_pos":         {"slot_id": 30122, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
        "sequence_item_dur":         {"slot_id": 30123, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
        "sequence_item_active_day":  {"slot_id": 30124, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
        "sequence_item_channelid":   {"slot_id": 30125, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
        "sequence_item_readprogress":{"slot_id": 30126, "embedding_dim": embeddings_dim, "length": max_seq_items,
                                       "combiner": Concat(ConcatOption(max_seq_items, ExceedPolicy.TRUNCATE_OUTPUT))},
    }
    for feature_name, params in varlen_sparse_features.items():
        inputs.add_sparse_feature(feature_name=feature_name, **params)

    # ---------------- target 侧 SID + item_id (dense feature) ---------------- #
    # item_sid_{0..3}_vals 是 slot 里读进来的原始 SID (会在 inject_sid_from_item_id 里被覆盖)
    # item_id_0_dense / item_id_1_dense 用于查询 item_id -> sid 映射表
    dense_features = {
        "item_sid_0_vals": {"slot_id": 20608, "lower_bound": 1, "upper_bound": 1},
        "item_sid_1_vals": {"slot_id": 20609, "lower_bound": 1, "upper_bound": 1},
        "item_sid_2_vals": {"slot_id": 20610, "lower_bound": 1, "upper_bound": 1},
        "item_sid_3_vals": {"slot_id": 20611, "lower_bound": 1, "upper_bound": 1},
        "item_id_0_dense": {"slot_id": 20501, "lower_bound": 1, "upper_bound": 1},
        "item_id_1_dense": {"slot_id": 20502, "lower_bound": 1, "upper_bound": 1},
    }
    for feature_name, params in dense_features.items():
        inputs.add_dense_feature(feature_name=feature_name, **params)

    return inputs


def load_item_id_to_sid(path: str, n_layers: int) -> Dict[str, List[int]]:
    """加载 item_id -> sid (n_layers 层) 映射表

    文件每行格式: <item_id>,<sid_layer_0>-<sid_layer_1>-...-<sid_layer_{n-1}>
    例如: 1120960838,155-125-223-182
    """
    item_id_to_sid: Dict[str, List[int]] = {}
    if not path or not os.path.exists(path):
        logger.warning(f"[item_id_to_sid] file not found: {path}, skip loading")
        return item_id_to_sid

    bad_lines = 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 2:
                bad_lines += 1
                continue
            item_id_str, sid_str = parts[0], parts[1]
            sid_layers = sid_str.split("-")
            if len(sid_layers) != n_layers:
                bad_lines += 1
                continue
            try:
                sid_ints = [int(x) for x in sid_layers]
            except ValueError:
                bad_lines += 1
                continue
            item_id_to_sid[item_id_str] = sid_ints
    logger.info(
        f"[item_id_to_sid] loaded {len(item_id_to_sid)} entries "
        f"from {path}, bad_lines={bad_lines}"
    )
    return item_id_to_sid


def inject_sid_from_item_id(inputs: Dict[str, torch.Tensor],
                            item_id_to_sid: Dict[str, List[int]],
                            n_layers: int) -> Dict[str, torch.Tensor]:
    """根据 slot 20501、20502 拼接得到 item_id (字符串拼接, 20501 在前, 20502 在后),
    通过 item_id_to_sid 查表得到 n_layers 层 SID, 覆盖写回 inputs["item_sid_{0..n-1}_vals"].

    未命中的 item_id 用 INVALID_SID_SENTINEL=10000 填充 (后续会被 sanitize 清洗).
    """
    if "item_id_0_dense" not in inputs or "item_id_1_dense" not in inputs:
        logger.info("[sid_from_item_id] item_id_0_dense/item_id_1_dense missing in inputs, skip inject")
        return inputs

    if not item_id_to_sid:
        logger.info("[sid_from_item_id] item_id_to_sid table empty, skip inject")
        return inputs

    id0 = inputs["item_id_0_dense"]
    id1 = inputs["item_id_1_dense"]
    device = id0.device
    B = id0.shape[0]

    id0_np = id0.detach().cpu().numpy().astype(np.int64).reshape(-1)
    id1_np = id1.detach().cpu().numpy().astype(np.int64).reshape(-1)

    target_sid_buf = np.full((B, n_layers), INVALID_SID_SENTINEL, dtype=np.int64)
    batch_hit = 0
    miss_keys = []
    for b in range(B):
        item_id_key = f"{int(id0_np[b])}{int(id1_np[b])}"
        sid_list = item_id_to_sid.get(item_id_key)
        if sid_list is not None:
            target_sid_buf[b] = sid_list
            batch_hit += 1
        else:
            miss_keys.append(item_id_key)

    for li in range(n_layers):
        inputs[f"item_sid_{li}_vals"] = torch.from_numpy(target_sid_buf[:, li:li + 1]).to(device)

    batch_hit_rate = batch_hit / B if B > 0 else 0.0
    if miss_keys:
        preview = miss_keys[:20]
        logger.info(
            f"[sid_from_item_id] target hit: {batch_hit}/{B}={batch_hit_rate:.4f}, "
            f"miss={len(miss_keys)}, miss_keys_preview={preview}"
        )
    else:
        logger.info(f"[sid_from_item_id] target hit: {batch_hit}/{B}={batch_hit_rate:.4f}, all matched")

    return inputs


def sanitize_invalid_items(inputs: Dict[str, torch.Tensor],
                           key_prefix: str,
                           n_layers: int,
                           codebook_size: List[int]) -> None:
    """SID 哨兵清洗 (in-place 修改 inputs).

    清洗规则 (任一条件命中 -> 该 item 所有层 SID 全置 0):
        1. 任一层 SID == INVALID_SID_SENTINEL (未命中的 item_id)
        2. 任一层 SID < 0 或 > codebook_size[layer]

    然后做 +1 偏移: [0, codebook_size-1] -> [1, codebook_size],
    padding (全 0) 保持 0. 这样 padding_idx=0 是保留给 padding 的.

    Args:
        inputs:       输入字典 (会被 in-place 修改)
        key_prefix:   字段前缀, 例如 "item_sid_"
        n_layers:     SID 层数
        codebook_size: 每层码本大小 (长度 = n_layers)
    """
    sid_list: List[torch.Tensor] = []
    for li in range(n_layers):
        key = f"{key_prefix}{li}_vals"
        sid_list.append(inputs[key].long())

    invalid_mask = torch.zeros_like(sid_list[0], dtype=torch.bool)
    for li in range(n_layers):
        invalid_mask = invalid_mask | (sid_list[li] == INVALID_SID_SENTINEL)
        invalid_mask = invalid_mask | (sid_list[li] < 0)
        invalid_mask = invalid_mask | (sid_list[li] > codebook_size[li])

    for li in range(n_layers):
        sid_list[li] = sid_list[li].clone()
        sid_list[li][invalid_mask] = 0

    padding_mask = torch.ones_like(sid_list[0], dtype=torch.bool)
    for li in range(n_layers):
        padding_mask = padding_mask & (sid_list[li] == 0)
    for li in range(n_layers):
        shifted = sid_list[li] + 1
        shifted[padding_mask] = 0
        inputs[f"{key_prefix}{li}_vals"] = shifted
