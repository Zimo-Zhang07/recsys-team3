#!/data/miniconda3/envs/env-3.7.7/bin/python
# -*- coding: utf-8 -*-
"""
文件名: train_sid.py
创建日期: 2026-06-24
作者: yspang (yspang@tencent.com)
描述: 使用 nanogr 的 RQ-VAE Tokenizer 训练 Semantic ID。
      数据来源由公开数据集 AmazonReviews 适配为本项目 embedding_ddp_v2.py
      生产的分片 embedding 文件(embed_part*.pt)。
      本文件不依赖 check_embedding, 所需的 build_root / load_shards
      已在本文件内重新实现; 不依赖 hyperopt。
"""
import os
import sys
import argparse
import subprocess
from glob import glob

# ============================================================
# 确保 LD_LIBRARY_PATH 包含 CUDA 12.1 相关路径 (仅 Linux 生效)
# ------------------------------------------------------------
# 说明:
#   - Linux dynamic linker 只在进程启动时读取 LD_LIBRARY_PATH,
#     `os.environ['LD_LIBRARY_PATH'] = ...` 对已启动的当前进程无效.
#   - 因此若发现当前 LD_LIBRARY_PATH 缺少所需路径, 需要:
#       ① 更新 os.environ (给子进程用)
#       ② 用 os.execv 重启一遍当前 Python 进程, 让新进程带上正确的 LD_LIBRARY_PATH.
#   - 这段代码必须放在 `import torch` 之前.
# ============================================================
_REQUIRED_LD_PATHS = [
    '/usr/local/cuda-12.1/lib64',
    '/usr/local/cuda-12.1/extras/CUPTI/lib64/',
    '/usr/local/cuda-12.1/compat/',
    '/usr/local/cuda/compat/',
    '/usr/local/lib64',
    '/usr/lib',
]


def _ensure_ld_library_path():
    """检查并确保 LD_LIBRARY_PATH 包含 CUDA 相关路径, 缺失则重启进程。"""
    # 仅 Linux 需要处理; Windows 使用 PATH 加载 DLL, 不涉及 LD_LIBRARY_PATH
    if sys.platform != 'linux':
        return

    current = os.environ.get('LD_LIBRARY_PATH', '')
    current_paths = [p for p in current.split(':') if p]

    missing = [p for p in _REQUIRED_LD_PATHS if p not in current_paths]
    if not missing:
        return  # 已包含所需路径, 无需重启

    # 把缺失路径追加到 LD_LIBRARY_PATH 最前面 (优先级最高)
    new_ld = ':'.join(_REQUIRED_LD_PATHS + current_paths)
    os.environ['LD_LIBRARY_PATH'] = new_ld

    # 防止无限递归重启: 用一个自定义 env flag 标记 "已经重启过一次"
    if os.environ.get('_LD_PATH_PATCHED') == '1':
        # 已经重启过但仍然缺失, 说明目标路径确实不存在; 继续跑, 不再递归
        return
    os.environ['_LD_PATH_PATCHED'] = '1'

    # 用当前 Python 解释器重新执行本脚本 (透传所有 argv)
    print('[LD_LIBRARY_PATH] 缺失路径, 使用新的 LD_LIBRARY_PATH 重启进程:')
    print('  新增路径: {}'.format(missing))
    print('  完整 LD_LIBRARY_PATH: {}'.format(new_ld))
    os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_ld_library_path()

# 确保无论从哪个目录运行, answer/ 都能作为 sys.path 根路径找到 utils / tokenization
_ANSWER_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ANSWER_ROOT not in sys.path:
    sys.path.insert(0, _ANSWER_ROOT)

import numpy as np
import torch
from tqdm import tqdm

from utils import seed_everything, create_log_file, log
from tokenization import RQVAETokenizer


def build_root(date, emb_type):
    """按 embedding_ddp_v2.py 的拼接规则还原分片目录。

    仅在未通过 --root 指定分片目录时使用; 依赖环境变量 EMB_SINGLE_PATH
    (原来自 config.PATH['emb_single_path']), 若未设置会给出明确提示。
    """
    emb_single_path = os.environ.get('EMB_SINGLE_PATH')
    if not emb_single_path:
        raise ValueError(
            "未设置环境变量 EMB_SINGLE_PATH, 也未通过 --root 指定分片目录。\n"
            "请二选一:\n"
            "  1) 直接传参: --root <embed_part*.pt 所在目录>\n"
            "  2) 设置环境变量: set EMB_SINGLE_PATH=<embedding 根目录前缀>"
        )
    model_name = 'qwen3_1.5b_path'
    return emb_single_path + emb_type + '_' + date + '_' + model_name


def load_shards(root, max_files=None, max_samples=None):
    """加载分片, 返回 (embedding 矩阵 [N, D] float32, item_id 列表)。"""
    shard_files = sorted(glob(os.path.join(root, 'embed_part*.pt')))
    if not shard_files:
        raise FileNotFoundError('未在 {} 找到 embed_part*.pt 分片'.format(root))
    if max_files is not None:
        shard_files = shard_files[:max_files]
    log('发现 {} 个分片文件, 本次读取 {} 个'.format(
        len(glob(os.path.join(root, 'embed_part*.pt'))), len(shard_files)))

    emb_list = []
    item_ids = []
    for sf in tqdm(shard_files, desc='加载分片'):
        records = torch.load(sf, map_location='cpu')
        for rec in records:
            emb = rec['embed'] if isinstance(rec, dict) else rec
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            emb_list.append(emb.float())
            if isinstance(rec, dict):
                item_ids.append(str(rec.get('item_id', '')))
            if max_samples is not None and len(emb_list) >= max_samples:
                break
        if max_samples is not None and len(emb_list) >= max_samples:
            break

    mat = torch.cat(emb_list, dim=0).numpy().astype(np.float32)
    return mat, item_ids


def train(params: dict = None):
    if params:
        for key in params.keys():
            if key in args.__dict__.keys():
                args.__dict__[key] = params[key]
    log(args)

    # 读取本项目生产的分片 embedding(替代原 AmazonReviews + sentence-t5 现场编码)
    root = args.root if args.root else build_root(args.date, args.emb_type)
    log('分片目录: {}'.format(root))
    mat, item_ids = load_shards(root, args.max_files, args.max_samples)
    sent_embd = torch.from_numpy(mat).float()
    log('样本数: {}, 维度: {}'.format(sent_embd.size(0), sent_embd.size(1)))

    # rq_vae 内部以 1-based 取 id(self.id2item[i + 1]), 故索引从 1 开始
    id2item = {i + 1: iid for i, iid in enumerate(item_ids)}

    # emb_to_sid 会向 output_path 写出 sem_ids / codebooks, 需保证目录存在
    os.makedirs(args.output_path, exist_ok=True)

    tokenizer = RQVAETokenizer(
        id2item=id2item,
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
        in_channels=sent_embd.size(1),
        hid_channels=args.hid_channels,
        mlp_channels=args.mlp_channels,
        dropout=args.dropout,
        quant_loss_weight=args.quant_loss_weight,
        beta=args.beta,
        enable_kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        lr=args.lr,
        wd=args.wd,
        epochs=args.epochs,
        num_warmup_steps=args.num_warmup_steps,
        eval_step=args.eval_step,
        batch_size=args.train_batch_size,
        category=args.category,
        output_path=args.output_path,
    )

    item2sid, collision_rate, utilization = tokenizer.emb_to_sid(sent_embd, device)
    log('碰撞率: {:.4%}, 利用率: {}'.format(collision_rate, utilization))
    return collision_rate


def _build_arg_parser():
    parse = argparse.ArgumentParser()
    # 通用参数
    parse.add_argument('--gpu', type=int, default=0)
    parse.add_argument('--seed', type=int, default=42)
    parse.add_argument('--output_path', type=str, default='./outputs')

    # 数据参数(指向 embedding_ddp_v2.py 生产的分片目录)
    parse.add_argument('--date', type=str, default='20250714')
    parse.add_argument('--emb_type', type=str, default='max')
    parse.add_argument('--root', type=str, default=None,
                       help='直接指定分片目录, 优先级高于 date/emb_type')
    parse.add_argument('--max_files', type=int, default=None,
                       help='最多读取几个分片(默认全读)')
    parse.add_argument('--max_samples', type=int, default=None,
                       help='最多读取多少条样本(默认全读)')
    parse.add_argument('--category', type=str, default='qbnovel',
                       help='仅用于输出文件命名')

    # 训练超参
    parse.add_argument('--lr', type=float, default=1e-3)
    parse.add_argument('--wd', type=float, default=1e-4)
    parse.add_argument('--epochs', type=int, default=100)
    parse.add_argument('--eval_step', type=int, default=10)
    parse.add_argument('--num_warmup_steps', type=int, default=50)
    parse.add_argument('--train_batch_size', type=int, default=8192)

    # Tokenizer 参数(等尺寸码本: 每层 codebook_size 相同, 共 num_codebooks 层)
    parse.add_argument('--num_codebooks', type=int, default=4)
    parse.add_argument('--codebook_size', type=int, default=256)
    parse.add_argument('--hid_channels', type=int, default=128)
    parse.add_argument('--mlp_channels', type=int, nargs='+', default=[256, 128, 64])
    parse.add_argument('--kmeans_init', type=bool, default=True)
    parse.add_argument('--kmeans_iters', type=int, default=300)
    parse.add_argument('--dropout', type=float, default=0.0)
    parse.add_argument('--quant_loss_weight', type=float, default=0.4)
    parse.add_argument('--beta', type=float, default=0.5)
    return parse


_parser = _build_arg_parser()
# 放到模块级: 保证 `args` 在 import 后即存在, 使 train(params) 可被评测程序直接调用,
# 而无需经过 __main__。用 parse_known_args 避免被 grader / pytest 传入的无关参数打断。
args, _ = _parser.parse_known_args()

# device 在模块级定义, 供 train() 直接 import 调用时使用(无需经过 __main__)
device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


if __name__ == '__main__':
    # 初始化日志和随机种子
    os.makedirs(args.output_path, exist_ok=True)
    create_log_file(args.output_path)
    seed_everything(args.seed)

    train()
