# -*- coding: utf-8 -*-
"""
文件名: residual_vq.py
创建日期: 2026-07-23
作者: yspang (yspang@tencent.com)
描述: RQ-VAE 模型学生模板文件。

    本文件为 Task1 (SID 训练) 的学生实现模板, 只保留 MLP 完整实现,
    需要学生自行完成以下三个核心模块:
        1. VectorQuantization  - 单层向量量化 (含 codebook 与 straight-through)
        2. ResidualVQ          - 多层残差量化 (逐层量化残差)
        3. RQVAE               - 完整的 Encoder + ResidualVQ + Decoder

    完成后, 将本文件重命名为 residual_vq.py (覆盖原文件),
    或在 tokenization/__init__.py 中改为从本文件导入即可训练。

参考背景:
    RQ-VAE (Residual Quantized VAE) 是主流的 Semantic ID 生成方法:
        Encoder: MLP, 把原始高维 embedding 压缩到隐空间
        Residual VQ: L 层向量量化, 每层量化上一层的残差
        Decoder: MLP, 从量化后的隐向量重建原始 embedding
    Loss = 重建 MSE + w * 平均量化 loss (commitment + codebook)
"""

from typing import Tuple

import torch
from torch.types import Tensor
from torch import nn
from torch.nn import functional as F

from utils import kmeans


# =============================================================================
# 【已提供】MLP: 多层感知机, 用作 Encoder / Decoder 的基础模块
# 学生无需修改, 直接使用即可
# =============================================================================
class MLP(nn.Module):
    """多层感知机 (Dropout -> Linear -> ReLU) x N, 末层不接激活。

    Args:
        layers:  各层通道数, 长度为 num_layers + 1
                 例如 [1536, 256, 128, 64] 表示 3 层线性
        dropout: 每个 Linear 前的 Dropout 概率
    """

    def __init__(self, layers: list, dropout: float = 0.0):
        super(MLP, self).__init__()

        convs = []
        for i in range(0, len(layers) - 1):
            convs.append(nn.Dropout(p=dropout))
            convs.append(nn.Linear(layers[i], layers[i + 1]))
            if i != len(layers) - 2:
                convs.append(nn.ReLU())

        self.mlp = nn.Sequential(*convs)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    module.bias.data.fill_(0.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


# =============================================================================
# 【待实现】VectorQuantization: 单层向量量化
# =============================================================================
class VectorQuantization(nn.Module):
    """单层向量量化 (Vector Quantization, VQ) 层。

    功能:
        输入连续向量 x -> 在 codebook 中找最近邻中心 -> 输出量化后的向量 + loss + 索引
        采用 straight-through estimator 使梯度可反传到 encoder。

    构造参数:
        codebook_size:  码本大小 K (中心向量个数)
        hid_channels:   每个中心向量的维度 D
        beta:           commitment loss 的权重 (VQ-VAE 原论文中通常取 0.25)

    需要维护的属性:
        self.centroids       -- 码本, 建议使用 nn.Embedding(K, D)
        self.is_initialized  -- 首次 forward (training) 时用 KMeans 初始化码本
        self.utilization     -- 每次 training forward 更新, 记录当前 batch 用到的 unique code 比例
    """

    def __init__(self, codebook_size: int, hid_channels: int, beta: float):
        super().__init__()
        # 保存超参
        self.codebook_size = codebook_size
        self.hid_channels = hid_channels
        self.beta = beta
        self.is_initialized = False
        self.utilization = None

        # 码本: 使用 nn.Embedding(K, D) 存储 K 个中心向量
        # 权重先 zero_, 首次 training forward 再用 KMeans 初始化
        self.centroids = nn.Embedding(codebook_size, hid_channels)
        self.centroids.weight.data.zero_()

    def init_emb(self, data: Tensor):
        """用 KMeans 在给定数据上初始化码本中心。

        Args:
            data: [B, D] 用于聚类的数据 (encoder 输出的 latent 或残差)
        """
        # 1. 调用 utils.kmeans 得到 [K, D] 的聚类中心
        centers = kmeans(data, self.codebook_size)
        # 2. 写回码本
        self.centroids.weight.data.copy_(centers)
        # 3. 标记为已初始化
        self.is_initialized = True

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: [B, D] 连续向量 (通常是 encoder 输出或残差)

        Returns:
            quantized: [B, D] 量化后的向量 (含 straight-through, 梯度回传到 x)
            loss:      标量, commitment_loss * beta + codebook_loss
            indices:   [B] 每个样本在码本中最近邻的下标 (long)
        """
        # Step 1. 若还未初始化且处于 training 模式, 用 KMeans 初始化码本
        if not self.is_initialized and self.training:
            self.init_emb(x)

        # Step 2. 计算 x 与码本每个中心的距离
        distances = torch.cdist(x, self.centroids.weight)   # [B, K]
        indices = torch.argmin(distances, dim=-1)            # [B]
        quantized = self.centroids(indices)                  # [B, D]

        # Step 3. 计算量化 loss
        commitment_loss = F.mse_loss(quantized.detach(), x)  # 让 encoder 靠近码本
        codebook_loss = F.mse_loss(quantized, x.detach())    # 让码本靠近 encoder
        loss = codebook_loss + self.beta * commitment_loss

        # Step 4. Straight-through estimator (关键!)
        quantized = x + (quantized - x).detach()

        # Step 5. 若 training, 更新 utilization
        if self.training:
            self.utilization = round(len(torch.unique(indices)) / self.codebook_size, 4)

        return quantized, loss, indices


# =============================================================================
# 【待实现】ResidualVQ: 多层残差向量量化
# =============================================================================
class ResidualVQ(nn.Module):
    """多层残差向量量化 (Residual Vector Quantization, RVQ)。

    原理:
        第 1 层: 直接对输入 x 做 VQ, 得到 quantized_1, residual_1 = x - quantized_1
        第 2 层: 对 residual_1 做 VQ, 得到 quantized_2, residual_2 = residual_1 - quantized_2
        ... 逐层量化残差 (共 num_codebooks 层)
        最终输出 = 各层 quantized 之和, 相当于对 x 的多层近似

    构造参数:
        codebook_size:  每层码本大小 K (本模板要求各层相同)
        num_codebooks:  层数 L
        hid_channels:   隐空间维度 D
        beta:           传递给每个 VectorQuantization 的 commitment 权重
    """

    def __init__(self, codebook_size: int, num_codebooks: int,
                 hid_channels: int, beta: float):
        super().__init__()
        # 保存码本大小供外部读取
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks

        # 用 nn.ModuleList 装 num_codebooks 个 VectorQuantization,
        # 命名为 self.vq_convs (rq_vae.py 会用到这个名字)
        self.vq_convs = nn.ModuleList([
            VectorQuantization(codebook_size, hid_channels, beta)
            for _ in range(num_codebooks)
        ])

    @property
    def utilization(self):
        """返回一个长度为 num_codebooks 的列表, 每个元素是对应层的 utilization (float)。"""
        return [vq.utilization for vq in self.vq_convs]

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: [B, D] 连续向量

        Returns:
            quantized_out:    [B, D] 各层 quantized 累加后的结果
            quantization_loss: 标量, 各层 VQ loss 的平均
            indices:          [B, L] 每个样本在每一层的 codebook 下标
        """
        # 逐层量化残差
        residual = x
        quantized_out = torch.zeros_like(x)
        token_indices = []
        quantization_loss = 0.0

        for vq in self.vq_convs:
            quantized, loss, indices = vq(residual)
            residual = residual - quantized
            quantized_out = quantized_out + quantized
            token_indices.append(indices)
            quantization_loss = quantization_loss + loss

        quantization_loss = quantization_loss / len(self.vq_convs)
        indices = torch.stack(token_indices, dim=-1)   # [B, L]
        return quantized_out, quantization_loss, indices


# =============================================================================
# 【待实现】RQVAE: 完整的 Residual-Quantized VAE
# =============================================================================
class RQVAE(nn.Module):
    """RQ-VAE = Encoder(MLP) + ResidualVQ + Decoder(MLP)。

    训练目标:
        loss = recon_loss + quant_loss_weight * quantization_loss

    构造参数:
        in_channels:         原始 embedding 维度 (例如 1536)
        hid_channels:        隐空间维度 (与码本向量维度一致, 例如 128)
        num_codebooks:       RVQ 层数 L
        codebook_size:       每层码本大小 K
        mlp_channels:        Encoder / Decoder 的隐藏层通道数列表, 如 [256, 128, 64]
                             最终 Encoder 通道为 [in_channels] + mlp_channels + [hid_channels]
                             Decoder 结构对称 (channels 反向)
        dropout:             MLP 中的 Dropout 概率
        quant_loss_weight:   量化 loss 的权重 (总 loss = recon + w * quant)
        enable_kmeans_init:  是否用 KMeans 初始化码本 (默认 True)
        kmeans_iters:        KMeans 迭代步数 (仅当 enable_kmeans_init=True 时使用)
        beta:                传递给 VectorQuantization 的 commitment 权重
        enable_norm:         预留开关 (是否对 encoder 输出做归一化); 本模板可以先忽略
    """

    def __init__(self,
                 in_channels: int,
                 hid_channels: int,
                 num_codebooks: int,
                 codebook_size: int,
                 mlp_channels: list = [256, 128, 64],
                 dropout: float = 0.0,
                 quant_loss_weight: float = 1.0,
                 enable_kmeans_init: bool = True,
                 kmeans_iters: int = 100,
                 beta: float = 0.25,
                 enable_norm: bool = False):
        super(RQVAE, self).__init__()
        # 1. 保存超参
        self.codebook_size = codebook_size
        self.quant_loss_weight = quant_loss_weight
        self.enable_norm = enable_norm
        self.enable_kmeans_init = enable_kmeans_init
        self.kmeans_iters = kmeans_iters

        # 2. 构造 Encoder / Decoder
        channels = [in_channels] + mlp_channels + [hid_channels]
        self.encoder = MLP(layers=channels, dropout=dropout)
        self.decoder = MLP(layers=channels[::-1], dropout=dropout)

        # 3. 构造 Residual VQ
        self.rq = ResidualVQ(codebook_size, num_codebooks, hid_channels, beta)

        # 4. 参数初始化
        self.reset_parameters()

    def reset_parameters(self):
        """重新初始化 Encoder / Decoder 参数 (码本会在 VQ 首次 forward 时用 KMeans 初始化)。"""
        self.encoder.reset_parameters()
        self.decoder.reset_parameters()

    @torch.no_grad()
    def init_codebook(self, init_feat: Tensor):
        """离线/一次性用 KMeans 初始化每一层的码本 (可选辅助方法)。

        与 VectorQuantization.init_emb 的差异:
            - init_emb 是"首次 training forward 时"自动触发的懒初始化
            - init_codebook 允许显式对整个模型跑一次初始化 (一般训练脚本不必调用)

        Args:
            init_feat: [B, in_channels] 用于初始化的样本 (通常抽取训练集一部分)
        """
        # 1. 编码得到 latent
        z = self.encoder(init_feat)
        # 2. 残差从 z 开始
        residual = z
        # 3. 逐层 KMeans 初始化码本
        for vq in self.rq.vq_convs:
            if not vq.is_initialized and self.enable_kmeans_init:
                centers = kmeans(residual, self.codebook_size, self.kmeans_iters)
                vq.centroids.weight.data.copy_(centers)
                quantized, _, _ = vq(residual)
                residual = residual - quantized
                vq.is_initialized = True

    @torch.no_grad()
    def get_indices(self, x: Tensor) -> Tensor:
        """给定原始 embedding, 返回其 SID 索引 (用于评估/推理)。

        Args:
            x: [B, in_channels]

        Returns:
            indices: [B, num_codebooks] 整数索引, 取值范围 [0, codebook_size - 1]
        """
        # 1. 通过 encoder 得到 latent
        z = self.encoder(x)
        # 2. 通过 self.rq 得到 indices ([B, L])
        _, _, indices = self.rq(z)
        return indices

    def get_utilization(self):
        """转发给 ResidualVQ 的 utilization, 供训练脚本打印。"""
        return self.rq.utilization

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        完整前向: encoder -> residual VQ -> decoder

        Args:
            x: [B, in_channels] 原始 embedding

        Returns:
            out:      [B, in_channels] 重建后的 embedding
            rq_loss:  标量, ResidualVQ 汇总的量化 loss
            indices:  [B, num_codebooks] 各层 codebook 下标
        """
        # 1. encoder 得到 latent
        z = self.encoder(x)
        # 2. 残差量化
        embd, rq_loss, indices = self.rq(z)
        # 3. decoder 重建
        out = self.decoder(embd)
        # 4. 返回
        return out, rq_loss, indices

    def compute_loss(self, x_recon: Tensor, x: Tensor,
                     loss_quant: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """训练时计算总 loss。

        Args:
            x_recon:    [B, in_channels] 模型重建结果
            x:          [B, in_channels] 原始输入
            loss_quant: 标量, ResidualVQ 返回的量化 loss

        Returns:
            loss_total: 总 loss (用于 backward)
            loss_recon: 重建 loss (仅用于日志)
            loss_quant: 量化 loss   (仅用于日志)
        """
        loss_recon = F.mse_loss(x_recon, x, reduction='mean')
        loss_total = loss_recon + self.quant_loss_weight * loss_quant
        return loss_total, loss_recon, loss_quant
