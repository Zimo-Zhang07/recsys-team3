"""
文件名: embedding.py
描述: SID Embedding 与用户 Embedding 模块。
    - GRSemIdEmbedder: 语义 ID 嵌入器
    - GRUserEmbedder:  用户静态画像嵌入器

注: 本文件由原 modules/embedding/sid_embedder.py + user_embedder.py 合并而来,
    内部逻辑保持不变, 仅做结构扁平化。
"""

from typing import Dict, List, Optional

import torch
from torch import nn, Tensor


class GRSemIdEmbedder(nn.Module):
    """
    语义ID嵌入器

    将多层语义ID通过独立的Embedding层嵌入，然后交错合并
    输入: [layer0_ids, layer1_ids, layer2_ids]  # 每个形状为 [batch_size, seq_len]
    输出: 交错后的嵌入 [batch_size, seq_len * n_layers, emb_dim]
    示例: 假设有3层，每个层有3个时间步
         输出顺序: [layer0_t0, layer1_t0, layer2_t0, layer0_t1, layer1_t1, layer2_t1, ...]
    """
    def __init__(self, num_embeddings: List[int], sem_ids_dim: int, embeddings_dim: int):
        """
       初始化语义ID嵌入器

       Args:
           num_embeddings: 码本大小列表(codebook_size)，每层可以不同，例如 [2048, 512, 256]
           sem_ids_dim: 码本层数量(n_layers)，一般为3
           embeddings_dim: 嵌入维度，一般为64或128
       """
        super().__init__()
        # 如果传入的是单个整数，转换为列表（向后兼容）
        if isinstance(num_embeddings, int):
            num_embeddings = [num_embeddings] * sem_ids_dim

        if not isinstance(num_embeddings, list):
            raise TypeError(f"num_embeddings 必须是整数或列表，当前类型: {type(num_embeddings)}")

        if len(num_embeddings) != sem_ids_dim:
            raise ValueError(f"num_embeddings 列表长度 ({len(num_embeddings)}) 必须等于 sem_ids_dim ({sem_ids_dim})")

        self.num_embeddings = num_embeddings
        self.sem_ids_dim = sem_ids_dim
        self.embeddings_dim = embeddings_dim

        # 词汇表大小为 num_embeddings[i] + 1，额外的1用于padding
        # padding_idx=0 表示索引0对应全零向量, 在无量中padding值为0
        self.sid_embs = nn.ModuleList([
            nn.Embedding(
                num_embeddings=num_embeddings[i] + 1,
                embedding_dim=embeddings_dim,
                padding_idx=0
            ) for i in range(sem_ids_dim)
        ])

    def forward(self, sid_inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播

        Args:
            sid_inputs: 语义ID输入列表，长度为 sem_ids_dim
                       每个元素形状为 [batch_size, seq_len]
                       值为0表示padding，其他值为有效的语义ID

        Returns:
            sid_embs: 交错后的语义ID嵌入
                      形状为 [batch_size, seq_len * sem_ids_dim, embeddings_dim]
        """
        # 1. 分别通过各自的Embedding层获取嵌入
        # 每个嵌入形状: [batch_size, seq_len, embeddings_dim]
        sid_emb_list = [
            emb_layer(input_tensor)
            for input_tensor, emb_layer in zip(sid_inputs, self.sid_embs)
        ]
        # # debug,确保所有值在[0, num_embeddings[i]]，每层使用对应的codebook大小
        # sid_emb_list = [
        #     emb_layer(torch.clamp(input_tensor, min=0, max=self.num_embeddings[i]))
        #     for i, (input_tensor, emb_layer) in enumerate(zip(sid_inputs, self.sid_embs))
        # ]

        # 直接concat是错误的，会生成 [sid0_0, sid0_1, ..., sid0_N, sid1_0, sid1_1, ..., sid1_N, sid2_0, sid2_1, ..., sid2_N, ...]
        # sid_embs = torch.cat(sid_emb_list, dim=1)  # [batch_size, seq_len * n_layers, embeddings_dim]

        # 2. 将各层嵌入堆叠在一起
        sid_emb_stacked = torch.stack(sid_emb_list, dim=1)  # [batch_size, n_layers, seq_len, embeddings_dim]

        # 3. 调整维度顺序以实现交错, 第1维和第2维进行转置
        sid_emb_transposed = sid_emb_stacked.permute(0, 2, 1, 3)    # [batch_size, seq_len, n_layers, embeddings_dim]

        # 4. 重塑形状以展平时间步和层维度
        batch_size, seq_len, n_layers, emb_dim = sid_emb_transposed.shape
        sid_embs = sid_emb_transposed.reshape(batch_size, seq_len * n_layers, emb_dim)  # [batch_size, seq_len * n_layers, embeddings_dim]

        return sid_embs

    def get_embedding_layer(self, layer_idx: int) -> nn.Embedding:
        """
        获取指定层的Embedding层

        Args:
            layer_idx: 层索引，0-based

        Returns:
            对应层的Embedding模块
        """
        if layer_idx < 0 or layer_idx >= self.sem_ids_dim:
            raise IndexError(f"层索引 {layer_idx} 超出范围 [0, {self.sem_ids_dim - 1}]")
        return self.sid_embs[layer_idx]

    def embed_with_layer(self, tensor: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """
        使用指定层的Embedding层对输入tensor进行嵌入

        Args:
            tensor: 输入索引tensor，形状为 [*]
                    通常为 [batch_size, seq_len] 或类似形状
                    值为0表示padding，其他值为有效的语义ID
            layer_idx: 层索引，0-based

        Returns:
            embedded_tensor: 嵌入后的tensor
                            形状为 [*, embeddings_dim]

        Examples:
            >>> embedder = GRSemIdEmbedder(num_embeddings=256, sem_ids_dim=3, embeddings_dim=128)
            >>> # 输入形状为 [batch_size, seq_len]
            >>> indices = torch.tensor([[1, 2, 3], [4, 5, 6]])
            >>> result = embedder.embed_with_layer(indices, layer_idx=0)
            >>> print(result.shape)  # torch.Size([2, 3, 128])

            >>> # 也可以处理其他形状
            >>> indices_flat = torch.tensor([1, 2, 3, 4])
            >>> result_flat = embedder.embed_with_layer(indices_flat, layer_idx=1)
            >>> print(result_flat.shape)  # torch.Size([4, 128])

            >>> # 处理空序列
            >>> indices_empty = torch.zeros(4, 0, dtype=torch.long)
            >>> result_empty = embedder.embed_with_layer(indices_empty, layer_idx=2)
            >>> print(result_empty.shape)  # torch.Size([4, 0, 128])
        """
        if layer_idx < 0 or layer_idx >= self.sem_ids_dim:
            raise IndexError(f"层索引 {layer_idx} 超出范围 [0, {self.sem_ids_dim - 1}]")

        # 使用指定层的Embedding层
        return self.sid_embs[layer_idx](tensor)

    def embed_with_layers_by_column(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        根据输入tensor的第二维度，将不同列分配给不同的Embedding层

        Args:
            tensor: 输入索引tensor，形状为 [batch_size, n_columns]
                    值为0表示padding，其他值为有效的语义ID
                    n_columns 可以 <= sem_ids_dim

        Returns:
            embedded_tensor: 嵌入后的tensor
                            形状为 [batch_size, n_columns, embeddings_dim]

        Examples:
            >>> embedder = GRSemIdEmbedder(num_embeddings=256, sem_ids_dim=4, embeddings_dim=128)

            >>> # 输入形状为 [batch_size, 1] - 只使用第一个Embedding层
            >>> tensor_1col = torch.tensor([[1], [2], [3]])  # shape: [3, 1]
            >>> result_1col = embedder.embed_with_layers_by_column(tensor_1col)
            >>> print(result_1col.shape)  # torch.Size([3, 1, 128])

            >>> # 输入形状为 [batch_size, 3] - 分别使用前三个Embedding层
            >>> tensor_3col = torch.tensor([[1, 2, 3], [4, 5, 6]])  # shape: [2, 3]
            >>> result_3col = embedder.embed_with_layers_by_column(tensor_3col)
            >>> print(result_3col.shape)  # torch.Size([2, 3, 128])

            >>> # 输入形状为 [batch_size, 4] - 分别使用四个Embedding层
            >>> tensor_4col = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])  # shape: [2, 4]
            >>> result_4col = embedder.embed_with_layers_by_column(tensor_4col)
            >>> print(result_4col.shape)  # torch.Size([2, 4, 128])

            >>> # 如果输入列数大于Embedding层数，会循环使用
            >>> tensor_5col = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])  # shape: [2, 5]
            >>> result_5col = embedder.embed_with_layers_by_column(tensor_5col)
            >>> # 第5列会循环使用第1个Embedding层 (5 % 4 = 1)
            >>> print(result_5col.shape)  # torch.Size([2, 5, 128])
        """
        batch_size, n_columns = tensor.shape

        # 为每一列分配Embedding层
        embedded_columns = []

        for col_idx in range(n_columns):
            # 获取当前列的数据
            current_column = tensor[:, col_idx]  # [batch_size]
            # 确定使用哪个Embedding层，如果列数超过sem_ids_dim，则循环使用
            layer_idx = col_idx % self.sem_ids_dim
            # 通过对应的Embedding层获取嵌入
            col_embedded = self.sid_embs[layer_idx](current_column).unsqueeze(1)  # [batch_size, 1, embeddings_dim]

            embedded_columns.append(col_embedded)
        # 将所有列的嵌入拼接起来
        embedded_tensor = torch.cat(embedded_columns, dim=1)  #  [batch_size, n_columns, embeddings_dim]

        return embedded_tensor


class GRUserEmbedder(nn.Module):
    """
    用户嵌入器

    将所有用户属性向量合并后通过一个线性层映射到指定维度
    """

    def __init__(
            self,
            attribute_names: Optional[List[str]] = None,
            input_dim: int = 256,
            output_dim: int = 256,
            output_activation: Optional[str] = None,
            dropout_rate: float = 0.0,
            use_bias: bool = False
    ) -> None:
        """
        初始化用户嵌入器

        Args:
            attribute_names: 用户属性名称列表，如果为None则自动从输入中推断
            input_dim: 输入维度
            output_dim: 最终输出维度
            output_activation: 激活函数类型，可选 'relu', 'tanh', 'sigmoid', 'leaky_relu', 'gelu' 或 None
            dropout_rate: Dropout比率
            use_bias: 是否使用偏置
        """
        super().__init__()
        self.attribute_names = attribute_names
        self.output_activation = output_activation
        self.dropout_rate = dropout_rate

        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=use_bias)
        )
        self.activation = None
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # 根据激活函数类型设置
        if output_activation:
            if output_activation.lower() == 'relu':
                self.activation = nn.ReLU()
            elif output_activation.lower() == 'tanh':
                self.activation = nn.Tanh()
            elif output_activation.lower() == 'sigmoid':
                self.activation = nn.Sigmoid()
            elif output_activation.lower() == 'leaky_relu':
                self.activation = nn.LeakyReLU(0.1)
            elif output_activation.lower() == 'gelu':
                self.activation = nn.GELU()
            else:
                raise ValueError(f"不支持的激活函数: {output_activation}")

    def forward(self, inputs: Dict[str, Tensor]) -> Tensor:
        """
        前向传播

        Args:
            inputs: 输入字典，包含各种用户属性
                每个属性形状应为 [B, D]

        Returns:
            embedded: 嵌入后的用户表示 [B, output_dim]
        """
        # 1. 如果没有指定属性名称，从输入中推断
        if self.attribute_names is None:
            self.attribute_names = list(inputs.keys())

        # 2. 收集所有属性向量
        attribute_tensors = []
        print(f"\n=== Attribute Names (self.attribute_names) ===")
        print(f"Total attributes: {len(self.attribute_names)}")
        print(f"Attribute list: {self.attribute_names}\n")

        for attr_name in self.attribute_names:
            if attr_name not in inputs:
                raise KeyError(f"Attribute '{attr_name}' not found in inputs. "
                               f"Available keys: {list(inputs.keys())}")

            attr_tensor = inputs[attr_name]  # [B, D]
            print(f"Attribute: {attr_name}, Tensor shape: {attr_tensor.shape}")
            attribute_tensors.append(attr_tensor)

        # 3. 合并所有属性向量
        concatenated = torch.cat(attribute_tensors, dim=-1)  # [B, D * num_attributes]

        # 4. 线性映射
        projected = self.projection(concatenated)

        # 5. 激活函数
        if self.activation:
            projected = self.activation(projected)

        # 6. Dropout
        output = self.dropout(projected)

        return output
