import inspect
from typing import Any, Dict, List, Optional


class EncoderConfig:
    """编码器配置类，用于存储和管理编码器的参数配置"""

    def __init__(self,
                 attention_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1):
        """
        初始化编码器配置

        Args:
             attention_dim: 注意力维度，默认为512
             num_heads: 注意力头数，默认为8
             num_layers: 编码器层数，默认为6
             dropout: Dropout概率，默认为0.1
        """
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

    @classmethod
    def from_dict(cls, encoder_params: Optional[Dict[str, Any]] = None, **kwargs) -> 'EncoderConfig':
        """
        从字典创建配置实例，字典中缺失的参数使用默认值

        Args:
            encoder_params: 包含编码器参数的字典，可以为None或空字典
            **kwargs: 额外的关键字参数，优先级高于encoder_params

        Returns:
            EncoderConfig 实例
        """
        # 合并参数：kwargs > encoder_params > 默认值
        params = {}

        # 使用类默认值作为基础
        signature = inspect.signature(cls.__init__)
        for param_name, param in signature.parameters.items():
            if param_name != 'self' and param.default != inspect.Parameter.empty:
                params[param_name] = param.default

        # 更新encoder_params中的值
        if encoder_params:
            if not isinstance(encoder_params, dict):
                raise TypeError(f"encoder_params 必须是字典类型，当前类型: {type(encoder_params)}")

            # 只更新有效的参数键
            valid_keys = ['attention_dim', 'num_heads', 'num_layers', 'dropout']
            for key in valid_keys:
                if key in encoder_params:
                    params[key] = encoder_params[key]

        # 最后用kwargs更新，确保最高优先级
        params.update(kwargs)

        # 创建实例
        return cls(**params)

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            'attention_dim': self.attention_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout
        }


class DecoderConfig:
    """解码器配置类，用于存储和管理解码器的参数配置"""

    def __init__(self,
                 attention_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1):
        """
        初始化解码器配置

        Args:
             attention_dim: 注意力维度，默认为512
             num_heads: 注意力头数，默认为8
             num_layers: 解码器层数，默认为6
             dropout: Dropout概率，默认为0.1
        """
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

    @classmethod
    def from_dict(cls, decoder_params: Optional[Dict[str, Any]] = None, **kwargs) -> 'DecoderConfig':
        """
        从字典创建配置实例，字典中缺失的参数使用默认值

        Args:
            decoder_params: 包含解码器参数的字典，可以为None或空字典
            **kwargs: 额外的关键字参数，优先级高于decoder_params

        Returns:
            DecoderConfig 实例
        """
        # 合并参数：kwargs > decoder_params > 默认值
        params = {}

        # 使用类默认值作为基础
        signature = inspect.signature(cls.__init__)
        for param_name, param in signature.parameters.items():
            if param_name != 'self' and param.default != inspect.Parameter.empty:
                params[param_name] = param.default

        # 更新decoder_params中的值
        if decoder_params:
            if not isinstance(decoder_params, dict):
                raise TypeError(f"decoder_params 必须是字典类型，当前类型: {type(decoder_params)}")

            # 只更新有效的参数键
            valid_keys = ['attention_dim', 'num_heads', 'num_layers', 'dropout']
            for key in valid_keys:
                if key in decoder_params:
                    params[key] = decoder_params[key]

        # 最后用kwargs更新，确保最高优先级
        params.update(kwargs)

        # 创建实例
        return cls(**params)

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            'attention_dim': self.attention_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout
        }


class GRConfig:
    """GR 模型配置类。

    参数按角色分为三组:

    [A] 框架强依赖: 学生的 HiGRModel 必须使用此值 (框架 / 数据 pipeline 会读取)
        - n_layers

    [B] 数据侧强关联: 值必须与数据 pipeline (framework.data_pipeline.build_inputs) 保持一致
        否则 tensor shape 不匹配会崩溃
        - codebook_size, embeddings_dim, max_seq_items

    [C] 参考实现专用: 仅供参考的 Transformer 实现 / beam search 使用
        学生若采用不同实现 (自定义 encoder / decoder / beam search / temperature 等),
        可完全无视这组字段, 不必读取或传递
        - codebook_embeddings_dim, codebook_embeddings_path
        - encoder_params, decoder_params
        - temperature
        - candidate_top_k, candidate_sampling_by_prob, top_k
    """

    def __init__(
            self,
            # ======== [A] 框架强依赖 ========
            n_layers: int = 3,

            # ======== [B] 数据侧强关联 ========
            codebook_size: List[int] = [256, 256, 256],
            embeddings_dim: int = 64,
            max_seq_items: int = 512,

            # ======== [C] 参考实现专用 (学生可无视) ========
            codebook_embeddings_dim: int = 128,
            codebook_embeddings_path: str = "/cfs/cfs-9112agqb/recall",
            encoder_params: Optional[Dict[str, Any]] = None,
            decoder_params: Optional[Dict[str, Any]] = None,
            temperature: float = 0.8,
            candidate_top_k: List[int] = [20, 20, 100],
            candidate_sampling_by_prob: bool = False,
            top_k: List[int] = [20, 20, 100],
    ):
        """
        初始化 GR 模型配置。

        Args:
            [A] 框架强依赖:
                n_layers: 码本层级 (学生 HiGRModel 必须使用此值)

            [B] 数据侧强关联:
                codebook_size: 码本大小列表, 长度必须等于 n_layers, 例如 [256, 256, 256]
                embeddings_dim: 输入特征 embedding 维度 (必须与 build_inputs 里的 embedding_dim 一致)
                max_seq_items: 序列 item 最大长度 (必须与 build_inputs 里 varlen 特征的 length 一致)

            [C] 参考实现专用 (学生可无视):
                codebook_embeddings_dim: 参考实现里推理返回 sid_embs 的维度
                codebook_embeddings_path: 码本 embedding 的 npy 路径 (当前实现未使用, 保留字段)
                encoder_params: 参考 encoder 参数字典
                decoder_params: 参考 decoder 参数字典
                temperature: CE loss / softmax 温度
                candidate_top_k: Beam search 每层候选池大小列表
                candidate_sampling_by_prob: 候选采样方式, True=按概率采样, False=按概率 top-k
                top_k: Beam search 每层保留 top-k 列表
        """
        # ======== [A] 框架强依赖 ========
        self.n_layers = n_layers

        # ======== [B] 数据侧强关联 ========
        self.codebook_size = codebook_size
        self.embeddings_dim = embeddings_dim
        self.max_seq_items = max_seq_items

        # ======== [C] 参考实现专用 (学生可无视) ========
        self.codebook_embeddings_dim = codebook_embeddings_dim
        self.codebook_embeddings_path = codebook_embeddings_path
        self.temperature = temperature
        self.candidate_top_k = candidate_top_k
        self.candidate_sampling_by_prob = candidate_sampling_by_prob
        self.top_k = top_k
        # 参考 encoder / decoder 子配置
        self.encoder = EncoderConfig.from_dict(encoder_params)
        self.decoder = DecoderConfig.from_dict(decoder_params)

    @classmethod
    def from_dict(cls, config_dict: Optional[Dict[str, Any]] = None, **kwargs) -> 'GRConfig':
        """
        从字典创建配置实例

        Args:
            config_dict: 包含GR模型参数的字典，可以为None或空字典
            **kwargs: 额外的关键字参数，优先级高于config_dict

        Returns:
            GRConfig 实例
        """
        # 合并参数：kwargs > config_dict > 默认值
        params = {}

        # 使用类默认值作为基础
        signature = inspect.signature(cls.__init__)
        for param_name, param in signature.parameters.items():
            if param_name != 'self' and param.default != inspect.Parameter.empty:
                params[param_name] = param.default

        # 更新config_dict中的值
        if config_dict:
            if not isinstance(config_dict, dict):
                raise TypeError(f"config_dict 必须是字典类型，当前类型: {type(config_dict)}")

            # 只更新有效的参数键
            valid_keys = [
                'codebook_size', 'n_layers', 'codebook_embeddings_dim', 'codebook_embeddings_path', 'embeddings_dim',
                'max_seq_items', 'encoder_params', 'decoder_params', 'temperature',
                'candidate_top_k', 'candidate_sampling_by_prob', 'top_k',
            ]
            for key in valid_keys:
                if key in config_dict:
                    params[key] = config_dict[key]

        # 最后用kwargs更新，确保最高优先级
        params.update(kwargs)

        # 创建实例
        return cls(**params)

    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            'codebook_size': self.codebook_size,
            'n_layers': self.n_layers,
            'codebook_embeddings_dim': self.codebook_embeddings_dim,
            'codebook_embeddings_path': self.codebook_embeddings_path,
            'embeddings_dim': self.embeddings_dim,
            'max_seq_items': self.max_seq_items,
            'encoder_params': self.encoder.to_dict(),
            'decoder_params': self.decoder.to_dict(),
            'temperature': self.temperature,
            'candidate_top_k': self.candidate_top_k,
            'candidate_sampling_by_prob': self.candidate_sampling_by_prob,
            'top_k': self.top_k,
        }
