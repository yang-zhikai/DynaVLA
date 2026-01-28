"""Implementations of various action heads, which serve as alternatives to VLM sequential token prediction."""

import math

import numpy as np
import torch
import torch.nn as nn


class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x


class MLPResNet(nn.Module):
    """MLP with residual connection blocks."""
    def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_resnet_blocks.append(MLPResNetBlock(dim=hidden_dim))
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)
        x = self.layer_norm1(x)  # shape: (batch_size, input_dim)
        x = self.fc1(x)  # shape: (batch_size, hidden_dim)
        x = self.relu(x)  # shape: (batch_size, hidden_dim)
        for block in self.mlp_resnet_blocks:
            x = block(x)  # shape: (batch_size, hidden_dim)
        x = self.layer_norm2(x)  # shape: (batch_size, hidden_dim)
        x = self.fc2(x)  # shape: (batch_size, output_dim)
        return x


class L1RegressionActionHead(nn.Module):
    """Simple MLP-based action head that generates continuous actions via L1 regression."""
    def __init__(
        self,
        input_dim=4096,
        hidden_dim=4096,
        action_dim=8,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.model = MLPResNet(
            num_blocks=2, input_dim=input_dim, hidden_dim=hidden_dim, output_dim=action_dim
        )

    def forward(self, actions_hidden_states):
        # actions_hidden_states: last hidden states of Transformer corresponding to action tokens in sequence
        # - shape: (batch_size, chunk_len * action_dim, hidden_dim)
        # ground_truth_actions: ground-truth actions
    
        action = self.model(actions_hidden_states)
        return action


import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    注入有关序列中 token 相对或绝对位置的信息。
    位置编码与 embedding 具有相同的维度，因此可以将两者相加。
    这里我们使用不同频率的 sin 和 cos 函数。
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        
        # 偶数索引使用 sin，奇数索引使用 cos
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        # 将 pe 注册为 buffer，这样它就不会被视为模型参数，但会随模型移动（例如 .to(device)）
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: 形状为 [batch_size, seq_len, embedding_dim] 的张量
        """
        # x.size(1) 是序列长度
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CausalActionModel(nn.Module):
    """
    使用因果自注意力对动作序列进行建模，并输出一个固定大小的表征。
    """
    def __init__(self, action_dim: int, hidden_size: int, num_layers: int, nhead: int, dropout: float = 0.1):
        """
        初始化模型。

        参数:
        - action_dim (int): 输入动作向量的维度。
        - hidden_size (int): Transformer 模型内部的工作维度。
        - num_layers (int): Transformer Decoder 层的数量。
        - nhead (int): 多头注意力机制中的头数。hidden_size 必须能被 nhead 整除。
        - dropout (float): Dropout 的比率。
        """
        super().__init__()
        if hidden_size % nhead != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) 必须能够被 nhead ({nhead}) 整除。"
            )

        self.hidden_size = hidden_size
        
        # 1. 输入线性映射层
        self.input_proj = nn.Linear(action_dim, hidden_size)

        # 2. 位置编码
        self.pos_encoder = PositionalEncoding(hidden_size, dropout)

        # 3. Transformer Decoder
        #    我们使用 TransformerDecoderLayer 来构建一个完整的 Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 4, # 标准配置
            dropout=dropout,
            batch_first=True  # 非常重要，确保输入/输出形状为 [bs, seq_len, dim]
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 4. 最后的层归一化（可选，但通常有益）
        self.final_norm = nn.LayerNorm(hidden_size)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """
        生成一个上三角矩阵的掩码，用于实现因果注意力。
        值为 -inf 的位置将被忽略，值为 0.0 的位置将被保留。
        """
        mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数。

        参数:
        - x (torch.Tensor): 输入的动作序列，形状为 [bs, chunk_size, action_dim]。

        返回:
        - torch.Tensor: 整个序列的聚合表征，形状为 [bs, hidden_size]。
        """
        bs, chunk_size, _ = x.shape
        device = x.device

        # 1. 输入映射: [bs, chunk_size, action_dim] -> [bs, chunk_size, hidden_size]
        x_proj = self.input_proj(x)
        
        # 2. 添加位置编码
        x_pos = self.pos_encoder(x_proj)

        # 3. 生成因果注意力掩码
        #    形状为 [chunk_size, chunk_size]
        causal_mask = self._generate_square_subsequent_mask(chunk_size, device)

        # 4. 通过 Transformer Decoder
        #    对于纯自注意力，tgt 和 memory 是相同的。
        #    tgt_mask 用于确保自注意力的因果性。
        output, weight = self.transformer_decoder(
            tgt=x_pos, 
            memory=x_pos,  # 在自注意力场景下，memory 等于 tgt
            tgt_mask=causal_mask,
            memory_mask=None # memory mask 不需要，因为我们是自注意力
        )
        # output 形状: [bs, chunk_size, hidden_size]
        
        output = self.final_norm(output)

        # 5. 提取最后一个时间步的输出作为序列的最终表征
        #    output[:, -1, :] 的形状是 [bs, hidden_size]
        final_representation = output[:, -1, :]
        
        return final_representation


class MeanPoolingAction(nn.Module):
    """
    使用因果自注意力对动作序列进行建模，并输出一个固定大小的表征。
    """
    def __init__(self, action_dim: int, hidden_size: int):
        """
        初始化模型。

        参数:
        - action_dim (int): 输入动作向量的维度。
        - hidden_size (int): Transformer 模型内部的工作维度。
        - num_layers (int): Transformer Decoder 层的数量。
        - nhead (int): 多头注意力机制中的头数。hidden_size 必须能被 nhead 整除。
        - dropout (float): Dropout 的比率。
        """
        super().__init__()

        # 1. 输入线性映射层
        self.input_proj = nn.Linear(action_dim, hidden_size)

        # 4. 最后的层归一化（可选，但通常有益）
        self.final_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        action_emb = self.input_proj(x)  # [B, L, H]
        action_emb = torch.mean(action_emb, dim=1)  # [B, H]
        action_emb = self.final_norm(action_emb)  # [B, H]
        return action_emb

# import torch
# import torch.nn as nn

# # 导入官方 Mamba 模块

# from mamba_ssm import Mamba

class MambaBlock(nn.Module):
    """
    标准的 Mamba 残差块：
    Input -> Norm -> Mamba -> Add -> Output
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        
        # 使用官方高度优化的 Mamba 实现
        self.mamba = Mamba(
            d_model=d_model,    # Model dimension (D)
            d_state=d_state,    # SSM state expansion (N)
            d_conv=d_conv,      # Local convolution width
            expand=expand,      # Block expansion factor (E)
        )

    def forward(self, x):
        # Mamba 官方推荐 Pre-Norm 结构
        # x: [Batch, Length, Dim]
        residual = x
        x = self.norm(x)
        x = self.mamba(x)
        return residual + x


class HASSM(nn.Module):
    """
    State-Space Historical Dynamics Module (Official Mamba Version)
    输入: [Batch, Chunk_Size, Action_Dim]
    输出: [Batch, Embedding_Dim]
    """
    def __init__(self, action_dim, embedding_dim, d_state=16, num_layers=1):
        super().__init__()
        if Mamba is None:
            raise ImportError("mamba_ssm library is not installed.")

        self.action_dim = action_dim
        self.embedding_dim = embedding_dim

        # 1. 动作特征映射 (Input Projection)
        self.input_proj = nn.Linear(action_dim, embedding_dim)

        # 2. Mamba Backbone
        # 堆叠多个 Mamba Block
        self.layers = nn.ModuleList([
            MambaBlock(d_model=embedding_dim, d_state=d_state)
            for _ in range(num_layers)
        ])
        
        # 3. 最终归一化 (Final Norm)
        # Mamba 架构通常在最后加一层 Norm 以稳定输出特征
        self.norm_f = nn.LayerNorm(embedding_dim)

    def forward(self, history_actions):
        """
        Args:
            history_actions: [Batch, Chunk_Size, Action_Dim]
        Returns:
            context_vector: [Batch, Embedding_Dim]
        """
        # A. 线性映射到隐空间
        x = self.input_proj(history_actions).contiguous() # [B, L, E]

        # B. 通过 Mamba 层进行时序建模
        for layer in self.layers:
            x = layer(x) # [B, L, E]

        # C. 最终归一化
        x = self.norm_f(x)

        # D. 提取最后一个时间步的特征 (Last Token Aggregation)
        # SSM 的最后一个状态包含了整个序列的压缩信息
        last_state = x[:, -1, :] # [Batch, Embedding_Dim]

        return last_state

import numpy as np
import pickle

class ActionNormalizer:
    def __init__(self, method='min_max', epsilon=1e-5):
        """
        初始化归一化器
        
        Args:
            method: 'min_max' (映射到 -1~1) 或 'z_score' (均值0方差1)
            epsilon: 防止除以零的微小数值
        """
        assert method in ['min_max', 'z_score'], "Method must be 'min_max' or 'z_score'"
        self.method = method
        self.epsilon = epsilon
        self.stats = {}
        self.fitted = False

    def fit(self, data):
        """
        从训练数据中计算统计量 (Min/Max 或 Mean/Std)
        
        Args:
            data: numpy array, shape [N_samples, action_dim]
                  或者是 [N_episodes, seq_len, action_dim]
        """
        data = np.array(data)
        
        # 如果数据是 3D 的 (Batch, Seq, Dim)，展平前两个维度以便计算
        if data.ndim == 3:
            data = data.reshape(-1, data.shape[-1])
            
        if self.method == 'min_max':
            self.stats['min'] = np.min(data, axis=0)
            self.stats['max'] = np.max(data, axis=0)
        elif self.method == 'z_score':
            self.stats['mean'] = np.mean(data, axis=0)
            self.stats['std'] = np.std(data, axis=0)
        
        self.fitted = True
        print(f"[{self.method}] Normalizer fitted. Action Dim: {data.shape[1]}")

    def normalize(self, action):
        """
        正向归一化: Real World -> Network Input
        """
        if not self.fitted:
            raise ValueError("Normalizer not fitted! Call fit() or load_stats() first.")
        
        action = np.array(action)
        
        if self.method == 'min_max':
            # 公式: 2 * (x - min) / (max - min) - 1
            # 结果范围: [-1, 1]
            min_val = self.stats['min']
            max_val = self.stats['max']
            # 加上 epsilon 防止 max == min 导致除以零
            denominator = (max_val - min_val) + self.epsilon
            norm_action = 2 * (action - min_val) / denominator - 1
            
        elif self.method == 'z_score':
            # 公式: (x - mean) / std
            mean_val = self.stats['mean']
            std_val = self.stats['std']
            # 加上 epsilon 防止 std == 0
            norm_action = (action - mean_val) / (std_val + self.epsilon)
            
        return norm_action

    def denormalize(self, norm_action):
        """
        反向归一化: Network Output -> Real World
        """
        if not self.fitted:
            raise ValueError("Normalizer not fitted!")
            
        norm_action = np.array(norm_action)
        
        if self.method == 'min_max':
            # 公式: (x + 1) / 2 * (max - min) + min
            min_val = self.stats['min']
            max_val = self.stats['max']
            denominator = (max_val - min_val) + self.epsilon
            real_action = (norm_action + 1) / 2 * denominator + min_val
            
        elif self.method == 'z_score':
            # 公式: x * std + mean
            mean_val = self.stats['mean']
            std_val = self.stats['std']
            real_action = norm_action * (std_val + self.epsilon) + mean_val
            
        return real_action

    def save_stats(self, path):
        """保存统计量到文件 (推理时使用)"""
        with open(path, 'wb') as f:
            pickle.dump({'stats': self.stats, 'method': self.method}, f)
        print(f"Stats saved to {path}")

    def load_stats(self, path):
        """从文件加载统计量"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.stats = data['stats']
        self.method = data['method']
        self.fitted = True
        print(f"Stats loaded from {path}")

"""
action_tokenizer.py

Extension class; wraps base LLM/VLM tokenizer with logic to discretize and tokenize continuous robot actions.
"""

from typing import List, Union

import numpy as np
from transformers import PreTrainedTokenizerBase


class ActionTokenizer:
    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, bins: int = 256, min_action: int = -1, max_action: int = 1
    ) -> None:
        """
        Discretizes continuous robot actions into N bins per dimension and maps to the least used tokens.

        NOTE =>> by default, assumes a BPE-style tokenizer akin to the LlamaTokenizer, where *the least used tokens*
                 appear at the end of the vocabulary!

        :param tokenizer: Base LLM/VLM tokenizer to extend.
        :param bins: Number of bins for each continuous value; we'll adopt a uniform binning strategy.
        :param min_action: Minimum action value (for clipping, setting lower bound on bin interval).
        :param max_action: Maximum action value (for clipping, setting upper bound on bin interval).
        """
        self.tokenizer, self.n_bins, self.min_action, self.max_action = tokenizer, bins, min_action, max_action

        # Create Uniform Bins + Compute Bin Centers
        self.bins = np.linspace(min_action, max_action, self.n_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

        # [Contract] Set "action_token_begin_idx" based on `self.tokenizer.vocab_size - (self.n_bins + 1)`
        #   =>> Assumes we're always overwriting the final `n_bins` tokens of the vocabulary!
        self.action_token_begin_idx: int = int(self.tokenizer.vocab_size - (self.n_bins + 1))

    def __call__(self, action: np.ndarray) -> Union[str, List[str]]:
        """Clip & bin actions to *the last `n_bins` tokens* of the vocabulary (e.g., tokenizer.vocab[-256:])."""
        action = np.clip(action, a_min=float(self.min_action), a_max=float(self.max_action))
        discretized_action = np.digitize(action, self.bins)

        # Handle single element vs. batch
        if len(discretized_action.shape) == 1:
            return self.tokenizer.decode(list(self.tokenizer.vocab_size - discretized_action))
        else:
            return self.tokenizer.batch_decode((self.tokenizer.vocab_size - discretized_action).tolist())

    def decode_token_ids_to_actions(self, action_token_ids: np.ndarray) -> np.ndarray:
        """
        Returns continuous actions for discrete action token IDs.

        NOTE =>> Because of the way the actions are discretized w.r.t. the bins (and not the bin centers), the
                 digitization returns bin indices between [1, # bins], inclusive, when there are actually only
                 (# bins - 1) bin intervals.

                 Therefore, if the digitization returns the last possible index, we map this to the last bin interval.

        EXAMPLE =>> Let's say self._bins has 256 values. Then self._bin_centers has 255 values. Digitization returns
                    indices between [1, 256]. We subtract 1 from all indices so that they are between [0, 255]. There
                    is still one index (i==255) that would cause an out-of-bounds error if used to index into
                    self._bin_centers. Therefore, if i==255, we subtract 1 from it so that it just becomes the index of
                    the last bin center. We implement this simply via clipping between [0, 255 - 1].
        """
        discretized_actions = self.tokenizer.vocab_size - action_token_ids
        discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)

        return self.bin_centers[discretized_actions]

    @property
    def vocab_size(self) -> int:
        return self.n_bins