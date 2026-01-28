import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ActionEnvironmentEncoder(nn.Module):
    """动作-环境变化联合编码器，输出单一向量表示"""
    def __init__(self, 
                 d_model=2048,
                 n_heads=4,
                 n_transformer_layers=1,
                 dropout=0.1,
                 aggregation='attention',  # 'cls', 'mean', 'attention', 'weighted'
                 output_dim=None):   # 如果需要不同的输出维度
        super().__init__()
        
        self.d_model = d_model
        self.aggregation = aggregation
        self.output_dim = output_dim or d_model
        
        # 第一阶段：动作内部因果自注意力
        self.action_self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.action_attn_norm = nn.LayerNorm(d_model)
        
        # 第二阶段：双向交叉注意力
        self.env_to_action_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.env_to_action_norm = nn.LayerNorm(d_model)
        
        self.action_to_env_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.action_to_env_norm = nn.LayerNorm(d_model)
        
        # 第三阶段：门控融合
        self.action_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        self.env_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        # 第四阶段：全局Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.global_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_transformer_layers
        )
        
        # 聚合机制
        if aggregation == 'cls':
            # CLS token方式
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        elif aggregation == 'attention':
            # 注意力池化
            self.attention_pool = nn.Linear(d_model, 1)
        elif aggregation == 'weighted':
            # 可学习的加权池化
            # 动作和环境分别有不同的权重
            self.action_pool_weight = nn.Parameter(torch.ones(1,5, 1))
            self.env_pool_weight = nn.Parameter(torch.ones(1, 1, 1))  # 会在forward中调整大小
            
        # 最终投影层（将d_model映射到output_dim）
        if self.output_dim != d_model:
            self.final_projection = nn.Linear(d_model, self.output_dim)
        else:
            self.final_projection = nn.Identity()
            
        # 可选：额外的MLP头
        self.output_head = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.output_dim, self.output_dim)
        )
        
        # 位置编码
        self.action_pos_encoding = nn.Parameter(torch.randn(1,5, d_model))
        self.dropout = nn.Dropout(dropout)
        
    def generate_causal_mask(self, seq_len, device):
        """生成因果注意力掩码"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf')).bfloat16()
        return mask
    
    def aggregate_features(self, global_features, action_len):
        """
        将序列特征聚合成单一向量
        Args:
            global_features: [batch_size, seq_len, d_model]
            action_len: 动作序列的长度
        Returns:
            aggregated: [batch_size, d_model]
        """
        batch_size = global_features.size(0)
        
        if self.aggregation == 'cls':
            # 使用CLS token
            return global_features[:, 0, :]
            
        elif self.aggregation == 'mean':
            # 简单平均池化
            return global_features.mean(dim=1)
            
        elif self.aggregation == 'attention':
            # 注意力池化
            attention_scores = self.attention_pool(global_features)  # [B, seq_len, 1]
            attention_weights = F.softmax(attention_scores, dim=1)
            aggregated = (global_features * attention_weights).sum(dim=1)  # [B, d_model]
            return aggregated
            
        elif self.aggregation == 'weighted':
            # 分别对动作和环境加权池化
            action_features = global_features[:, :action_len, :]  # [B, 5, d_model]
            env_features = global_features[:, action_len:, :]     # [B, patches, d_model]
            
            # 归一化权重
            action_weights = F.softmax(self.action_pool_weight, dim=1)  # [1, 5, 1]
            
            # 动态调整环境权重的大小
            env_len = env_features.size(1)
            if hasattr(self, '_env_len') and self._env_len != env_len:
                # 环境patch数量变化时重新初始化
                self.env_pool_weight = nn.Parameter(torch.ones(1, env_len, 1).to(env_features.device))
            self._env_len = env_len
            
            env_weights = F.softmax(self.env_pool_weight[:, :env_len, :], dim=1)
            
            # 加权池化
            action_pooled = (action_features * action_weights).sum(dim=1)  # [B, d_model]
            env_pooled = (env_features * env_weights).sum(dim=1)          # [B, d_model]
            
            # 组合动作和环境的池化结果
            aggregated = (action_pooled + env_pooled) / 2
            return aggregated
        
    def forward(self, action_encoding, env_change_encoding):
        """
        Args:
            action_encoding: [batch_size, 5, 2048]
            env_change_encoding: [batch_size, patch_size, 2048]
            
        Returns:
            output: [batch_size, output_dim] - 单一向量表示
            aux_outputs: dict - 包含中间结果，用于分析或辅助任务
        """
        batch_size, seq_len, _ = action_encoding.shape
        device = action_encoding.device
        attention_weights = {}
        
        # 添加位置编码到动作序列
        action_with_pos = action_encoding + self.action_pos_encoding
        action_with_pos = self.dropout(action_with_pos)
        
        # 第一阶段：动作内部因果自注意力
        causal_mask = self.generate_causal_mask(seq_len, device)
        action_self_out, action_self_weights = self.action_self_attn(
            action_with_pos, action_with_pos, action_with_pos,
            attn_mask=causal_mask,
            need_weights=True
        )
        action_enhanced = self.action_attn_norm(action_with_pos + action_self_out)
        attention_weights['action_self'] = action_self_weights
        
        # 第二阶段：双向交叉注意力
        env_cross_out, env_to_action_weights = self.env_to_action_attn(
            query=env_change_encoding,
            key=action_enhanced,
            value=action_enhanced,
            need_weights=True
        )
        env_aware_of_action = self.env_to_action_norm(env_change_encoding + env_cross_out)
        attention_weights['env_to_action'] = env_to_action_weights
        
        action_cross_out, action_to_env_weights = self.action_to_env_attn(
            query=action_enhanced,
            key=env_change_encoding,
            value=env_change_encoding,
            need_weights=True
        )
        action_aware_of_env = self.action_to_env_norm(action_enhanced + action_cross_out)
        attention_weights['action_to_env'] = action_to_env_weights
        
        # 第三阶段：门控融合
        action_gate_input = torch.cat([action_enhanced, action_aware_of_env], dim=-1)
        action_gate_weight = self.action_gate(action_gate_input)
        final_action = action_gate_weight * action_aware_of_env + (1 - action_gate_weight) * action_enhanced
        
        env_gate_input = torch.cat([env_change_encoding, env_aware_of_action], dim=-1)
        env_gate_weight = self.env_gate(env_gate_input)
        final_env = env_gate_weight * env_aware_of_action + (1 - env_gate_weight) * env_change_encoding
        
        # 第四阶段：全局上下文建模
        if self.aggregation == 'cls':
            # 如果使用CLS token，在序列开头添加
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            global_features = torch.cat([cls_tokens, final_action, final_env], dim=1)
        else:
            global_features = torch.cat([final_action, final_env], dim=1)
            
        global_output = self.global_transformer(global_features)
        
        # 聚合成单一向量
        if self.aggregation == 'cls':
            aggregated = self.aggregate_features(global_output, seq_len + 1)  # +1 for cls token
        else:
            aggregated = self.aggregate_features(global_output, seq_len)
        
        # 最终投影和输出头
        output = self.final_projection(aggregated)
        output = self.output_head(output)  # [batch_size, output_dim]
        
        # 准备辅助输出
        aux_outputs = {
            'attention_weights': attention_weights,
            'gate_weights': {
                'action': action_gate_weight,
                'env': env_gate_weight
            },
            'global_features': global_output,  # 保留完整的序列特征
            'aggregated_features': aggregated,   # 聚合前的特征
            'action_embedding': action_enhanced
        }
        
        return output, aux_outputs

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SimplifiedActionEnvironmentEncoder(nn.Module):
    """简化版动作-环境变化联合编码器"""
    def __init__(self, 
                 d_model=2048,
                 chunk_size=10,
                 n_heads=4,
                 dropout=0.1,
                 aggregation='attention',  # 'mean' or 'attention'
                 output_dim=None):
        super().__init__()
        
        self.d_model = d_model
        self.aggregation = aggregation
        self.output_dim = output_dim or d_model
        
        # 核心组件1：动作序列因果自注意力（保留时序信息）
        self.action_self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.action_norm = nn.LayerNorm(d_model)
        
        # 核心组件2：单向交叉注意力（动作影响环境）
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d_model)
        
        # 核心组件3：简单融合层
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 聚合机制（简化为两种）
        if aggregation == 'attention':
            self.attention_pool = nn.Linear(d_model, 1)
            
        # 输出投影
        if self.output_dim != d_model:
            self.output_projection = nn.Linear(d_model, self.output_dim)
        else:
            self.output_projection = nn.Identity()
        
        # 位置编码（固定chunk_size个动作）
        self.action_pos_encoding = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        self.dropout = nn.Dropout(dropout)
        
        # 初始化参数
        self._init_parameters()
        
    def _init_parameters(self):
        """初始化模型参数"""
        # 1. 初始化位置编码（使用正弦位置编码的方式）
        position = torch.arange(0, self.action_pos_encoding.size(1)).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2) * 
                           -(math.log(10000.0) / self.d_model))
        
        pe = torch.zeros(self.action_pos_encoding.shape)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        with torch.no_grad():
            self.action_pos_encoding.copy_(pe)
        
        # 2. 初始化 LayerNorm
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
        
        # 3. 初始化线性层
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform 初始化
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        
        # 4. 特殊处理注意力池化层（较小的初始化）
        if self.aggregation == 'attention':
            nn.init.xavier_uniform_(self.attention_pool.weight, gain=0.1)
            if self.attention_pool.bias is not None:
                nn.init.constant_(self.attention_pool.bias, 0.0)
        
        # 5. 初始化 MultiheadAttention 的输出投影（较小的值）
        with torch.no_grad():
            self.action_self_attn.out_proj.weight.data *= 0.1
            self.cross_attention.out_proj.weight.data *= 0.1
    
    def generate_causal_mask(self, seq_len, device, dtype):
        """生成因果注意力掩码 - 修复数据类型问题"""
        # 创建与输入相同数据类型的掩码
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=dtype), diagonal=1)
        # 对不同数据类型使用不同的极值
        if dtype == torch.bfloat16:
            # bfloat16 的安全极小值
            mask = mask.masked_fill(mask == 1, -65504.0)
        elif dtype == torch.float16:
            # float16 的安全极小值
            mask = mask.masked_fill(mask == 1, -65504.0)
        else:
            # float32/float64
            mask = mask.masked_fill(mask == 1, -1e9)
        return mask
    
    def forward(self, action_encoding, env_change_encoding):
        """
        Args:
            action_encoding: [batch_size, 5, d_model]
            env_change_encoding: [batch_size, patch_size, d_model]
            
        Returns:
            output: [batch_size, output_dim]
        """
        batch_size, seq_len, _ = action_encoding.shape
        device = action_encoding.device
        dtype = action_encoding.dtype  # 获取输入的数据类型
        
        # 添加数值稳定性检查
        if torch.isnan(action_encoding).any() or torch.isnan(env_change_encoding).any():
            print("Warning: NaN detected in input!")
        
        # 1. 动作序列处理：添加位置编码 + 因果自注意力
        # 确保位置编码与输入数据类型一致
        pos_encoding = self.action_pos_encoding[:, :seq_len, :].to(dtype=dtype)
        action_with_pos = action_encoding + pos_encoding
        action_with_pos = self.dropout(action_with_pos)
        
        # 生成与输入数据类型匹配的因果掩码
        causal_mask = self.generate_causal_mask(seq_len, device, dtype)
        
        action_self_out, _ = self.action_self_attn(
            action_with_pos, action_with_pos, action_with_pos,
            attn_mask=causal_mask,
            need_weights=False  # 不需要权重，节省内存
        )
        action_enhanced = self.action_norm(action_with_pos + action_self_out)
        
        # 2. 交叉注意力：环境特征查询动作序列
        env_cross_out, _ = self.cross_attention(
            query=env_change_encoding,
            key=action_enhanced,
            value=action_enhanced,
            need_weights=False
        )
        env_aware = self.cross_norm(env_change_encoding + env_cross_out)
        
        # 3. 特征融合：拼接并降维
        action_final = action_enhanced[:, -1:, :]  # [B, 1, d_model]
        env_pooled = env_aware.mean(dim=1, keepdim=True)  # [B, 1, d_model]
        
        # 拼接并融合
        combined = torch.cat([action_final, env_pooled], dim=-1)  # [B, 1, d_model*2]
        fused = self.fusion(combined)  # [B, 1, d_model]
        
        # 4. 聚合为单一向量
        if self.aggregation == 'attention':
            # 将所有特征拼接用于注意力池化
            all_features = torch.cat([action_enhanced, env_aware], dim=1)  # [B, 5+patches, d_model]
            attention_scores = self.attention_pool(all_features)  # [B, 5+patches, 1]
            # 添加数值稳定性：在 softmax 前减去最大值
            attention_scores = attention_scores - attention_scores.max(dim=1, keepdim=True)[0]
            attention_weights = F.softmax(attention_scores, dim=1)
            output = (all_features * attention_weights).sum(dim=1)  # [B, d_model]
        else:  # mean
            output = fused.squeeze(1)  # [B, d_model]
        
        # 5. 输出投影
        output = self.output_projection(output)  # [B, output_dim]
        
        # 添加输出检查
        if torch.isnan(output).any():
            print("Warning: NaN detected in output!")
            # 可以添加调试信息
            print(f"action_enhanced stats: min={action_enhanced.min():.4f}, max={action_enhanced.max():.4f}")
            print(f"env_aware stats: min={env_aware.min():.4f}, max={env_aware.max():.4f}")
            print(f"dtype: {dtype}")
        
        return output, action_final