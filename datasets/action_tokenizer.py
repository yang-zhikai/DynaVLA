import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ActionEnvironmentEncoder(nn.Module):
    """动作-环境变化联合编码器，输出单一向量表示"""
    def __init__(self, 
                 d_model=2048,
                 n_heads=8,
                 n_transformer_layers=3,
                 dropout=0.1,
                 aggregation='cls',  # 'cls', 'mean', 'attention', 'weighted'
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
            self.action_pool_weight = nn.Parameter(torch.ones(1, 5, 1))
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
        self.action_pos_encoding = nn.Parameter(torch.randn(1, 5, d_model))
        self.dropout = nn.Dropout(dropout)
        
    def generate_causal_mask(self, seq_len, device):
        """生成因果注意力掩码"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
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
            'aggregated_features': aggregated   # 聚合前的特征
        }
        
        return output, aux_outputs

