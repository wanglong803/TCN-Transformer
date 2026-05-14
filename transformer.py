import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy




# class MultiHeadAttention(nn.Module):
#     def __init__(self, d_model, n_heads, attention_type=None):
#         super(MultiHeadAttention, self).__init__()
#         assert d_model % n_heads == 0
#         self.d_k = d_model // n_heads
#         self.n_heads = n_heads
#         self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
#         self.final_linear = nn.Linear(d_model, d_model)
#         self.attention_type = attention_type or ["global"] * n_heads
#         # Add learnable importance for fine-grained selection
#         # self.token_importance = nn.Parameter(torch.zeros(d_model))
#
#     def forward(self, query, key, value, mask=None):
#         batch_size = query.size(0)
#         query, key, value = [l(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
#                              for l, x in zip(self.linear_layers, (query, key, value))]
#
#         outputs = []
#         attentions = []
#         for i in range(self.n_heads):
#             if self.attention_type[i] == "global":
#                 out, attn = self.scaled_dot_product_attention(query[:, i], key[:, i], value[:, i], mask)
#             elif self.attention_type[i] == "local":
#                 out, attn = self.local_attention(query[:, i], key[:, i], value[:, i], window_size=5)
#             outputs.append(out)
#             attentions.append(attn)
#
#         x = torch.cat(outputs, dim=-1)
#         return self.final_linear(x)
#
#     def local_attention(self, query, key, value, window_size):
#         # Only allow interaction with neighbors defined by the window_size
#         seq_len = query.size(1)
#         mask = torch.zeros(seq_len, seq_len, device=query.device)
#         for i in range(seq_len):
#             mask[i, max(0, i - window_size):min(seq_len, i + window_size + 1)] = 1
#         mask = mask.unsqueeze(0)  # Add batch dimension
#
#         scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)
#         scores = scores.masked_fill(mask == 0, -1e9)
#         attn = F.softmax(scores, dim=-1)
#         output = torch.matmul(attn, value)
#         return output, attn
#
#     def scaled_dot_product_attention(self, query, key, value, mask=None):
#         scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)
#         if mask is not None:
#             mask = mask.squeeze(0).squeeze(0)  # reduces mask shape to [seq_len, seq_len]
#             mask = mask.repeat(scores.size(0), 1, 1)  # expand the mask to match the scores' batch size
#             scores = scores.masked_fill(mask == 0, -1e9)
#         attn = F.softmax(scores, dim=-1)
#         output = torch.matmul(attn, value)
#         return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, attention_type=None, topk_ratio=0.2):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.final_linear = nn.Linear(d_model, d_model)
        self.attention_type = attention_type or ["global"] * n_heads
        self.topk = int(d_model * topk_ratio)
        self.token_importance = nn.Parameter(torch.zeros(self.d_k))

        # Define segment weights as learnable parameters
        self.segment_weights = nn.Parameter(torch.tensor([0.5, 0.3, 0.2]))

    def local_attention(self, query, key, value, window_size):
        seq_len = query.size(1)
        mask = torch.zeros(seq_len, seq_len, device=query.device)
        for i in range(seq_len):
            mask[i, max(0, i - window_size):min(seq_len, i + window_size + 1)] = 1
        mask = mask.unsqueeze(0)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        output = torch.matmul(attn, value)
        return output, attn

    def scaled_dot_product_attention(self, query, key, value, mask=None):
        importance_scores = torch.matmul(query, self.token_importance)
        sorted_scores, sorted_indices = torch.sort(importance_scores, descending=True, dim=1)
        value_sorted = torch.gather(value, 1, sorted_indices.unsqueeze(-1).expand(-1, -1, value.size(-1)))

        # Define predefined segments
        segments = [self.topk // 10, self.topk // 5, self.topk - self.topk // 10 - self.topk // 5]

        # Normalize the weights
        normalized_weights = F.softmax(self.segment_weights, dim=0)

        # Apply normalized weights to each segment and sum them
        weighted_values = []
        start = 0
        for idx, seg in enumerate(segments):
            weighted_values.append(value_sorted[:, start:start + seg] * normalized_weights[idx])
            start += seg
        weighted_sum = torch.sum(torch.cat(weighted_values, dim=1), dim=1, keepdim=True)

        # Expand dimensions to match expected output shape
        output = weighted_sum.expand(-1, query.size(1), -1)

        return output, sorted_scores

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        query, key, value = [l(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (query, key, value))]

        outputs = []
        attentions = []
        for i in range(self.n_heads):
            if self.attention_type[i] == "global":
                out, attn = self.scaled_dot_product_attention(query[:, i], key[:, i], value[:, i], mask)
            elif self.attention_type[i] == "local":
                out, attn = self.local_attention(query[:, i], key[:, i], value[:, i], window_size=5)
            outputs.append(out)
            attentions.append(attn)

        x = torch.cat(outputs, dim=-1)
        return self.final_linear(x)

# lht的class TransformerEncoderLayer(nn.Module):
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self, d_model, n_heads, attention_type=None, dim_feedforward=2048, dropout=0.1):
#         super(TransformerEncoderLayer, self).__init__()
#         self.self_attn = MultiHeadAttention(d_model, n_heads, attention_type=attention_type)
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)
#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#
#     def forward(self, src, src_mask=None, src_key_padding_mask=None):
#         src = src + self.dropout1(self.self_attn(src, src, src, src_mask))
#         src = self.norm1(src)
#         src = src + self.dropout2(self.linear2(F.relu(self.linear1(src))))
#         src = self.norm2(src)
#         return src


# wl修改的class TransformerEncoderLayer(nn.Module):
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, attention_type=None, dim_feedforward=2048, dropout=0.1, tcn_channels=None):
        super(TransformerEncoderLayer, self).__init__()

        # TCN模块配置
        if tcn_channels is not None:
            self.tcn = TemporalConvNet(d_model, tcn_channels)
        else:
            self.tcn = None

        self.self_attn = MultiHeadAttention(d_model, n_heads, attention_type=attention_type)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # 定义交叉注意力模块，用于融合TCN和Transformer的特征
        self.cross_attention = MultiHeadAttention(d_model, n_heads, attention_type=attention_type)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # TCN模块的输出
        if self.tcn:
            tcn_output = self.tcn(src.transpose(1, 2)).transpose(1, 2)  # 转置以适应TCN输入
        else:
            tcn_output = src

        # Transformer的自注意力
        src = src + self.dropout1(self.self_attn(src, src, src, src_mask))
        src = self.norm1(src)

        # 交叉注意力：将TCN输出与Transformer的输出进行融合
        cross_attn_out = self.cross_attention(tcn_output, src, src)
        src = src + cross_attn_out  # 融合两者的特征
        src = self.norm2(src)

        # Feed-Forward网络
        src = src + self.dropout2(self.linear2(F.relu(self.linear1(src))))
        src = self.norm2(src)
        return src
# 修改到这里



class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, n_layers):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(n_layers)])

    def forward(self, src, mask=None, src_key_padding_mask=None):
        output = src
        for mod in self.layers:
            output = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        return output


# class AttentionDecoder(nn.Module):
#     def __init__(self, d_model, n_heads, attention_type=None):
#         super(AttentionDecoder, self).__init__()
#
#         self.self_attention = MultiHeadAttention(d_model, n_heads, attention_type)
#         self.cross_attention = MultiHeadAttention(d_model, n_heads, attention_type)
#         self.linear = nn.Linear(d_model, 1)  # Assuming you are predicting a single value
#
#     def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
#         # Self Attention
#         x = self.self_attention(x, x, x, mask=tgt_mask)
#
#         # Cross Attention
#         x = self.cross_attention(x, encoder_output, encoder_output, mask=src_mask)
#
#         # Linear layer
#         x = self.linear(x)
#         return x

class AttentionDecoder(nn.Module):
    def __init__(self, d_model, n_heads, attention_type=None):
        super(AttentionDecoder, self).__init__()

        self.self_attention = MultiHeadAttention(d_model, n_heads, attention_type)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, attention_type)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear = nn.Linear(d_model, 1)  # Assuming you are predicting a single value

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # Self Attention
        attn_output1 = self.self_attention(x, x, x, mask=tgt_mask)
        x = x + attn_output1
        x = self.norm1(x)

        # Cross Attention
        attn_output2 = self.cross_attention(x, encoder_output, encoder_output, mask=src_mask)
        x = x + attn_output2
        x = self.norm2(x)

        # Linear layer
        x = F.relu(self.linear(x))
        return x
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))