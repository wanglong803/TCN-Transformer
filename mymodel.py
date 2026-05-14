import torch
torch.cuda.current_device()
# 导入需要用到的库
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.nn import Transformer
# 导入自定义的 Transformer 组件
from transformer import MultiHeadAttention, TransformerEncoderLayer, TransformerEncoder, PositionwiseFeedForward
from torch.utils.data import TensorDataset, DataLoader
import math
from sklearn.metrics import mean_squared_error, mean_absolute_error
from math import sqrt
import csv

# 加载数据  # 加载数据，读取 CSV 文件，路径为 'D:\\FDNet-KBS-2023-main\\data\\ETT\\new_data_total_50w.csv'
df = pd.read_csv('E:\\PyCharm\\wanglong\\lht\\data\\new_data_total_50w.csv')

print('读取完成')
# 转换日期列为unix时间戳
df['date'] = pd.to_datetime(df['date'])
df['date'] = df['date'].apply(lambda x: x.timestamp())
print('转化完成')
# 对数据进行归一化   # 对数据进行归一化处理（将特征值缩放到[0, 1]区间）
scaler = MinMaxScaler()
#df.iloc[:, :-1] = scaler.fit_transform(df.iloc[:, :-1])
#gpt推荐修改Line28
df[df.columns[:-1]] = scaler.fit_transform(df[df.columns[:-1]])

# 对数据进行排序  # 对数据按日期列进行排序，以确保时间序列的顺序
df = df.sort_values('date')
print('排序完成')
# 划分数据集  # 划分数据集，80% 用于训练，20% 用于验证
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=False)
val_df, test_df = train_test_split(val_df, test_size=0.5, random_state=42, shuffle=False)
print('划分数据集完成')
# 划分特征和目标  # 划分特征和目标变量，这里 'OT' 是预测目标，去除 'OT' 列作为特征
OT_col_index = 24
X_train = train_df.drop(columns=['OT'])
y_train = train_df['OT']
X_val = val_df.drop(columns=['OT'])
y_val = val_df['OT']
X_test = test_df.drop(columns=['OT'])
y_test = test_df['OT']

# 转换成张量，并考虑序列长度为48
seq_len = 48
output_seq_len = 48 # 未来预测的长度
# 将训练数据按序列长度切分
X_train_np = np.array([X_train[i:i+seq_len].values for i in range(len(X_train)-seq_len-output_seq_len)])
y_train_np = np.array([y_train[i+seq_len:i+seq_len+output_seq_len].values for i in range(len(y_train)-seq_len-output_seq_len)])
X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.float32)

# 将验证数据按序列长度切分
X_val_np = np.array([X_val[i:i+seq_len].values for i in range(len(X_val)-seq_len-output_seq_len)])
y_val_np = np.array([y_val[i+seq_len:i+seq_len+output_seq_len].values for i in range(len(y_val)-seq_len-output_seq_len)])
X_val = torch.tensor(X_val_np, dtype=torch.float32)
y_val = torch.tensor(y_val_np, dtype=torch.float32)

# 将测试数据按序列长度切分
X_test_np = np.array([X_test[i:i+seq_len].values for i in range(len(X_test)-seq_len-output_seq_len)])
y_test_np = np.array([y_test[i+seq_len:i+seq_len+output_seq_len].values for i in range(len(y_test)-seq_len-output_seq_len)])
X_test = torch.tensor(X_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.float32)

# 创建DataLoader  # 创建 DataLoader 用于批量加载数据
batch_size = 256
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=False)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
print('dataloader创建完毕')
# 定义Transformer模型
# 修改从这开始
# lht的class TransformerModel(nn.Module):
# class TransformerModel(nn.Module):
#     def __init__(self, n_features, n_heads, n_hidden, n_layers, dropout, attention_type=None,d_ff=None):
#         super(TransformerModel, self).__init__()
#         self.seq_len = seq_len  # 序列长度
#         self.model_type = 'Transformer'
#         self.src_mask = None  # 掩码（用于屏蔽不需要的部分）
#         self.pos_encoder = PositionalEncoding(n_features, dropout)  # 位置编码
#
#         # Use your new TransformerEncoderLayer class here  # 使用自定义的 TransformerEncoderLayer
#         encoder_layers = TransformerEncoderLayer(n_features, n_heads, attention_type=attention_type, dim_feedforward=n_hidden, dropout=dropout)
#
#         # Use your new TransformerEncoder class here  # 使用自定义的 TransformerEncoder
#         self.transformer_encoder = TransformerEncoder(encoder_layers, n_layers)
#         self.decoder_self_attention = MultiHeadAttention(n_features, n_heads)   # 解码器自注意力机制
#
#         # Decoder cross-attention  # 解码器交叉注意力机制
#         self.decoder_cross_attention = MultiHeadAttention(n_features, n_heads)
#
#         # Define FFN for encoder and decoder  # 定义前馈网络
#         self.d_ff = (4 * n_features) if d_ff is None else d_ff  # Ensure d_ff has a value
#         self.encoder_ffn = PositionwiseFeedForward(n_features, self.d_ff, dropout)
#         self.decoder_ffn = PositionwiseFeedForward(n_features, self.d_ff, dropout)
#         # 最后的线性层
#         self.decoder_linear = nn.Linear(n_features, output_seq_len)
#
#     def forward(self, x):
#         # 生成源数据掩码（如果需要的话）
#         if self.src_mask is None or self.src_mask.size(0) != len(x):
#             mask = self._generate_square_subsequent_mask(x.size(1)).to(x.device)
#             self.src_mask = mask
#
#         x = self.pos_encoder(x)  # 加入位置编码
#         enc_output = self.transformer_encoder(x, self.src_mask)  # 编码器输出
#
#         # FFN for encoder   # 编码器的前馈网络
#         enc_output = self.encoder_ffn(enc_output)
#
#         # Decoder self-attention  # 解码器自注意力机制
#         dec_self_attn_out = self.decoder_self_attention(enc_output, enc_output, enc_output)
#         dec_cross_attn_out = self.decoder_cross_attention(dec_self_attn_out, enc_output, enc_output)
#
#         # FFN for decoder  # 解码器的前馈网络
#         dec_output = self.decoder_ffn(dec_cross_attn_out)
#
#         # Get the last timestep's output and pass through final linear layer  # 获取最后一个时间步的输出，并通过线性层进行变换
#         output = dec_output[:, -1, :]
#         output = self.decoder_linear(output)
#         return output

# 修改到这

# wl修改的class TransformerModel(nn.Module):
class TransformerModel(nn.Module):
    def __init__(self, n_features, n_heads, n_hidden, n_layers, dropout, attention_type=None, d_ff=None, tcn_channels=None):
        super(TransformerModel, self).__init__()
        self.seq_len = seq_len  # 序列长度
        self.model_type = 'Transformer'
        self.src_mask = None  # 掩码（用于屏蔽不需要的部分）
        self.pos_encoder = PositionalEncoding(n_features, dropout)  # 位置编码

        # 使用TransformerEncoderLayer，其中tcn_channels参数传入
        encoder_layers = TransformerEncoderLayer(n_features, n_heads, attention_type=attention_type, dim_feedforward=n_hidden, dropout=dropout, tcn_channels=tcn_channels)

        # 创建Transformer编码器
        self.transformer_encoder = TransformerEncoder(encoder_layers, n_layers)
        self.decoder_self_attention = MultiHeadAttention(n_features, n_heads)   # 解码器自注意力机制

        # 解码器交叉注意力机制
        self.decoder_cross_attention = MultiHeadAttention(n_features, n_heads)

        # 定义FFN for encoder and decoder
        self.d_ff = (4 * n_features) if d_ff is None else d_ff
        self.encoder_ffn = PositionwiseFeedForward(n_features, self.d_ff, dropout)
        self.decoder_ffn = PositionwiseFeedForward(n_features, self.d_ff, dropout)
        # 最后的线性层
        self.decoder_linear = nn.Linear(n_features, output_seq_len)

    def forward(self, x):
        if self.src_mask is None or self.src_mask.size(0) != len(x):
            mask = self._generate_square_subsequent_mask(x.size(1)).to(x.device)
            self.src_mask = mask

        x = self.pos_encoder(x)  # 加入位置编码
        enc_output = self.transformer_encoder(x, self.src_mask)  # 编码器输出

        # FFN for encoder
        enc_output = self.encoder_ffn(enc_output)

        # 解码器自注意力
        dec_self_attn_out = self.decoder_self_attention(enc_output, enc_output, enc_output)
        dec_cross_attn_out = self.decoder_cross_attention(enc_output, enc_output, enc_output)

        # 解码器前馈网络
        dec_output = self.decoder_ffn(dec_cross_attn_out)

        # 获取最后一个时间步的输出，并通过线性层
        output = dec_output[:, -1, :]
        output = self.decoder_linear(output)
        return output



    # 生成方阵掩码（用于注意力机制的自回归）
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

        # Expand the mask to 4 dimensions to match the scores tensor
        mask = mask.unsqueeze(0).unsqueeze(0)  # 扩展维度

        # Resize the mask to match the seq_len
        mask = mask.expand(mask.size(0), mask.size(1), self.seq_len, self.seq_len)  # 调整大小

        return mask

# 定义位置编码类
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]  # 添加位置编码
        return self.dropout(x)

# 初始化模型
n_features = X_train.shape[-1]

model = TransformerModel(n_features=26, n_heads=2, n_hidden=2048, n_layers=6, dropout=0.1, attention_type=["global", "local"])


# 定义优化器和损失函数
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# 训练模型
n_epochs = 200
print('开始训练')

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
# 结果保存到 CSV 文件中
csv_file = "training_results_tcn-trans.csv"
with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Epoch", "Train MSE", "Train MAE", "Train RMSE", "Validation MSE", "Validation MAE", "Validation RMSE", "Test MSE", "Test MAE", "Test RMSE"])
#  训练循环
# 在每个 epoch 中，训练阶段，MSE、MAE、RMSE 的计算是基于每个批次后累加结果，然后平均所有批次的结果。
# for epoch in range(n_epochs):
#     model.train()
#     train_mse = train_mae = train_rmse = 0
#     for X_batch, y_batch in train_loader:
#         X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#         assert not torch.isnan(X_batch).any(), "X_batch contains NaN values!"
#         assert not torch.isnan(y_batch).any(), "y_batch contains NaN values!"
#         optimizer.zero_grad()
#         output = model(X_batch)
#         loss = loss_fn(output, y_batch)
#         loss.backward()
#         optimizer.step()
#
#         train_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#         train_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#         train_rmse += sqrt(mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()))
#
#     train_mse /= len(train_loader)
#     train_mae /= len(train_loader)
#     train_rmse /= len(train_loader)
#
#     model.eval()
#     val_mse = val_mae = val_rmse = 0
#     with torch.no_grad():
#         for X_batch, y_batch in val_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             output = model(X_batch)
#             val_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#             val_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#             val_rmse += sqrt(mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()))
#
#     val_mse /= len(val_loader)
#     val_mae /= len(val_loader)
#     val_rmse /= len(val_loader)
#
#     print(f'Epoch {epoch+1}/{n_epochs}, Train MSE: {train_mse}, Train MAE: {train_mae},'
#           f' Train RMSE: {train_rmse}, Validation MSE: {val_mse}, Validation MAE: {val_mae}, Validation RMSE: {val_rmse}')
#
#     # 测试阶段
#     model.eval()
#     test_mse = test_mae = test_rmse = 0
#     with torch.no_grad():
#         for X_batch, y_batch in test_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#             output = model(X_batch)
#             test_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#             test_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy())
#             test_rmse += sqrt(mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()))
#
#     test_mse /= len(test_loader)
#     test_mae /= len(test_loader)
#     test_rmse /= len(test_loader)
#
#     print(f'Test MSE: {test_mse}, Test MAE: {test_mae}, Test RMSE: {test_rmse}')
#
#     with open(csv_file, mode='a', newline='') as file:
#         writer = csv.writer(file)
#         writer.writerow(
#             [epoch + 1, train_mse, train_mae, train_rmse, val_mse, val_mae, val_rmse, test_mse, test_mae, test_rmse])

#  训练循环
# 在每个 epoch 中，训练阶段，MSE、MAE 和 RMSE 的计算方式是累加每个批次的 MSE 和 MAE，并且乘以批次的样本数，最后再根据总样本数计算平均值。
for epoch in range(n_epochs):
    model.train()
    train_mse = train_mae = 0
    n_samples_train = 0  # 新增：计算训练样本数
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        assert not torch.isnan(X_batch).any(), "X_batch contains NaN values!"
        assert not torch.isnan(y_batch).any(), "y_batch contains NaN values!"
        optimizer.zero_grad()
        output = model(X_batch)
        loss = loss_fn(output, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = y_batch.shape[0]  # 当前批次的大小
        n_samples_train += batch_size  # 更新训练样本数

        train_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size
        train_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size

    train_mse /= n_samples_train
    train_mae /= n_samples_train
    train_rmse = sqrt(train_mse)  # 在这里计算RMSE

    # 验证阶段
    model.eval()
    val_mse = val_mae = 0
    n_samples_val = 0  # 新增：计算验证样本数
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            output = model(X_batch)

            batch_size = y_batch.shape[0]  # 当前批次的大小
            n_samples_val += batch_size  # 更新验证样本数

            val_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size
            val_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size

    val_mse /= n_samples_val
    val_mae /= n_samples_val
    val_rmse = sqrt(val_mse)  # 在这里计算RMSE

    print(f'Epoch {epoch + 1}/{n_epochs}, Train MSE: {train_mse}, Train MAE: {train_mae},'
 
          f' Train RMSE: {train_rmse}, Validation MSE: {val_mse}, Validation MAE: {val_mae}, Validation RMSE: {val_rmse}')
    # 测试阶段
    model.eval()
    test_mse = test_mae = 0
    n_samples_test = 0  # 新增：计算测试样本数
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            output = model(X_batch)

            batch_size = y_batch.shape[0]  # 当前批次的大小
            n_samples_test += batch_size  # 更新测试样本数

            test_mse += mean_squared_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size
            test_mae += mean_absolute_error(y_batch.cpu().numpy(), output.detach().cpu().numpy()) * batch_size

    test_mse /= n_samples_test
    test_mae /= n_samples_test
    test_rmse = sqrt(test_mse)  # 在这里计算RMSE

    print(f'Test MSE: {test_mse}, Test MAE: {test_mae}, Test RMSE: {test_rmse}')

    # 保存每一轮的结果到 CSV 文件
    with open(csv_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            [epoch + 1, train_mse, train_mae, train_rmse, val_mse, val_mae, val_rmse, test_mse, test_mae, test_rmse])
