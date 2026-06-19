# 量化金融时序预测训练脚本（MinMax归一化 + 数据持久化版）
import torch
import torch.nn as nn
import numpy as np
import os
import signal
import sys

# ===================== 教学配置 =====================
MODEL_TYPE = 'LSTM'
CHECKPOINT_PATH = f'finance_{MODEL_TYPE.lower()}_checkpoint.pth'
FINAL_WEIGHTS_PATH = f'finance_{MODEL_TYPE.lower()}_weights.pth'
NORM_PARAMS_PATH = f'finance_norm_params.npy'    # 归一化参数
RAW_PRICE_PATH = f'finance_raw_price.npy'        # 原始价格数据（推理复用）

SEQ_LENGTH = 200
HIDDEN_SIZE = 32
NUM_LAYERS = 1
EPOCHS = 300
LR = 0.005
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.2
VAL_SPLIT = 0.2
EARLY_STOP_PATIENCE = 30

# ----------------- 信号捕获与断点续训 -----------------
def receive_signal(signum, frame):
    print(f"\n[警告] 收到资源回收信号 (Signal: {signum})!正在紧急保存当前进度...")
    global model, optimizer, epoch, loss
    save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)
    print(f"[退出] {MODEL_TYPE} 模型的进度已安全保存,程序优雅退出。")
    sys.exit(0)

signal.signal(signal.SIGTERM, receive_signal)
signal.signal(signal.SIGINT, receive_signal)

def save_checkpoint(epoch, model, optimizer, loss, path):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)
    print(f"-> 检查点已保存至: {path}")

# ----------------- 核心模型 -----------------
class FinanceRNN(nn.Module):
    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=32, num_layers=1,
                 output_size=1, dropout=0.0):
        super(FinanceRNN, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if self.cell_type == 'RNN':
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers,
                                   batch_first=True, dropout=dropout if num_layers>1 else 0)
        elif self.cell_type == 'GRU':
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers,
                                   batch_first=True, dropout=dropout if num_layers>1 else 0)
        elif self.cell_type == 'LSTM':
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=dropout if num_layers>1 else 0)
        else:
            raise ValueError("未知的网络类型!请选择 'RNN', 'GRU' 或 'LSTM'")

        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        device = x.device
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        if self.cell_type == 'LSTM':
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, (hn, cn) = self.rnn_core(x, (h0, c0))
        else:
            out, hn = self.rnn_core(x, h0)

        out = self.dropout(out)
        return self.fc(out)

# ----------------- 金融数据生成 + 归一化 -----------------
def generate_finance_data(n_points=1500, init_price=100.0):
    returns = np.zeros(n_points)
    volatility = 0.002
    for i in range(1, n_points):
        volatility = 0.95 * volatility + 0.05 * np.abs(returns[i-1]) + 1e-5
        returns[i] = volatility * np.random.randn() + 0.0001 * np.random.randn()

    price = init_price * np.cumprod(1 + returns)
    price += np.random.normal(0, 0.03, price.shape)
    return price

def minmax_normalize(data, min_val=None, max_val=None):
    if min_val is None:
        min_val = data.min()
        max_val = data.max()
    # 映射到 [-1, 1]
    norm_data = 2 * (data - min_val) / (max_val - min_val) - 1
    return norm_data, min_val, max_val

def minmax_denormalize(norm_data, min_val, max_val):
    return (norm_data + 1) / 2 * (max_val - min_val) + min_val

# ----------------- 主训练逻辑 -----------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"======== 量化金融实验: 当前训练 【{MODEL_TYPE}】 模型 ========")
    print(f"运行设备: {device}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model = FinanceRNN(
        cell_type=MODEL_TYPE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT_RATE
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    loss = torch.tensor(0.0)

    # 生成原始价格并保存，推理端复用
    raw_price = generate_finance_data()
    np.save(RAW_PRICE_PATH, raw_price)
    
    # 归一化处理
    norm_price, price_min, price_max = minmax_normalize(raw_price)
    np.save(NORM_PARAMS_PATH, np.array([price_min, price_max]))
    print(f"数据归一化完成 价格范围: [{price_min:.2f}, {price_max:.2f}]")
    print(f"原始价格已保存，推理端将复用同一份数据")

    # 构造监督样本
    x = torch.tensor(norm_price[:-1], dtype=torch.float32).view(1, -1, 1).to(device)
    y = torch.tensor(norm_price[1:], dtype=torch.float32).view(1, -1, 1).to(device)

    # 划分训练验证集
    split_idx = int(x.size(1) * (1 - VAL_SPLIT))
    x_train, y_train = x[:, :split_idx, :], y[:, :split_idx, :]
    x_val, y_val = x[:, split_idx:, :], y[:, split_idx:, :]

    # 断点续训
    if os.path.exists(CHECKPOINT_PATH):
        print(f"发现【{MODEL_TYPE}】的历史训练记录,正在恢复...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        loss = checkpoint['loss']
        print(f"成功恢复!从第 {start_epoch} 个 Epoch 继续。")

    try:
        for epoch in range(start_epoch, EPOCHS):
            model.train()
            outputs = model(x_train)
            loss = criterion(outputs, y_train)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_outputs = model(x_val)
                val_loss = criterion(val_outputs, y_val)

            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                patience_counter = 0
                torch.save(model.state_dict(), FINAL_WEIGHTS_PATH)
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                print(f'[{MODEL_TYPE}] Epoch [{epoch+1}/{EPOCHS}] '
                      f'Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f}')
                save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n[早停触发] 验证损失连续{EARLY_STOP_PATIENCE}轮未下降，已终止训练")
                print(f"最优验证损失: {best_val_loss:.6f}")
                break

        print(f"\n[完成] {MODEL_TYPE} 模型训练结束!")
        print(f"部署权重已保存至: {FINAL_WEIGHTS_PATH}")
        print(f"归一化参数已保存至: {NORM_PARAMS_PATH}")
        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)

    except Exception as e:
        print(f"训练发生意外: {e}")
        save_checkpoint(epoch, model, optimizer, loss, path=CHECKPOINT_PATH)