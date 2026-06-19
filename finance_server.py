# 本地边缘推理服务（修复：缺失数据文件自动降级生成）
import torch
import torch.nn as nn
import numpy as np
import asyncio
import json
import time
import random

# ===================== 配置 =====================
MODEL_TYPE = 'LSTM'
WEIGHTS_PATH = f'finance_{MODEL_TYPE.lower()}_weights.pth'
NORM_PARAMS_PATH = f'finance_norm_params.npy'
RAW_PRICE_PATH = f'finance_raw_price.npy'
HOST = "127.0.0.1"
PORT = 8765
HIDDEN_SIZE = 32
NUM_LAYERS = 1

# ----------------- 模型结构 -----------------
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

        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
        device = x.device
        batch_size = x.size(0)

        if hidden is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            if self.cell_type == 'LSTM':
                c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
                hidden = (h0, c0)
            else:
                hidden = h0

        out, hidden = self.rnn_core(x, hidden)
        out = self.dropout(out)
        return self.fc(out), hidden

# ----------------- 数据工具 -----------------
def generate_test_price(n_points=1500, init_price=100.0):
    returns = np.zeros(n_points)
    volatility = 0.002
    for i in range(1, n_points):
        volatility = 0.95 * volatility + 0.05 * np.abs(returns[i-1]) + 1e-5
        returns[i] = volatility * np.random.randn()
    price = init_price * np.cumprod(1 + returns)
    price += np.random.normal(0, 0.03, price.shape)
    return price

def minmax_normalize(data, min_val, max_val):
    return 2 * (data - min_val) / (max_val - min_val) - 1

def minmax_denormalize(norm_data, min_val, max_val):
    return (norm_data + 1) / 2 * (max_val - min_val) + min_val

# ----------------- WebSocket 流式推送 -----------------
async def stream_data(websocket):
    print(f"\n[终端接入] 客户端已连接。开始下发 {MODEL_TYPE} 行情预测数据...")

    # 1. 加载模型权重
    model = FinanceRNN(cell_type=MODEL_TYPE, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS)
    try:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device('cpu')))
        model.eval()
        print(f"[系统] 成功加载权重文件: {WEIGHTS_PATH}")
    except FileNotFoundError:
        print(f"[警告] 未找到 {WEIGHTS_PATH},将使用初始权重进行演示。")

    # 2. 加载归一化参数（必须存在，否则模型无法正常工作）
    try:
        price_min, price_max = np.load(NORM_PARAMS_PATH)
        print(f"[系统] 成功加载归一化参数 价格范围: [{price_min:.2f}, {price_max:.2f}]")
    except FileNotFoundError:
        print(f"[错误] 未找到归一化参数文件，请先运行训练脚本")
        return

    # 3. 加载价格数据：优先用训练集同一份，找不到则自动生成测试数据
    if os.path.exists(RAW_PRICE_PATH):
        test_price = np.load(RAW_PRICE_PATH)
        print(f"[系统] 加载训练集原始价格数据，长度: {len(test_price)}")
    else:
        print(f"[提示] 未找到原始价格文件，自动生成测试行情数据")
        test_price = generate_test_price()

    hidden_state = None

    try:
        with torch.no_grad():
            for i in range(len(test_price) - 1):
                start_time = time.time()

                # 输入先归一化到 [-1, 1]
                norm_input = minmax_normalize(test_price[i], price_min, price_max)
                input_point = torch.tensor([[[norm_input]]], dtype=torch.float32)
                
                # 推理 + 传递隐状态
                pred_norm, hidden_state = model(input_point, hidden_state)
                # 输出反归一化回真实价格
                pred_point = minmax_denormalize(pred_norm.item(), price_min, price_max)
                actual_point = test_price[i+1]

                # 模拟延迟
                calc_time = (time.time() - start_time) * 1000
                simulated_latency = calc_time + random.uniform(3.0, 10.0)

                payload = {
                    "timestamp": time.time() * 1000,
                    "model_type": MODEL_TYPE,
                    "ch1_actual": float(actual_point),
                    "ch2_predict": float(pred_point),
                    "error_abs": abs(float(actual_point) - float(pred_point)),
                    "latency_ms": round(simulated_latency, 2)
                }
                await websocket.send(json.dumps(payload))
                await asyncio.sleep(0.03)

    except Exception as e:
        print(f"[断开] 客户端连接中断或发生异常: {e}")

async def main():
    import websockets
    async with websockets.serve(stream_data, HOST, PORT):
        print("===============================================")
        print(f" [SYS] 量化边缘推理终端已启动")
        print(f" [SYS] 当前预测模型: {MODEL_TYPE} 神经网络")
        print(f" [SYS] 监听端口: ws://{HOST}:{PORT}")
        print("===============================================")
        print("等待前端监控面板接入...")
        await asyncio.Future()

if __name__ == "__main__":
    import os
    asyncio.run(main())