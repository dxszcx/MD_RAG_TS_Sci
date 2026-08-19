import pandas as pd
import numpy as np
from darts import TimeSeries
from darts.models import TFTModel
from darts.dataprocessing.transformers import Scaler
from darts.metrics import mae, mape
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import torch
from darts import concatenate
# 设置随机种子以确保可重复性
from time_series_agent.config.configs import Public_Config, Model_Params_Config
# ==================== 1. 加载数据 ====================
np.random.seed(Public_Config['random_seed'])
print("正在加载数据...")
# 加载CSV文件，指定日期列
full_series = TimeSeries.from_csv(
    Model_Params_Config['train_data_path'],
    time_col="date",          # 时间列名
    parse_dates=True,         # 自动解析日期格式
    fill_missing_dates=True,  # 填补缺失日期
    fillna_value=0.0          # 缺失值填充为0
)

print(f"数据加载完成，总样本数: {len(full_series)}")
print(f"变量列表: {full_series.columns}")

# ==================== 2. 划分训练集和验证集 (8:2) ====================
print("\n正在划分数据集...")
train_ratio = Model_Params_Config['train_ratio']
split_point = int(len(full_series) * train_ratio)

train_series = full_series[:split_point]
val_series = full_series[split_point:]

print(f"训练集样本数: {len(train_series)}, 验证集样本数: {len(val_series)}")

# ==================== 3. 数据缩放（提升模型训练稳定性） ====================
print("\n正在进行数据标准化...")
# 使用训练集拟合缩放器
scaler = Scaler()
train_scaled = scaler.fit_transform(train_series)
val_scaled = scaler.transform(val_series)

# ==================== 4. 创建并配置TFT模型 ====================
print("\n正在创建TFT模型...")

# 创建早停回调
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=Model_Params_Config['patience'],
    min_delta=1e-4,
    mode="min"
)

model = TFTModel(
    # 核心参数：输入10步，输出1步
    input_chunk_length=Model_Params_Config['input_chunk_length'],
    output_chunk_length=Model_Params_Config['output_chunk_length'],
    
    # 模型容量
    hidden_size=Model_Params_Config['tft_hidden_size'],
    lstm_layers=Model_Params_Config['tft_lstm_layers'],
    num_attention_heads=Model_Params_Config['tft_num_attention_heads'],
    
    # 训练参数
    batch_size=Model_Params_Config['batch_size'],
    n_epochs=Model_Params_Config['n_epochs'],
    dropout=Model_Params_Config['tft_dropout'],
    
    # 优化器配置
    optimizer_kwargs={
        "lr": Model_Params_Config['lr']
    },
    
    # 时间特征编码
    add_encoders=Model_Params_Config['tft_add_encoders'],
    
    # 模型保存
    save_checkpoints=True,
    model_name=Model_Params_Config['tft_model_name'],
    work_dir=Model_Params_Config['work_dir'],
    
    # 其他配置
    force_reset=True,
    random_state=Public_Config['random_seed'],
    likelihood=None,
    loss_fn=torch.nn.MSELoss(),
    # 关键：通过 pl_trainer_kwargs 传递回调函数
    pl_trainer_kwargs={
        "callbacks": [early_stopping],
    }
)

print(f"模型创建完成，模型名称: {model.model_name}")
print(f"检查点保存目录: {model.work_dir}")

# ==================== 5. 训练模型 ====================
print("\n开始训练模型（早停机制已启用，patience=5）...")

# 训练模型（verbose 参数在 fit() 中设置）
model.fit(
    series=train_scaled,
    val_series=val_scaled,
    verbose=True  # verbose 保留在这里
)

print("模型训练完成！")

# ==================== 6. 保存模型权重 ====================
print("\n正在保存模型...")


print(f"训练过程中的检查点已保存在: {model.work_dir}/{model.model_name}")

torch.set_float32_matmul_precision("high")

# ============================================================
# 1. 建立 TFTModel
# ============================================================

model = TFTModel(
    input_chunk_length=Model_Params_Config['input_chunk_length'],
    output_chunk_length=Model_Params_Config['output_chunk_length'],

    hidden_size=Model_Params_Config['tft_hidden_size'],
    lstm_layers=Model_Params_Config['tft_lstm_layers'],
    num_attention_heads=Model_Params_Config['tft_num_attention_heads'],

    batch_size=Model_Params_Config['batch_size'],
    n_epochs=Model_Params_Config['n_epochs'],
    dropout=Model_Params_Config['tft_dropout'],

    optimizer_kwargs={
        "lr": Model_Params_Config['lr']
    },

    add_encoders=Model_Params_Config['tft_add_encoders'],

    random_state=Public_Config['random_seed'],

    save_checkpoints=False,
    pl_trainer_kwargs={
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "logger": False,
    },
    likelihood=None,
    loss_fn=torch.nn.MSELoss(),
)

# ============================================================
# 2. 加载最佳 checkpoint 权重
# ============================================================

model.load_weights_from_checkpoint(
    model_name=Model_Params_Config['tft_model_name'],
    work_dir=Model_Params_Config['work_dir'],
    best=True
)

print("✅ 模型加载完成")


# ============================================================
# 3. 构造批量滑动窗口
# ============================================================

print("\n开始构造独立样本窗口...")

input_length = 10

num_samples = 100
indices = list(range(num_samples - input_length))

print(f"共 {len(indices)} 个独立样本待预测")


# 历史输入窗口
historical_windows = [
    val_scaled[idx:idx + input_length]
    for idx in indices
]

# 对应真实未来1步
actual_windows = [
    val_scaled[idx + input_length:idx + input_length + 1]
    for idx in indices
]

print("窗口构造完成")


# ============================================================
# 4. 批量 one-step 预测
# ============================================================

print("\n开始批量预测...")

predictions = model.predict(
    n=1,
    series=historical_windows,
    num_samples=1,
    batch_size=Model_Params_Config['batch_size'],
    verbose=False
)

print("✅ 批量预测完成")


# ============================================================
# 5. 合并预测结果
# ============================================================

forecast_scaled = concatenate(predictions)

val_scaled_for_eval = concatenate(actual_windows)

print(f"预测序列长度: {len(forecast_scaled)}")
print(f"真实序列长度: {len(val_scaled_for_eval)}")


# ============================================================
# 6. 反归一化
# ============================================================

forecast = scaler.inverse_transform(
    forecast_scaled
)

val_original = scaler.inverse_transform(
    val_scaled_for_eval
)


# ============================================================
# 7. 提取 OT
# ============================================================

ot_column = "OT"

ot_true = val_original[ot_column]
ot_pred = forecast[ot_column]


# ============================================================
# 8. 计算指标
# ============================================================

val_mae = mae(
    ot_true,
    ot_pred
)

print("\n验证集评估结果（批量独立 one-step 预测）:")
print(f"  MAE: {val_mae:.4f}")


# ==================== 检查 OT ====================

ot_values = ot_true.values()

print("\nOT真实值检查:")
print(f"  shape: {ot_values.shape}")
print(f"  min: {np.nanmin(ot_values):.6f}")
print(f"  max: {np.nanmax(ot_values):.6f}")
print(f"  NaN数量: {np.isnan(ot_values).sum()}")
print(f"  Inf数量: {np.isinf(ot_values).sum()}")
print(f"  <=0数量: {np.sum(ot_values <= 0)}")


# ==================== MAPE ====================

if np.isnan(ot_values).any():
    print("  MAPE: OT真实值存在 NaN，跳过")

elif np.isinf(ot_values).any():
    print("  MAPE: OT真实值存在 Inf，跳过")

elif np.any(ot_values <= 0):
    print("  MAPE: OT真实值存在 <= 0，跳过")

else:
    val_mape = mape(
        ot_true,
        ot_pred
    )

    print(f"  MAPE: {val_mape:.4f} %")