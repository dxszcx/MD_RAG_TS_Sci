import pandas as pd
import numpy as np
from darts import TimeSeries
from darts.models import TCNModel
from darts.dataprocessing.transformers import Scaler
from darts.metrics import mae, mape
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import torch
from darts import concatenate
from time_series_agent.config.configs import Public_Config, Model_Params_Config
# 设置随机种子以确保可重复性
np.random.seed(Public_Config['random_seed'])
torch.manual_seed(Public_Config['random_seed'])

# ==================== 1. 加载数据 ====================
print("正在加载数据...")
full_series = TimeSeries.from_csv(
    Model_Params_Config['train_data_path'],
    time_col="date",
    parse_dates=True,
    fill_missing_dates=True,
    fillna_value=0.0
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

# ==================== 3. 数据缩放 ====================
print("\n正在进行数据标准化...")
scaler = Scaler()
train_scaled = scaler.fit_transform(train_series)
val_scaled = scaler.transform(val_series)

# ==================== 4. 创建并配置TCN模型 ====================
print("\n正在创建TCN模型...")

# 创建早停回调
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=Model_Params_Config['patience'],
    min_delta=1e-4,
    mode="min"
)

model = TCNModel(
    # 核心参数
    input_chunk_length=Model_Params_Config['input_chunk_length'],           # 过去10步
    output_chunk_length=Model_Params_Config['output_chunk_length'],
    
    # TCN特定参数
    num_filters=Model_Params_Config['tcn_num_filters'],        # 每层卷积核数量
    kernel_size=Model_Params_Config['tcn_kernel_size'],                   # 卷积核大小
    dilation_base=Model_Params_Config['tcn_dilation_base'],                 # 膨胀基数
    weight_norm=False,                # 是否使用权重归一化
    
    # 模型容量
    num_layers=Model_Params_Config['tcn_num_layers'],                    # TCN层数
    dropout=Model_Params_Config['tcn_dropout'],                     # Dropout率
    
    # 训练参数
    batch_size=Model_Params_Config['batch_size'],
    n_epochs=Model_Params_Config['n_epochs'],
    
    # 优化器配置
    optimizer_kwargs={
        "lr": Model_Params_Config['lr']
    },
    
    # 损失函数
    loss_fn=torch.nn.MSELoss(),
    
    # 模型保存
    save_checkpoints=True,
    model_name=Model_Params_Config['tcn_model_name'],
    work_dir=Model_Params_Config['work_dir'],
    
    # 其他配置
    force_reset=True,
    random_state=Public_Config['random_seed'],
    
    # 通过 pl_trainer_kwargs 传递回调函数
    pl_trainer_kwargs={
        "callbacks": [early_stopping],
    }
)

print(f"模型创建完成，模型名称: {model.model_name}")
print(f"检查点保存目录: {model.work_dir}")

# ==================== 5. 训练模型 ====================
print("\n开始训练模型（早停机制已启用，patience=5）...")

model.fit(
    series=train_scaled,
    val_series=val_scaled,
    verbose=True
)

print("模型训练完成！")

# ==================== 6. 保存模型权重 ====================
print("\n正在保存模型...")
print(f"训练过程中的检查点已保存在: {model.work_dir}/{model.model_name}")

# ============================================================
# 7. 加载最佳 checkpoint 权重进行预测
# ============================================================

# 重新创建模型用于加载权重（与训练时配置一致）
eval_model = TCNModel(
    input_chunk_length=Model_Params_Config['input_chunk_length'],
    output_chunk_length=Model_Params_Config['output_chunk_length'],
    num_filters=Model_Params_Config['tcn_num_filters'],
    kernel_size=Model_Params_Config['tcn_kernel_size'],
    dilation_base=Model_Params_Config['tcn_dilation_base'],
    weight_norm=False,
    num_layers=Model_Params_Config['tcn_num_layers'],
    dropout=Model_Params_Config['tcn_dropout'],
    batch_size=Model_Params_Config['batch_size'],
    n_epochs=Model_Params_Config['n_epochs'],
    optimizer_kwargs={"lr": Model_Params_Config['lr']},
    loss_fn=torch.nn.MSELoss(),
    random_state=Public_Config['random_seed'],
    save_checkpoints=False,
    pl_trainer_kwargs={
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "logger": False,
    }
)

# 加载最佳检查点
eval_model.load_weights_from_checkpoint(
    model_name=Model_Params_Config['tcn_model_name'],
    work_dir=Model_Params_Config['work_dir'],
    best=True
)

print("✅ 模型加载完成")

# ============================================================
# 8. 构造批量滑动窗口
# ============================================================

print("\n开始构造独立样本窗口...")

input_length = 10

num_samples = len(val_scaled) - input_length
indices = list(range(num_samples))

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
# 9. 批量 one-step 预测
# ============================================================

print("\n开始批量预测...")

predictions = eval_model.predict(
    n=1,
    series=historical_windows,
    num_samples=1,
    batch_size=Model_Params_Config['batch_size'],
    verbose=True
)

print("✅ 批量预测完成")

# ============================================================
# 10. 合并预测结果
# ============================================================

forecast_scaled = concatenate(predictions)
val_scaled_for_eval = concatenate(actual_windows)

print(f"预测序列长度: {len(forecast_scaled)}")
print(f"真实序列长度: {len(val_scaled_for_eval)}")

# ============================================================
# 11. 反归一化
# ============================================================

forecast = scaler.inverse_transform(forecast_scaled)
val_original = scaler.inverse_transform(val_scaled_for_eval)

# ============================================================
# 12. 提取所有变量进行多变量评估
# ============================================================

print("\n验证集评估结果（批量独立 one-step 预测）:")

# 对所有变量计算MAE
for col in val_original.columns:
    true_col = val_original[col]
    pred_col = forecast[col]
    
    mae_val = mae(true_col, pred_col)
    print(f"  {col} MAE: {mae_val:.4f}")


print("\n脚本执行完成！")