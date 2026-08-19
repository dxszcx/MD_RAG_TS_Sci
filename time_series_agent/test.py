"""
测试 ModelEvalAgent_Config 中配置的所有模型。
参考 main.py 获取最后一个样本（512:96 划分），
逐个调用模型预测函数，使用 calculate_metrics_multi_model 评估并打印结果。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from time_series_agent.config.configs import (
    Public_Config,
    ModelEvalAgent_Config,
)
from time_series_agent.utils.model_library import get_model_function
from time_series_agent.utils.evaluation_utils import calculate_metrics_multi_model
from time_series_agent.utils.sample_generator import (
    load_and_convert,
    split_dataset,
    build_samples,
    parse_timestamp,
)


# ============================================================
# 1. 加载数据（参考 main.py）
# ============================================================
data_path = Public_Config["data_path"]
input_length = Public_Config["input_length"]    # 512
horizon = Public_Config["horizon"]              # 96
input_features = Public_Config["input_columns"]
target_col = Public_Config["target_column"]

df_all = load_and_convert(
    data_path,
    date_column="date",
    value_columns=input_features,
)

# 划分数据集（前一半 RAG，后一半测试）
test_file, rag_file = split_dataset(
    df_all,
    save_dir="./test_output",
    history_len=input_length,
    future_len=horizon,
)

# 加载测试数据
df_test = pd.read_csv(test_file)
if "date" in df_test.columns:
    df_test["date"] = df_test["date"].apply(parse_timestamp)
    df_test = df_test.set_index("date")
    if "date" in df_test.columns:
        df_test = df_test.drop(columns=["date"])

# 构建样本集
X, Y = build_samples(
    df_test,
    input_length,
    horizon,
    input_features,
    [target_col],
    save_dir="./test_output",
)

if len(X) < 1:
    raise ValueError("样本集为空，无法获取最后一个样本")

# 取最后一个样本
X_last = X[-1]  # shape: (512, n_features)
Y_last = Y[-1]  # shape: (96, 1) 或 (96,)

# 将 X_last 转为 DataFrame（参考 main.py L114-117）
history_df = pd.DataFrame(
    X_last.reshape(input_length, -1),
    columns=input_features,
)

# Y_true 展平为 1D
y_true = Y_last.flatten()

print(f"最后一个样本: X_last shape={X_last.shape}, Y_last shape={Y_last.shape}")
print(f"history_df shape={history_df.shape}, columns={list(history_df.columns)}")

# ============================================================
# 2. 逐个测试模型
# ============================================================
# available_models = ModelEvalAgent_Config["available_models"]
available_models={"Dlinear"}
print(f"待测试模型列表: {available_models}")

predictions_dict = {}
for model_name in available_models:
    try:
        model_fn = get_model_function(model_name)

        # 所有模型签名统一为 (df, horizon)
        pred = model_fn(history_df, horizon)

        pred_arr = np.asarray(pred, dtype=np.float64).flatten()
        if len(pred_arr) < horizon:
            raise RuntimeError(
                f"模型 {model_name} 预测长度不足: {len(pred_arr)} < {horizon}"
            )
        predictions_dict[model_name] = pred_arr[:horizon].tolist()
        print(f"[OK] {model_name} 预测完成，长度={len(pred_arr)}")

    except Exception as e:
        print(f"[FAIL] {model_name} 预测失败: {type(e).__name__}: {e}")

# ============================================================
# 3. 评估并打印结果
# ============================================================
if predictions_dict:
    metrics = calculate_metrics_multi_model(y_true, predictions_dict)
    print("\n" + "=" * 70)
    print("模型评估结果 (按 MSE 升序)")
    print("=" * 70)
    print(f"{'模型':<18} {'MAE':>12} {'MSE':>12} {'MAPE(%)':>12}")
    print("-" * 70)

    # 按 MSE 升序排列
    sorted_models = sorted(metrics.items(), key=lambda x: x[1].get("MSE", float("inf")))

    for model_name, m in sorted_models:
        mae = m.get("MAE", "N/A")
        mse = m.get("MSE", "N/A")
        mape = m.get("MAPE", "N/A")
        if isinstance(mae, float):
            print(f"{model_name:<18} {mae:>12.6f} {mse:>12.6f} {mape:>12.4f}")
        else:
            print(f"{model_name:<18} {str(mae):>12} {str(mse):>12} {str(mape):>12}")

    print("=" * 70)
else:
    print("没有模型预测成功，无法评估")