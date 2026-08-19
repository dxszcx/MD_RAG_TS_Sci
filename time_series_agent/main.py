#!/usr/bin/env python3
"""
时间序列预测Agent系统 - 工业级入口文件
处理原始数据集，构建样本集，取最后一个样本进行预测，保存预测结果。

"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from time_series_agent.graph.agent_graph import ForecastMultiAgentSystem
from time_series_agent.config.configs import (
    LLM_Config, Public_Config
)
from time_series_agent.utils.sample_generator import (
    load_and_convert,
    build_samples,
    parse_timestamp,
)
from time_series_agent.utils.logger import logger

if __name__ == "__main__":
    print("=" * 60)
    print("时间序列科学家")
    print("=" * 60)
    
    # 验证数据文件
    data_path =Public_Config["data_path"]
    if not data_path or not os.path.exists(data_path):
        print(f"错误: 数据文件不存在: {data_path}")
        sys.exit(1)

    print(f"数据文件: {data_path}")

    # 1. 加载数据
    df_all = load_and_convert(data_path,"date", Public_Config["input_columns"])

    # 2. 构建样本集
    X, Y = build_samples(
        df_all,
        Public_Config["input_length"],
        Public_Config["horizon"],
        Public_Config["input_columns"],
        [Public_Config["target_column"]],
        save_dir=Public_Config["image_dir"],
    )

    if len(X) < 1:
        raise ValueError("样本集为空，无法构建最后一个样本")
    X_last = X[-1]
    Y_last = Y[-1]

    # ============================================================
    # 预测阶段
    # ============================================================
    print("初始化时间序列Agent系统...")
    graph = ForecastMultiAgentSystem()

    print("运行时间序列Agent工作流...")
    print(f"样本集: history_len={Public_Config['input_length']}, future_len={Public_Config['horizon']}")
    print("=" * 60)

    # 将 X_last（numpy数组，shape=(history_len, num_dims)）转为 DataFrame 传入
    history_df = pd.DataFrame(
        X_last.reshape(Public_Config["input_length"], -1),
        columns=Public_Config["input_columns"],
    )

    start_time = time.time()
    pipeline_result = graph.run_pipeline(
        raw_history=history_df
    )
    end_time = time.time()

    # ★ 最终处理：用 best_situation 中各模型预测 + Y_last 真值做评估，保存 CSV
    best_sit = pipeline_result["best_situation"]
    if best_sit:
        try:
            from time_series_agent.utils.evaluation_utils import save_final_evaluation_csv
            # 用 Y_last 构造 future_data（与 state 中的 future_data 格式一致）
            y_flat = Y_last.flatten()
            future_data = {Public_Config["target_column"]: y_flat.tolist()}
            csv_path = save_final_evaluation_csv(
                best_situation=best_sit,
                future_data=future_data,
                target_column=Public_Config["target_column"],
                save_dir=Public_Config["image_dir"],
            )
            if csv_path:
                print(f"最终评估 CSV 已保存: {csv_path}")
        except Exception as e:
            print(f"最终评估保存失败（非致命）: {e}")
    else:
        print("未获取到 best_situation 数据，无法保存评估 CSV")

    execution_time = end_time - start_time
    print(f"\n总执行时间: {execution_time:.2f} 秒 ({execution_time/60:.2f} 分钟)")

    print("\n" + "=" * 60)
    print("工作流执行完成!")
    print("=" * 60)
