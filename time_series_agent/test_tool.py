#!/usr/bin/env python3
"""
测试数据分析工具库（多变量版本）
随机生成步长为512的预处理好的多变量样本，调用各个工具并打印结果
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from time_series_agent.utils.data_analysis_tools import (
    get_basic_stats,
    analyze_trends,
    detect_seasonality,
    check_stationarity,
    analyze_correlations,
    basic_stats_tool,
    trend_analysis_tool,
    seasonality_tool,
    stationarity_tool,
    correlation_tool
)

# 配置列名
INPUT_COLUMNS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL']
target_column = 'OT'
ALL_COLUMNS = INPUT_COLUMNS + [target_column]


def generate_multivariate_time_series(n):
    """
    生成多变量时间序列数据（7个变量），模拟ETTh1数据集风格
    包含强共线性变量对，用于测试相关性分析工具
    """
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    date_range = [start_time + timedelta(hours=i) for i in range(n)]

    np.random.seed(42)
    t = np.arange(n)

    # ============ 生成共享基础信号（引入共线性） ============
    # 基础信号1：HUFL和LUFL共享（相关系数 ~0.95）
    base_1 = 50 + 0.05 * t + 5 * np.sin(2 * np.pi * t / 24)

    # 基础信号2：HULL和MULL共享（相关系数 ~0.92）
    base_2 = 45 + 0.03 * t + 4 * np.sin(2 * np.pi * t / 24 + 0.5)

    # 基础信号3：MUFL独立
    base_3 = 55 + 0.04 * t + 6 * np.sin(2 * np.pi * t / 24 + 1.0)

    # 基础信号4：LULL独立
    base_4 = 42 + 0.04 * t + 3 * np.sin(2 * np.pi * t / 24 + 1.5)

    data_dict = {
        'HUFL': base_1 + np.random.normal(0, 0.5, n),
        'LUFL': base_1 * 0.95 + np.random.normal(0, 0.5, n),  # 与HUFL高度相关
        'HULL': base_2 + np.random.normal(0, 0.5, n),
        'MULL': base_2 * 0.92 + np.random.normal(0, 0.5, n),  # 与HULL高度相关
        'MUFL': base_3 + np.random.normal(0, 1.0, n),
        'LULL': base_4 + np.random.normal(0, 1.0, n),
    }

    df = pd.DataFrame(data_dict, index=pd.DatetimeIndex(date_range))

    # ============ 生成OT（目标变量） ============
    df['OT'] = (
            52 + 0.07 * t
            + 0.6 * df['HUFL']
            - 0.2 * df['MULL']
            + 3 * np.sin(2 * np.pi * t / 24 + 2.0)
            + np.random.normal(0, 1.5, n)
    )

    return df


def print_section(title, char):
    """打印分节标题"""
    print("\n" + char * 80)
    print(f"  {title}")
    print(char * 80)


def print_json_result(result, max_items):
    """格式化打印JSON结果"""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except:
            print(result)
            return

    # 如果结果太大，截断显示
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, list) and len(value) > 10 and max_items:
                print(f"  {key}: [{len(value)} 项，仅显示前{max_items}项]")
                for item in value[:max_items]:
                    print(f"    {item}")
                if len(value) > max_items:
                    print(f"    ... 还有 {len(value) - max_items} 项")
            else:
                print(f"  {key}: {value}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def test_basic_stats(df):
    """测试基本统计量工具"""
    print_section("1. basic_stats_tool - 基本统计量")

    # 直接调用函数
    result = get_basic_stats(df)
    print("\n【get_basic_stats 返回结果】")
    for col, stats in result.items():
        print(f"\n--- {col} ---")
        for k, v in stats.items():
            print(f"  {k}: {v}")

    # 测试Tool版本
    print("\n【basic_stats_tool (JSON格式)】")
    result_json = basic_stats_tool(df)
    parsed = json.loads(result_json)
    for col, stats in parsed.items():
        print(f"\n--- {col} ---")
        for k, v in stats.items():
            print(f"  {k}: {v}")


def test_trend_analysis(df):
    """测试趋势分析工具"""
    print_section("2. trend_analysis_tool - 趋势分析")

    # 直接调用函数
    result = analyze_trends(df)
    print("\n【analyze_trends 返回结果】")
    for col, info in result.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            print(f"  {k}: {v}")

    # 测试Tool版本
    print("\n【trend_analysis_tool (JSON格式)】")
    result_json = trend_analysis_tool(df)
    parsed = json.loads(result_json)
    for col, info in parsed.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            print(f"  {k}: {v}")


def test_seasonality(df):
    """测试季节性检测工具"""
    print_section("3. seasonality_tool - 季节性检测")

    # 直接调用函数
    result = detect_seasonality(df, max_lag=50)
    print("\n【detect_seasonality 返回结果】")
    for col, info in result.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            print(f"  {k}: {v}")

    # 测试Tool版本
    print("\n【seasonality_tool (JSON格式)】")
    result_json = seasonality_tool(df, max_lag=50)
    parsed = json.loads(result_json)
    for col, info in parsed.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            print(f"  {k}: {v}")


def test_stationarity(df):
    """测试平稳性检验工具"""
    print_section("4. stationarity_tool - 平稳性检验")

    # 直接调用函数
    result = check_stationarity(df)
    print("\n【check_stationarity 返回结果】")
    for col, info in result.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            if k == 'critical_values' and v:
                print(f"  {k}:")
                for level, val in v.items():
                    print(f"    {level}: {val}")
            else:
                print(f"  {k}: {v}")

    # 测试Tool版本
    print("\n【stationarity_tool (JSON格式)】")
    result_json = stationarity_tool(df)
    parsed = json.loads(result_json)
    for col, info in parsed.items():
        print(f"\n--- {col} ---")
        for k, v in info.items():
            if k == 'critical_values' and v:
                print(f"  {k}:")
                for level, val in v.items():
                    print(f"    {level}: {val}")
            else:
                print(f"  {k}: {v}")


def test_correlation(df):
    """测试相关性分析工具"""
    print_section("5. correlation_tool - 变量关系分析")

    # 直接调用函数
    result = analyze_correlations(
        df,
        input_columns=INPUT_COLUMNS,
        target_column=target_column
    )
    print("\n【analyze_correlations 返回结果】")

    print(f"\n目标变量: {result['target']}")

    print("\n--- 目标变量与输入变量的关系 ---")
    for rel in result['target_relations']:
        print(f"  {rel['feature']}:")
        print(f"    Pearson: {rel['pearson']}")
        print(f"    Spearman: {rel['spearman']}")
        print(f"    互信息: {rel['mutual_information']}")
        print(f"    p值: {rel['p_value']}")

    print("\n--- 共线性检测 (高相关对) ---")
    if result['collinearity_pairs']:
        for pair in result['collinearity_pairs']:
            print(f"  {pair['feature_1']} ↔ {pair['feature_2']}: {pair['pearson']} ({pair['severity']})")
    else:
        print("  未检测到高共线性对")

    print("\n--- 变量聚类 ---")
    if result['variable_clusters']:
        for cluster in result['variable_clusters']:
            print(f"  Cluster {cluster['cluster_id']}: {cluster['variables']}")
    else:
        print("  无聚类结果")

    print("\n--- 图统计 ---")
    for k, v in result['graph_statistics'].items():
        print(f"  {k}: {v}")

    # 测试Tool版本
    print("\n【correlation_tool (JSON格式)】")
    result_json = correlation_tool(df, INPUT_COLUMNS, target_column)
    parsed = json.loads(result_json)

    print(f"\n目标变量: {parsed['target']}")

    print("\n--- 目标变量与输入变量的关系 ---")
    for rel in parsed['target_relations']:
        print(f"  {rel['feature']}: Pearson={rel['pearson']}, Spearman={rel['spearman']}, MI={rel['mutual_information']}")

    print("\n--- 共线性检测 ---")
    if parsed['collinearity_pairs']:
        for pair in parsed['collinearity_pairs']:
            print(f"  {pair['feature_1']} ↔ {pair['feature_2']}: {pair['pearson']}")
    else:
        print("  未检测到高共线性对")


def test_all_tools(df):
    """运行所有工具测试"""
    print_section("📊 多变量数据分析工具测试", char='=')
    print(f"\n数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")

    test_basic_stats(df)
    test_trend_analysis(df)
    test_seasonality(df)
    test_stationarity(df)
    test_correlation(df)

    print_section("✅ 所有测试完成", char='=')


if __name__ == "__main__":
    print("=" * 80)
    print("  多变量数据分析工具测试脚本")
    print("=" * 80)

    # 生成测试数据（512步）
    print("\n生成测试数据...")
    df = generate_multivariate_time_series(512)

    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"数据预览:\n{df.head(10)}")

    # 运行所有测试
    test_all_tools(df)