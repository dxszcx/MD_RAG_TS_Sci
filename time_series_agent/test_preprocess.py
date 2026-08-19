#!/usr/bin/env python3
"""
测试预处理agent脚本（多变量版本）
随机生成包含7个变量的时间序列数据，调用预处理agent进行处理
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 导入配置中的列定义
from time_series_agent.config.default_config import input_columns, target_column

config = {
    "llm_provider": "openai",
    "llm_model": "Qwen/Qwen3.5-35B-A3B",
    "llm_api_base": "https://api.siliconflow.cn/v1",
    "llm_api_key": "sk-opnidtrqafluhcbtklzzzzqkxbocejstqsaxajvfvzzedtbu",
    "llm_temperature": 0.1,
    "llm_max_tokens": 4000,
    "preprocess": {
        "outlier_threshold": 1.5
    },
    "input_columns": input_columns,
    "target_column": target_column
}


def generate_multivariate_time_series(n):
    """
    生成多变量时间序列数据（7个变量）

    参数:
        n: 数据点数量，默认50（至少50才能保证有缺失值）

    返回:
        pd.DataFrame: 包含7列的时间序列数据
    """
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    date_range = [start_time + timedelta(hours=i) for i in range(n)]

    np.random.seed(42)

    # 各变量的基础参数（不同均值、趋势、季节幅度）
    variable_params = {
        'HUFL': {'base': 50.0, 'trend_slope': 0.08, 'season_amp': 5.0, 'noise_scale': 3.0},
        'HULL': {'base': 45.0, 'trend_slope': 0.06, 'season_amp': 4.0, 'noise_scale': 2.5},
        'MUFL': {'base': 55.0, 'trend_slope': 0.05, 'season_amp': 6.0, 'noise_scale': 3.5},
        'MULL': {'base': 40.0, 'trend_slope': 0.07, 'season_amp': 3.5, 'noise_scale': 2.0},
        'LUFL': {'base': 48.0, 'trend_slope': 0.04, 'season_amp': 4.5, 'noise_scale': 2.8},
        'LULL': {'base': 42.0, 'trend_slope': 0.09, 'season_amp': 3.0, 'noise_scale': 2.2},
        'OT': {'base': 52.0, 'trend_slope': 0.10, 'season_amp': 5.5, 'noise_scale': 3.2}
    }

    data_dict = {}
    for var_name, params in variable_params.items():
        base = params['base']
        trend = np.linspace(0, params['trend_slope'] * n, n)
        seasonality = params['season_amp'] * np.sin(2 * np.pi * np.arange(n) / 24 + np.random.uniform(0, 2*np.pi))
        noise = np.random.normal(0, params['noise_scale'], n)

        values = base + trend + seasonality + noise

        # 引入缺失值（约5%）
        missing_count = max(1, int(n * 0.05)) if n >= 20 else int(n * 0.05)
        if missing_count > 0:
            missing_indices = np.random.choice(n, size=missing_count, replace=False)
            values[missing_indices] = np.nan

        # 引入异常值（约3%）
        outlier_count = max(1, int(n * 0.03)) if n >= 33 else int(n * 0.03)
        if outlier_count > 0:
            outlier_indices = np.random.choice(n, size=outlier_count, replace=False)
            for idx in outlier_indices:
                if np.random.rand() > 0.5:
                    values[idx] = values[idx] + 30
                else:
                    values[idx] = values[idx] - 30

        data_dict[var_name] = values

    df = pd.DataFrame(data_dict, index=pd.DatetimeIndex(date_range))

    return df


def print_comparison_table(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame):
    """
    打印预处理前后的数据对比表格
    """
    print("\n" + "=" * 80)
    print("6. 预处理前后数据详细对比（每列）")
    print("=" * 80)

    for col in raw_df.columns:
        print(f"\n{'='*80}")
        print(f"【列: {col}】")
        print(f"{'='*80}")

        # 获取原始数据和处理后数据
        raw_values = raw_df[col].values
        cleaned_values = cleaned_df[col].values

        # 创建对比DataFrame
        compare_df = pd.DataFrame({
            '原始数据': raw_values,
            '处理后数据': cleaned_values
        }, index=raw_df.index)

        print("\n完整数据对比:")
        print(compare_df.to_string())

        # 计算差异
        diff = cleaned_values - raw_values
        diff_mask = ~np.isnan(raw_values) & ~np.isnan(cleaned_values)
        diff_valid = diff[diff_mask]

        print(f"\n差异统计（处理后 - 原始）:")
        print(f"  最大变化: {diff_valid.max():.6f}" if len(diff_valid) > 0 else "  最大变化: N/A")
        print(f"  最小变化: {diff_valid.min():.6f}" if len(diff_valid) > 0 else "  最小变化: N/A")
        print(f"  平均变化: {diff_valid.mean():.6f}" if len(diff_valid) > 0 else "  平均变化: N/A")

        # 统计哪些位置发生了变化（非NaN且差值不为0）
        changed_mask = ~np.isnan(raw_values) & ~np.isnan(cleaned_values) & (diff != 0)
        changed_indices = raw_df.index[changed_mask]
        print(f"  发生变化的行数: {len(changed_indices)}")

        if len(changed_indices) > 0:
            print(f"  发生变化的行索引: {list(changed_indices)[:10]}")  # 只显示前10个


def print_statistics_comparison(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame):
    """
    打印预处理前后的统计量对比
    """
    print("\n" + "=" * 80)
    print("7. 预处理前后统计量对比（每列）")
    print("=" * 80)

    # 定义统计量函数
    def get_stats(series):
        stats = {
            '数量': series.count(),
            '均值': series.mean(),
            '标准差': series.std(),
            '最小值': series.min(),
            '25%分位数': series.quantile(0.25),
            '中位数': series.median(),
            '75%分位数': series.quantile(0.75),
            '最大值': series.max(),
            '缺失值数量': series.isna().sum(),
            '缺失值比例': series.isna().sum() / len(series) * 100,
            '偏度': series.skew(),
            '峰度': series.kurtosis()
        }
        return stats

    for col in raw_df.columns:
        print(f"\n{'='*80}")
        print(f"【列: {col}】")
        print(f"{'='*80}")

        raw_stats = get_stats(raw_df[col])
        cleaned_stats = get_stats(cleaned_df[col])

        # 创建对比表格
        compare_stats = pd.DataFrame({
            '原始数据': raw_stats,
            '处理后数据': cleaned_stats,
            '变化': {k: cleaned_stats.get(k, np.nan) - raw_stats.get(k, np.nan)
                    if isinstance(cleaned_stats.get(k, np.nan), (int, float))
                    and isinstance(raw_stats.get(k, np.nan), (int, float)) else None
                    for k in raw_stats.keys()}
        })

        # 格式化显示
        print(compare_stats.to_string(float_format=lambda x: f"{x:.4f}" if isinstance(x, (int, float)) and not np.isnan(x) else str(x)))


def print_missing_values_details(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame):
    """
    打印缺失值详情
    """
    print("\n" + "=" * 80)
    print("8. 缺失值处理详情")
    print("=" * 80)

    raw_missing = raw_df.isnull().sum()
    cleaned_missing = cleaned_df.isnull().sum()

    missing_df = pd.DataFrame({
        '原始缺失值数量': raw_missing,
        '处理后缺失值数量': cleaned_missing,
        '填充数量': raw_missing - cleaned_missing
    })

    print("\n缺失值统计:")
    print(missing_df.to_string())

    # 显示每个列原始数据中缺失值的具体位置
    print("\n原始数据中各列的缺失值位置:")
    for col in raw_df.columns:
        missing_indices = raw_df[col][raw_df[col].isna()].index
        if len(missing_indices) > 0:
            print(f"  {col}: {list(missing_indices)}")
        else:
            print(f"  {col}: 无缺失值")


def print_outlier_details(raw_df: pd.DataFrame, agent):
    """
    打印异常值检测详情（从缓存中获取）
    """
    print("\n" + "=" * 80)
    print("9. 异常值检测与处理详情")
    print("=" * 80)

    if agent.cache_manager:
        strategies = agent.cache_manager.get_cache('preprocess_strategies', None, 'preprocess')
        if strategies:
            for col, strategy in strategies.items():
                print(f"\n--- {col} ---")
                print(f"  异常值检测策略: {strategy.get('outlier_detect_strategy', 'N/A')}")
                print(f"  异常值处理策略: {strategy.get('outlier_handle_strategy', 'N/A')}")
                outlier_info = strategy.get('outlier_info', {})
                if outlier_info and outlier_info.get('count', 0) > 0:
                    print(f"  检测到异常值数量: {outlier_info.get('count', 0)}")
                    print(f"  异常值详情: {outlier_info.get('columns', {})}")
                else:
                    print(f"  检测到异常值数量: 0")
        else:
            print("未找到预处理策略缓存")
    else:
        print("缓存管理器未设置，无法获取异常值详情")


if __name__ == "__main__":
    from time_series_agent.agents.preprocess_agent import PreprocessAgent

    print("=" * 60)
    print("测试预处理Agent（多变量版本）")
    print("=" * 60)

    # 生成多变量数据（使用30个数据点）
    raw_data = generate_multivariate_time_series(50)

    print("\n1. 生成的原始多变量时间序列数据:")
    print("-" * 50)
    print(f"数据形状: {raw_data.shape}")
    print(f"列名: {list(raw_data.columns)}")
    print("\n原始数据完整内容:")
    print(raw_data.to_string())
    print(f"\n缺失值统计:")
    print(raw_data.isnull().sum())
    print(f"\n各列基本统计量:")
    print(raw_data.describe())

    print("\n" + "=" * 50)
    print("2. 调用预处理Agent进行处理...")
    print("=" * 50)

    try:
        # 初始化预处理Agent
        agent = PreprocessAgent(config=config)

        # 执行预处理
        cleaned_data = agent.run(raw_data)

        print("\n3. 处理后的多变量时间序列数据:")
        print("-" * 50)
        print(f"数据形状: {cleaned_data.shape}")
        print(f"列名: {list(cleaned_data.columns)}")
        print("\n处理后数据完整内容:")
        print(cleaned_data.to_string())
        print(f"\n处理后缺失值统计:")
        print(cleaned_data.isnull().sum())

        print("\n" + "=" * 50)
        print("4. 预处理策略摘要:")
        print("=" * 50)

        # 如果缓存管理器可用，尝试获取策略信息
        if agent.cache_manager:
            strategies = agent.cache_manager.get_cache('preprocess_strategies', None, 'preprocess')
            if strategies:
                for col, strategy in strategies.items():
                    print(f"\n--- {col} ---")
                    print(f"  缺失值策略: {strategy.get('missing_value_strategy', 'N/A')}")
                    print(f"  异常值检测: {strategy.get('outlier_detect_strategy', 'N/A')}")
                    print(f"  异常值处理: {strategy.get('outlier_handle_strategy', 'N/A')}")
                    print(f"  实际缺失值数量: {strategy.get('actual_missing_count', 0)}")
                    if 'outlier_info' in strategy:
                        print(f"  检测到异常值数量: {strategy['outlier_info'].get('count', 0)}")
            else:
                print("未找到预处理策略缓存")
        else:
            print("缓存管理器未设置")

        # ============ 新增：详细的统计量对比 ============
        print_statistics_comparison(raw_data, cleaned_data)

        # ============ 新增：数据详细对比 ============
        print_comparison_table(raw_data, cleaned_data)

        # ============ 新增：缺失值详情 ============
        print_missing_values_details(raw_data, cleaned_data)

        # ============ 新增：异常值详情 ============
        print_outlier_details(raw_data, agent)

        print("\n" + "=" * 80)
        print("✅ 多变量预处理测试完成！")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ 预处理失败: {e}")
        import traceback
        traceback.print_exc()