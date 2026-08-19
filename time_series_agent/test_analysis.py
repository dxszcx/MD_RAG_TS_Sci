#!/usr/bin/env python3
"""
测试数据分析Agent脚本（多变量版本）
随机生成512步的多变量处理后数据，通过分析agent处理，打印数据分析报告
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

# 配置
config = {
    "llm_provider": "openai",
    "llm_model": "Qwen/Qwen3.5-35B-A3B",
    "llm_api_base": "https://api.siliconflow.cn/v1",
    "llm_api_key": "sk-opnidtrqafluhcbtklzzzzqkxbocejstqsaxajvfvzzedtbu",
    "llm_temperature": 0.1,
    "llm_max_tokens": 4000,
    "input_columns": ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
    "target_column": 'OT'
}


def generate_multivariate_time_series(n):
    """
    生成多变量时间序列数据（7个变量），模拟ETTh1数据集风格

    参数:
        n: 数据点数量，默认512

    返回:
        pd.DataFrame: 包含7列的时间序列数据，索引为时间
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

    # 基础信号3：MUFL独立（包含低频趋势和24小时周期）
    base_3 = 55 + 0.04 * t + 6 * np.sin(2 * np.pi * t / 24 + 1.0)

    # 基础信号4：LULL独立
    base_4 = 42 + 0.04 * t + 3 * np.sin(2 * np.pi * t / 24 + 1.5)

    data_dict = {
        'HUFL': base_1 + np.random.normal(0, 0.5, n),
        'LUFL': base_1 * 0.95 + np.random.normal(0, 0.5, n),
        'HULL': base_2 + np.random.normal(0, 0.5, n),
        'MULL': base_2 * 0.92 + np.random.normal(0, 0.5, n),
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


class SimpleCacheManager:
    """简单的缓存管理器，用于测试"""

    def __init__(self):
        self.cache = {}

    def get_cache(self, key, slice_id, module):
        """获取缓存数据"""
        cache_key = f"{key}_{slice_id}_{module}"
        return self.cache.get(cache_key)

    def add_cache(self, key, value, slice_id, module):
        """添加缓存数据"""
        cache_key = f"{key}_{slice_id}_{module}"
        self.cache[cache_key] = value
        print(f"[缓存] 已保存: {key} (slice={slice_id}, module={module})")

    def initialize_cache(self):
        """初始化缓存（兼容原CacheManager接口）"""
        pass


if __name__ == "__main__":
    from time_series_agent.agents.analysis_agent import AnalysisAgent

    print("=" * 60)
    print("测试数据分析Agent（多变量版本）")
    print("=" * 60)

    # 1. 生成多变量数据（512步）
    print("\n1. 生成多变量时间序列数据...")
    cleaned_data = generate_multivariate_time_series(512)

    print(f"数据形状: {cleaned_data.shape}")
    print(f"列名: {list(cleaned_data.columns)}")
    print(f"数据预览（前5行）:")
    print(cleaned_data.head())
    print(f"\n缺失值统计:")
    print(cleaned_data.isnull().sum())
    print(f"\n各列基本统计量:")
    print(cleaned_data.describe())

    # 2. 初始化缓存管理器并存储数据
    print("\n2. 初始化缓存管理器并存储数据...")
    cache_manager = SimpleCacheManager()
    cache_manager.initialize_cache()

    slice_id = 0

    # 将DataFrame转换为字典格式存储（保持多列结构）
    data_dict = cleaned_data.to_dict(orient='list')
    cache_manager.add_cache(
        key='cleaned_data',
        value=data_dict,
        slice_id=slice_id,
        module='analysis'
    )
    print(f"数据已存入缓存: slice={slice_id}, module='analysis', key='cleaned_data'")

    # 3. 创建并运行数据分析Agent
    print("\n3. 创建并运行数据分析Agent...")
    print("=" * 50)

    analysis_agent = AnalysisAgent(
        cache_manager=cache_manager,
        slice_id=slice_id,
        module="analysis",
        data_key="cleaned_data",
        model=config.get("llm_model", "qwen/qwen3.5-397b-a17b"),
        config=config
    )

    try:
        print("\n开始生成数据分析报告...\n")
        analysis_report = analysis_agent.run()

        print("\n" + "=" * 60)
        print("✅ 数据分析测试完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 数据分析失败: {e}")
        import traceback

        traceback.print_exc()