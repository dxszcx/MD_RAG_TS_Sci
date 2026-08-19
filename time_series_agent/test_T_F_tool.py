#!/usr/bin/env python3
"""
测试频域分析和时频域分析工具（多变量版本）
随机生成步长为512的预处理好的多变量样本，调用工具并打印结果
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import sys
import os
import time

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from time_series_agent.agents.analysis_agent import AnalysisAgent
from time_series_agent.config.default_config import input_columns, target_column

# 配置
CONFIG = {
    "llm_provider": "openai",
    "llm_model": "Qwen/Qwen3.5-35B-A3B",
    "llm_api_base": "https://api.siliconflow.cn/v1",
    "llm_api_key": "sk-opnidtrqafluhcbtklzzzzqkxbocejstqsaxajvfvzzedtbu",
    "llm_temperature": 0.1,
    "llm_max_tokens": 4000,
    "input_columns": input_columns,
    "target_column": target_column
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


def print_section(title, char):
    """打印分节标题"""
    print("\n" + char * 80)
    print(f"  {title}")
    print(char * 80)


def print_json_result(result, max_display):
    """格式化打印JSON结果"""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except:
            print(result)
            return

    if isinstance(result, dict):
        for key, value in result.items():
            if key in ['frequency_statistics', 'time_frequency_statistics']:
                print(f"\n  {key}:")
                for col, stats in value.items():
                    print(f"    --- {col} ---")
                    for k, v in stats.items():
                        if isinstance(v, dict):
                            print(f"      {k}: {v}")
                        elif isinstance(v, list):
                            if len(v) > 5:
                                print(f"      {k}: {v[:5]}... (共{len(v)}项)")
                            else:
                                print(f"      {k}: {v}")
                        else:
                            print(f"      {k}: {v}")
            elif key.endswith('_summary'):
                print(f"\n  {key}:\n{value}")
            elif key == 'image_path':
                print(f"\n  {key}: {value}")
            elif key == 'parse_error':
                print(f"\n  {key}: {value}")
            elif key == 'raw_response':
                print(f"\n  {key}:\n{value[:500]}..." if len(str(value)) > 500 else f"\n  {key}:\n{value}")
            else:
                print(f"  {key}: {value}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def test_frequency_analysis_tool():
    """测试频域分析工具"""
    print_section("📊 频域分析工具测试 (frequency_analysis_tool)")

    # 生成测试数据
    print("\n生成测试数据 (512步)...")
    df = generate_multivariate_time_series(512)
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")

    # 创建缓存管理器
    cache_manager = SimpleCacheManager()
    cache_manager.add_cache('cleaned_data', df.to_dict(), slice_id=0, module='preprocess')

    # 创建AnalysisAgent
    print("\n初始化 AnalysisAgent...")
    agent = AnalysisAgent(
        cache_manager=cache_manager,
        slice_id=0,
        module='analysis',
        data_key='cleaned_data',
        config=CONFIG
    )

    # 直接调用频域分析工具
    print("\n调用 frequency_analysis_tool...")
    tool = agent._create_frequency_analysis_tool()

    try:
        result_json = tool.func()
        result = json.loads(result_json)

        print("\n" + "=" * 60)
        print("频域分析结果:")
        print("=" * 60)
        print_json_result(result)

        print("\n" + "=" * 60)
        print("✅ 频域分析测试完成")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 频域分析失败: {e}")
        import traceback
        traceback.print_exc()


def test_time_frequency_tool():
    """测试时频域分析工具"""
    print_section("📊 时频域分析工具测试 (time_frequency_tool)")

    # 生成测试数据
    print("\n生成测试数据 (512步)...")
    df = generate_multivariate_time_series(512)
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")

    # 创建缓存管理器
    cache_manager = SimpleCacheManager()
    cache_manager.add_cache('cleaned_data', df.to_dict(), slice_id=0, module='preprocess')

    # 创建AnalysisAgent
    print("\n初始化 AnalysisAgent...")
    agent = AnalysisAgent(
        cache_manager=cache_manager,
        slice_id=0,
        module='analysis',
        data_key='cleaned_data',
        config=CONFIG
    )

    # 直接调用时频域分析工具
    print("\n调用 time_frequency_tool...")
    tool = agent._create_time_frequency_tool()

    try:
        result_json = tool.func()
        result = json.loads(result_json)

        print("\n" + "=" * 60)
        print("时频域分析结果:")
        print("=" * 60)
        print_json_result(result)

        print("\n" + "=" * 60)
        print("✅ 时频域分析测试完成")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 时频域分析失败: {e}")
        import traceback
        traceback.print_exc()


def test_both_tools_sequential():
    """顺序测试两个工具（模拟Agent调用顺序）"""
    print_section("📊 顺序测试频域和时频域分析工具", char='=')

    # 生成测试数据
    print("\n生成测试数据 (512步)...")
    df = generate_multivariate_time_series(512)
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")

    # 创建缓存管理器
    cache_manager = SimpleCacheManager()
    cache_manager.add_cache('cleaned_data', df.to_dict(), slice_id=0, module='preprocess')

    # 创建AnalysisAgent
    print("\n初始化 AnalysisAgent...")
    agent = AnalysisAgent(
        cache_manager=cache_manager,
        slice_id=0,
        module='analysis',
        data_key='cleaned_data',
        config=CONFIG
    )

    results = {}

    # 1. 测试频域分析
    print_section("1️⃣ 频域分析", '-')
    try:
        tool_freq = agent._create_frequency_analysis_tool()
        result_freq = json.loads(tool_freq.func())
        results['frequency'] = result_freq

        print("\n频域统计量摘要:")
        if 'frequency_statistics' in result_freq:
            for col, stats in result_freq['frequency_statistics'].items():
                if 'error' not in stats:
                    print(f"  {col}: 主导周期={stats.get('dominant_period', 'N/A')}, "
                          f"熵={stats.get('spectral_entropy', 'N/A'):.3f}")
                else:
                    print(f"  {col}: {stats.get('error')}")

        if 'frequency_summary' in result_freq:
            print(f"\n频域分析摘要:\n{result_freq['frequency_summary']}...")

        print(f"✅ 频域分析完成，图像保存在: {result_freq.get('image_path', 'N/A')}")

    except Exception as e:
        print(f"❌ 频域分析失败: {e}")

    # 2. 测试时频域分析
    print_section("2️⃣ 时频域分析", '-')
    try:
        tool_tf = agent._create_time_frequency_tool()
        result_tf = json.loads(tool_tf.func())
        results['time_frequency'] = result_tf

        print("\n时频域统计量摘要:")
        if 'time_frequency_statistics' in result_tf:
            for col, stats in result_tf['time_frequency_statistics'].items():
                if 'error' not in stats:
                    print(f"  {col}: 频率漂移={stats.get('frequency_drift', 'N/A'):.4f}, "
                          f"能量集中度={stats.get('energy_concentration', 'N/A'):.3f}")
                else:
                    print(f"  {col}: {stats.get('error')}")

        if 'time_frequency_summary' in result_tf:
            print(f"\n时频域分析摘要:\n{result_tf['time_frequency_summary']}...")

        print(f"✅ 时频域分析完成，图像保存在: {result_tf.get('image_path', 'N/A')}")

    except Exception as e:
        print(f"❌ 时频域分析失败: {e}")

    print_section("✅ 所有测试完成", char='=')


if __name__ == "__main__":
    print("=" * 80)
    print("  频域与时频域分析工具测试脚本")
    print("=" * 80)
    print("\n注意：测试需要联网调用 LLM API，请确保网络连接正常。")
    print("测试数据为随机生成，不代表真实ETTh1数据。")

    # 选择测试模式
    print("\n请选择测试模式:")
    print("  1. 仅测试频域分析工具")
    print("  2. 仅测试时频域分析工具")
    print("  3. 顺序测试两个工具")

    choice = input("\n请输入选择 (1/2/3，默认3): ").strip() or "3"

    if choice == "1":
        test_frequency_analysis_tool()
    elif choice == "2":
        test_time_frequency_tool()
    else:
        test_both_tools_sequential()