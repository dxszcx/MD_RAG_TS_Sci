#!/usr/bin/env python3
"""
多域RAG构建器测试脚本
测试完整流程：加载数据 → 创建样本 → 训练模型 → 编码 → 检索
"""

import os
import sys
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from time_series_agent.utils.rag_builder import RAGBuilder
from time_series_agent.utils.sample_generator import load_and_convert
from time_series_agent.config.default_config import input_columns, target_column, DEFAULT_CONFIG
from time_series_agent.utils.data_analysis_tools import single_variable_time_series_analyzer,_generate_narrative_summary

def test_rag_builder():
    """测试RAGBuilder完整流程"""

    print("\n" + "=" * 70)
    print("多域RAG构建器测试")
    print("=" * 70)

    # ============================================================
    # 1. 配置
    # ============================================================

    # 数据集路径（根据实际情况修改）
    dataset_path = r"E:\python-project\MD_RAG_TS_Sci\dataset\ETTh1.csv"

    config = {
        "date_column": "date",
        "input_columns": ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
        "target_column": ['OT'],
        "history_len": 512,
        "future_len": 96,
        "embedding_dim": DEFAULT_CONFIG.get("embedding_dim", 512),
        "n_epochs": DEFAULT_CONFIG.get("n_epochs", 20),
    }

    if not os.path.exists(dataset_path):
        print(f"❌ 数据文件不存在: {dataset_path}")
        print("请修改 dataset_path 变量为正确的路径")
        return

    print(f"📁 数据文件: {dataset_path}")
    print(f"📊 输入列: {config['input_columns']}")
    print(f"📐 历史窗口: {config['history_len']}, 预测窗口: {config['future_len']}")

    # ============================================================
    # 2. 加载原始数据
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤1: 加载原始数据")
    print("-" * 60)

    df = load_and_convert(
        dataset_path,
        date_column=config["date_column"],
        value_columns=config["input_columns"]
    )
    print(f"✅ 数据加载完成: {df.shape[0]} 行 × {df.shape[1]} 列")

    # ============================================================
    # 3. 生成RAG数据（划分数据集）
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤2: 生成RAG数据（划分数据集）")
    print("-" * 60)

    from time_series_agent.utils.sample_generator import split_dataset

    save_dir = "test_rag_cache"
    history_len = config["history_len"]
    future_len = config["future_len"]

    test_file, rag_file = split_dataset(
        df=df,
        save_dir=save_dir,
        history_len=history_len,
        future_len=future_len
    )
    print(f"✅ RAG数据已生成: {rag_file}")
    print(f"  测试数据: {test_file}")

    # ============================================================
    # 4. 初始化RAGBuilder（自动构建/加载）
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤3: 初始化RAGBuilder（构建/加载RAG库）")
    print("-" * 60)

    rag_builder = RAGBuilder(
        save_dir=save_dir,
        embedding_dim=config.get("embedding_dim", 512),
        history_len=history_len,
        future_len=future_len,
        input_columns=config["input_columns"],
        rag_file_path=rag_file,
        n_epochs=config.get("n_epochs", 20),
        domains=['time', 'freq', 'tf']  # 启用三个域
    )

    print("✅ RAGBuilder 初始化完成")

    # ============================================================
    # 5. 检查各域模型和向量库
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤4: 检查各域模型和向量库")
    print("-" * 60)

    for domain in rag_builder.domains:
        model = rag_builder.ts2vec_models.get(domain)
        vectors = rag_builder.vectors_dict.get(domain)
        print(f"  {domain}域:")
        print(f"    - 模型: {'✅ 已加载' if model else '❌ 未加载'}")
        print(f"    - 向量库: {'✅ 已加载' if vectors is not None else '❌ 未加载'}")
        if vectors is not None:
            print(f"    - 向量形状: {vectors.shape}")

    print(f"  futures: {len(rag_builder.futures) if rag_builder.futures else 0} 条")

    # ============================================================
    # 6. 执行多域检索
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤5: 执行多域检索")
    print("-" * 60)

    # 使用最后512步历史数据作为查询
    query_history = df.values[-history_len:]  # (512, 7)
    print(f"📊 查询历史序列形状: {query_history.shape}")

    # 多域检索
    print("\n🔍 执行多域检索 (Top-3)...")
    results = rag_builder.multi_domain_search(
        query_history=query_history,
        top_k=3,
        domains=['time', 'freq', 'tf']
    )

    # 打印检索结果
    print("\n" + "=" * 60)
    print("📋 检索结果 (Top-3)")
    print("=" * 60)

    if results:
        for i, item in enumerate(results, 1):
            similarity = item["similarity"]
            future_seq = np.array(item["sequence_values"])
            print(f"\n  第 {i} 条:")
            print(f"    - 相似度: {similarity:.6f}")
            print(f"    - 未来序列长度: {len(future_seq)}")
            print(f"    - 未来序列前10个值: {future_seq[:10]}")
            print(f"    - 未来序列统计: mean={np.mean(future_seq):.4f}, std={np.std(future_seq):.4f}")
    else:
        print("  ⚠️ 未检索到结果")

    # ============================================================
    # 7. 保存检索结果
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤6: 保存检索结果")
    print("-" * 60)

    # 保存检索结果到文件
    results_file = Path(save_dir) / "rag_search_results.txt"
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("多域RAG检索结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"查询序列: {query_history.shape}\n\n")

        for i, (similarity, future_seq) in enumerate(results, 1):
            f.write(f"第 {i} 条:\n")
            f.write(f"  相似度: {similarity:.6f}\n")
            f.write(f"  未来序列: {future_seq[:50]}...\n")
            f.write(f"  统计: mean={np.mean(future_seq):.4f}, std={np.std(future_seq):.4f}\n\n")

    print(f"✅ 检索结果已保存到: {results_file}")

    # ============================================================
    # 8. 测试单域检索（向后兼容）
    # ============================================================

    print("\n" + "-" * 60)
    print("步骤7: 测试单域检索（向后兼容）")
    print("-" * 60)

    time_results = rag_builder.search(query_history, top_k=3)
    print(f"  时域检索结果: {len(time_results)} 条")
    for i, item in enumerate(time_results, 1):
        print(f"    第{i}条: 相似度={item['similarity']:.6f}")
    # ============================================================
    # 9. 总结
    # ============================================================

    print("\n" + "=" * 70)
    print("✅ 测试完成")
    print("=" * 70)

    print(f"\n📊 测试总结:")
    print(f"  - RAG库: {rag_builder.save_dir}")
    print(f"  - 启用域: {rag_builder.domains}")
    print(f"  - 样本数量: {len(rag_builder.futures) if rag_builder.futures else 0}")
    print(f"  - 检索结果: {len(results)} 条")
    print(f"  - 结果文件: {results_file}")

    return results


def test_build_or_load():
    """测试 build_or_load 缓存机制"""

    print("\n" + "=" * 70)
    print("测试 build_or_load 缓存机制")
    print("=" * 70)

    save_dir = "test_rag_cache"
    history_len = 512
    future_len = 96
    rag_file = os.path.join(save_dir, f"rag_data_{history_len}_{future_len}.csv")

    if not os.path.exists(rag_file):
        print("⚠️ RAG数据文件不存在，请先运行 test_rag_builder()")
        return

    # 第二次初始化应该直接加载缓存
    print("\n🔄 第二次初始化（应从缓存加载）...")

    rag_builder2 = RAGBuilder(
        save_dir=save_dir,
        embedding_dim=config.get("embedding_dim", 512),
        history_len=history_len,
        future_len=future_len,
        input_columns=['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
        rag_file_path=rag_file,
        n_epochs=config.get("n_epochs", 20),
        domains=['time', 'freq', 'tf']
    )

    # 检查是否从缓存加载
    cache_loaded = all(
        rag_builder2.ts2vec_models.get(d) is not None
        and rag_builder2.vectors_dict.get(d) is not None
        for d in rag_builder2.domains
    )

    if cache_loaded:
        print("✅ 成功从缓存加载所有域模型和向量库")
    else:
        print("⚠️ 部分域未从缓存加载，可能需要重新构建")

    return rag_builder2


if __name__ == "__main__":
    # 先运行完整测试
    results = test_rag_builder()

    # 再测试缓存加载
    rag_builder2 = test_build_or_load()