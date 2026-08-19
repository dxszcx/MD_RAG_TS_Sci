"""
时间序列预测Agent系统 - 样本生成模块
功能：
1. 数据转换（日期解析+列筛选）：load_and_convert()
2. 数据集长度计算：get_dataset_length()
3. 数据集划分：split_dataset()
4. 总样本集构造：build_samples()
5. 样本集加载：load_samples()
支持多变量输入（HUFL, HULL, MUFL, MULL, LUFL, LULL, OT）预测单变量（OT）
"""

import os
import numpy as np
import pandas as pd
import pickle
from datetime import datetime
from typing import List, Dict, Any, Tuple
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from time_series_agent.config.configs import Public_Config

def parse_timestamp(ts) -> datetime:
    """灵活解析时间戳"""
    ts_str = str(ts).strip()
    formats = [
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d %H",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H",
        "%Y-%m-%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间戳: {ts}")


def load_and_convert(file_path: str, date_column: str,
                     value_columns: List[str]) -> pd.DataFrame:
    """
    数据转换函数
    读取CSV，解析日期列作为索引，筛选保留指定列

    Args:
        file_path: CSV文件路径
        date_column: 日期列名
        value_columns: 要保留的数值列名列表

    Returns:
        pd.DataFrame: 时间序列格式的数据，索引为时间
    """
    df = pd.read_csv(file_path)
    df[date_column] = df[date_column].apply(parse_timestamp)
    df = df.set_index(date_column)

    if value_columns:
        columns_to_keep = [c for c in value_columns if c in df.columns]
        df = df[columns_to_keep]

    logger.info(f"数据转换完成，形状: {df.shape}, 列名: {list(df.columns)}")
    return df


def get_dataset_length(df: pd.DataFrame) -> int:
    """
    数据集长度计算函数
    输入DataFrame数据对象，返回其长度

    Args:
        df: DataFrame数据对象

    Returns:
        int: 数据集长度
    """
    return len(df)


def split_dataset(df: pd.DataFrame, save_dir: str,
                  history_len: int ,
                  future_len: int ) -> Tuple[str, str]:
    """
    数据集划分函数
    将数据按前一半（RAG训练）和后一半（测试）划分，保存为CSV
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    total_length = len(df)
    split_point = total_length // 2

    rag_data = df.iloc[:split_point]
    test_data = df.iloc[split_point:]

    suffix = f"{history_len}_{future_len}"
    test_file = save_path / f"test_data_{suffix}.csv"
    rag_file = save_path / f"rag_data_{suffix}.csv"

    # ============ 修改：保存索引，不保存额外的 date 列 ============
    # 如果 date 列与索引相同，删除 date 列
    if 'date' in test_data.columns and (test_data.index == test_data['date']).all():
        test_data = test_data.drop(columns=['date'])
        rag_data = rag_data.drop(columns=['date'])

    # 保存时保留索引（默认行为）
    test_data.to_csv(test_file)
    rag_data.to_csv(rag_file)

    logger.info(f"数据划分完成:")
    logger.info(f"  测试数据: {len(test_data)} 条，保存到 {test_file}")
    logger.info(f"  RAG数据: {len(rag_data)} 条，保存到 {rag_file}")

    return str(test_file), str(rag_file)


def build_samples(df: pd.DataFrame, history_len: int, future_len: int,
                  input_features: List[str], target,
                  save_dir: str = ".", step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    总样本集构造函数（统一处理单目标/多目标）

    Args:
        df: DataFrame数据对象
        history_len: 历史步长（窗口长度）
        future_len: 预测步长（窗口长度）
        input_features: 输入特征变量列表
        target: 输出目标变量，可以是字符串（单目标）或字符串列表（多目标）
        save_dir: 保存目录，默认为当前目录
        step: 滑动步长，默认为1

    Returns:
        Tuple[np.ndarray, np.ndarray]: (X, Y)
            - X: 历史样本集，形状 (n_samples, history_len, n_features)
            - Y: 目标样本集，形状 (n_samples, future_len, n_targets)
                无论单目标还是多目标，统一为三维数组
                单目标时 n_targets = 1
    """
    # ============ 统一 target 为列表 ============
    if isinstance(target, str):
        target_list = [target]
    elif isinstance(target, list):
        target_list = target
    else:
        raise TypeError(f"target 必须是 str 或 list，当前类型: {type(target)}")

    # ============ 验证列存在 ============
    for col in input_features:
        if col not in df.columns:
            raise ValueError(f"输入特征列 '{col}' 不在DataFrame中")
    for col in target_list:
        if col not in df.columns:
            raise ValueError(f"目标列 '{col}' 不在DataFrame中")

    n_total = len(df)
    total_window = history_len + future_len

    if n_total < total_window:
        raise ValueError(
            f"数据长度不足: 需要至少 {total_window} 行，实际只有 {n_total} 行"
        )

    feature_data = df[input_features].values
    target_data = df[target_list].values  # 形状: (n_total, n_targets)

    n_samples = (n_total - total_window) // step + 1
    n_features = len(input_features)
    n_targets = len(target_list)

    # ============ 统一构造 X 和 Y ============
    X = np.zeros((n_samples, history_len, n_features), dtype=np.float64)
    # Y 统一为三维: (n_samples, future_len, n_targets)
    Y = np.zeros((n_samples, future_len, n_targets), dtype=np.float64)

    for i in range(n_samples):
        start = i * step
        X[i] = feature_data[start:start + history_len]
        # 统一提取所有目标列的未来值，形状: (future_len, n_targets)
        Y[i] = target_data[start + history_len:start + total_window]

    # ============ 保存样本集 ============
    feature_str = "_".join(input_features)
    target_str = "_".join(target_list)

    filename = f"input_{history_len}_{feature_str}_outpt_{future_len}_{target_str}"

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    filepath = save_path / f"{filename}.pkl"

    with open(filepath, 'wb') as f:
        pickle.dump({
            "X": X,
            "Y": Y,
            "history_len": history_len,
            "future_len": future_len,
            "input_features": input_features,
            "target": target_list,
            "n_targets": n_targets,
            "n_samples": n_samples,
            "step": step,
        }, f)

    logger.info(f"总样本集构造完成:")
    logger.info(f"  目标列: {target_list} ({n_targets} 个)")
    logger.info(f"  历史样本集X: {X.shape}")
    logger.info(f"  目标样本集Y: {Y.shape}")
    logger.info(f"  保存到: {filepath}")

    return X, Y

def load_samples(filepath: str) -> dict[str, Any]:
    """
    加载已保存的样本集

    Args:
        filepath: 样本集文件路径

    Returns:
        dict: 包含X, Y及元数据的字典
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"样本集文件不存在: {filepath}")

    with open(filepath, 'rb') as f:
        data = pickle.load(f)

    logger.info(f"样本集加载完成: {filepath}")
    logger.info(f"  X形状: {data['X'].shape}")
    logger.info(f"  Y形状: {data['Y'].shape}")
    return data