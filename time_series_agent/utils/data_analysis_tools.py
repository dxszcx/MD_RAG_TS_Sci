"""
时间序列预测Agent系统 - 数据分析工具库（多变量版本）
设计时域分析方法、频域分析skill、时频域分析skill
支持多变量数据分析
新增变量间相关性分析功能
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import spectrogram, find_peaks
from scipy.stats import pearsonr, spearmanr
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
import json
import io
import base64
import os
from pathlib import Path
from datetime import datetime
import time
from time_series_agent.utils.logger import logger
from langchain_core.messages import HumanMessage
from time_series_agent.config.configs import get_llm_instance

def difference_statistics(df: pd.DataFrame) -> dict:
    """
    计算多变量时间序列的一阶差分统计量
    
    参数:
        df: 输入数据框（包含时间序列数据）
    
    返回:
        包含各数值列差分统计量的字典
    """
    diff_stats = {}
    
    # 遍历所有列，只处理数值类型
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            # 获取序列并去除缺失值
            series = df[column].dropna()
            
            # 至少需要2个数据点才能计算差分
            if len(series) > 1:
                # 计算一阶差分: diff = series[i] - series[i-1]
                diff = np.diff(series.values)
                
                # 计算绝对差分
                abs_diff = np.abs(diff)
                
                # 计算各项统计量
                mean_diff = np.mean(diff)
                std_diff = np.std(diff, ddof=1)
                mean_abs_diff = np.mean(abs_diff)
                median_abs_diff = np.median(abs_diff)
                p95_abs_diff = np.percentile(abs_diff, 95)
                p99_abs_diff = np.percentile(abs_diff, 99)
                max_abs_diff = np.max(abs_diff)
                
                diff_stats[column] = {
                    'mean_diff': float(mean_diff) if not np.isnan(mean_diff) else 0.0,
                    'std_diff': float(std_diff) if not np.isnan(std_diff) else 0.0,
                    'mean_abs_diff': float(mean_abs_diff) if not np.isnan(mean_abs_diff) else 0.0,
                    'median_abs_diff': float(median_abs_diff) if not np.isnan(median_abs_diff) else 0.0,
                    'p95_abs_diff': float(p95_abs_diff) if not np.isnan(p95_abs_diff) else 0.0,
                    'p99_abs_diff': float(p99_abs_diff) if not np.isnan(p99_abs_diff) else 0.0,
                    'max_abs_diff': float(max_abs_diff) if not np.isnan(max_abs_diff) else 0.0
                }
    
    # 日志输出
    logger("=" * 60)
    logger("差分统计信息生成完成：")
    logger(diff_stats)
    return diff_stats



def _setup_chinese_font():
    """设置中文字体"""
    import matplotlib.font_manager as fm

    font_list = [f.name for f in fm.fontManager.ttflist]

    chinese_fonts = [
        'WenQuanYi Micro Hei',
        'WenQuanYi Zen Hei',
        'Noto Sans CJK SC',
        'Noto Sans CJK TC',
        'SimHei',
        'Microsoft YaHei',
        'DejaVu Sans'
    ]

    available_fonts = []
    for font in chinese_fonts:
        if font in font_list:
            available_fonts.append(font)

    if available_fonts:
        plt.rcParams['font.sans-serif'] = available_fonts
    else:
        font_paths = [
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
        ]
        for font_path in font_paths:
            if os.path.exists(font_path):
                fm.fontManager.addfont(font_path)
                font_name = os.path.basename(font_path).split('.')[0]
                plt.rcParams['font.sans-serif'] = [font_name]
                break
        else:
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    plt.rcParams['axes.unicode_minus'] = False


def get_basic_stats(df: pd.DataFrame) -> dict:
    """获取多变量数据的基本统计信息"""
    stats_dict = {}
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            col_stats = df[column].describe()
            skewness = df[column].skew()
            kurtosis = df[column].kurtosis()
            stats_dict[column] = {
                'count': int(col_stats['count']),
                'mean': float(col_stats['mean']),
                'std': float(col_stats['std']),
                'min': float(col_stats['min']),
                '25%': float(col_stats['25%']),
                'median': float(col_stats['50%']),
                '75%': float(col_stats['75%']),
                'max': float(col_stats['max']),
                'skewness': float(skewness) if not np.isnan(skewness) else 0.0,
                'kurtosis': float(kurtosis) if not np.isnan(kurtosis) else 0.0
            }
    logger("=" * 60)
    logger("基本统计信息生成完成：")
    logger(stats_dict)
    return stats_dict


def analyze_trends(df: pd.DataFrame, column: str) -> dict:
    """分析时间序列的趋势（支持指定列或所有列）"""
    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    results = {}
    for col in columns_to_analyze:
        series = df[col].dropna()
        if len(series) < 2:
            results[col] = {
                'has_trend': False, 'direction': None, 'strength': None,
                'error': '数据不足，无法进行趋势分析'
            }
            continue

        x = np.arange(len(series))
        slope, intercept = np.polyfit(x, series, 1)
        std_val = series.std()
        trend_strength = abs(slope) / std_val if std_val > 0 else 0

        results[col] = {
            'has_trend': bool(trend_strength > 0.01),
            'direction': '上升' if slope > 0 else '下降',
            'strength': float(trend_strength),
            'slope': float(slope),
            'intercept': float(intercept)
        }

    logger("=" * 60)
    logger("趋势分析结果 (analyze_trends):")
    logger(results)
    return results


def detect_seasonality(df: pd.DataFrame, column: str, max_lag: int) -> dict:
    """检测时间序列的季节性（支持指定列或所有列）"""
    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    results = {}
    for col in columns_to_analyze:
        try:
            series = df[col].dropna()
            series = pd.to_numeric(series)

            if len(series) < 2 * max_lag:
                season_result = {
                    'has_seasonality': False, 'seasonal_period': None,
                    'seasonal_strength': 0.0,
                    'error': f'数据不足，需要至少 {2 * max_lag} 个数据点'
                }
                results[col] = season_result
                continue

            if series.std() < 1e-10:
                season_result = {
                    'has_seasonality': False, 'seasonal_period': None,
                    'seasonal_strength': 0.0, 'error': '数据方差为0'
                }
                results[col] = season_result
                continue

            best_period = None
            best_seasonal_strength = 0
            max_period = min(max_lag, len(series) // 3)

            if max_period < 3:
                season_result = {
                    'has_seasonality': False, 'seasonal_period': None,
                    'seasonal_strength': 0.0, 'error': 'max_lag参数过大或数据不足'
                }
                results[col] = season_result
                continue

            for period in range(2, max_period + 1):
                try:
                    decomposition = seasonal_decompose(
                        series.values, model='additive', period=period,
                        extrapolate_trend='freq'
                    )
                    seasonal_var = decomposition.seasonal.var()
                    residual_var = decomposition.resid.var()
                    series_var = series.var()

                    if series_var > 0:
                        seasonal_strength = max(0, 1 - (residual_var / series_var))
                    else:
                        seasonal_strength = 0

                    if seasonal_strength > best_seasonal_strength:
                        best_seasonal_strength = seasonal_strength
                        best_period = period

                except Exception:
                    continue

            has_seasonality = best_seasonal_strength > 0.1 and best_period is not None

            season_result = {
                'has_seasonality': bool(has_seasonality),
                'seasonal_period': best_period,
                'seasonal_strength': float(best_seasonal_strength),
                'data_length': len(series)
            }
            results[col] = season_result

        except Exception as e:
            season_result = {
                'has_seasonality': False, 'seasonal_period': None,
                'seasonal_strength': 0.0, 'error': str(e)
            }
            results[col] = season_result

    logger("=" * 60)
    logger("季节性检测结果生成完成：")
    logger(results)
    return results


def check_stationarity(df: pd.DataFrame, column: str) -> dict:
    """检查时间序列的平稳性（使用ADF检验，支持指定列或所有列）"""
    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    results = {}
    for col in columns_to_analyze:
        try:
            series = df[col].dropna()
            if len(series) < 10:
                results[col] = {
                    'is_stationary': False, 'adf_statistic': None, 'p_value': None, 'critical_value': None,
                    'error': '数据不足，至少需要10个数据点'
                }
                continue

            # 使用ADF检验
            adf_result = adfuller(series)
            adf_statistic = adf_result[0]
            p_value = adf_result[1]
            critical_values = adf_result[4]
            
            # ADF检验的临界值通常取1%, 5%, 10%三个水平
            critical_value = critical_values.get('1%', None) or critical_values.get('5%', None) or critical_values.get('10%', None)
            
            # 如果p值小于0.05，则认为序列是平稳的
            is_stationary = p_value < 0.05
            
            results[col] = {
                'is_stationary': bool(is_stationary),
                'adf_statistic': float(adf_statistic),
                'p_value': float(p_value),
                'critical_value': float(critical_value) if critical_value is not None else None
            }
        except Exception as e:
            results[col] = {
                'is_stationary': False, 'adf_statistic': None, 'p_value': None, 'critical_value': None,
                'error': str(e)
            }

    logger("=" * 60)
    logger("平稳性检验结果 (check_stationarity):")
    logger(results)
    return results


def analyze_correlations(
        df: pd.DataFrame,
        input_columns: list = None,
        target_column: str = None,
        high_corr_threshold: float = 0.9,
        medium_corr_threshold: float = 0.7
):
    """
    时域变量关系分析

    Primary:
        输入变量 -> Target

    Secondary:
        输入变量之间
            - 共线性
            - 聚类
            - 冗余程度
            - 图统计

    Returns
    -------
    dict
    """

    from sklearn.feature_selection import mutual_info_regression
    from sklearn.cluster import AgglomerativeClustering

    if input_columns is None:
        input_columns = input_columns

    if target_column is None:
        target_column = target_column

    input_columns = [c for c in input_columns if c in df.columns]

    result = {
        "target": target_column,
        "target_relations": [],
        "collinearity_pairs": [],
        "variable_clusters": [],
        "graph_statistics": {}
    }

    # ============================================================
    # Primary
    # ============================================================
    target = df[target_column]
    for feature in input_columns:
        x = df[feature]
        try:
            pearson, p_value = pearsonr(x, target)
        except:
            pearson, p_value = 0.0, 1.0

        try:
            spearman, _ = spearmanr(x, target)
        except:
            spearman = 0.0

        try:
            mi = mutual_info_regression(
                x.values.reshape(-1, 1),
                target.values,
                random_state=42
            )[0]
        except:
            mi = 0.0

        result["target_relations"].append({
            "feature": feature,
            "pearson": round(float(pearson), 4),
            "spearman": round(float(spearman), 4),
            "mutual_information": round(float(mi), 4),
            "p_value": round(float(p_value), 6)
        })

    # ============================================================
    # Secondary
    # ============================================================
    corr_matrix = df[input_columns].corr(method="pearson")
    avg_corr = []
    graph_edges = 0
    collinearity_pairs = []
    for i in range(len(input_columns)):
        for j in range(i + 1, len(input_columns)):
            f1 = input_columns[i]
            f2 = input_columns[j]
            corr = corr_matrix.loc[f1, f2]
            avg_corr.append(abs(corr))
            if abs(corr) >= medium_corr_threshold:
                graph_edges += 1
            if abs(corr) >= high_corr_threshold:
                collinearity_pairs.append({
                    "feature_1": f1,
                    "feature_2": f2,
                    "pearson": round(float(corr), 4),
                    "severity": "high"
                })

    result["collinearity_pairs"] = collinearity_pairs
    # ============================================================
    # Variable Cluster
    # ============================================================
    try:
        distance = 1 - np.abs(corr_matrix.values)
        cluster_num = min(3, len(input_columns))
        model = AgglomerativeClustering(
            n_clusters=cluster_num,
            metric="precomputed",
            linkage="average"
        )
        labels = model.fit_predict(distance)
        clusters = {}
        for name, label in zip(input_columns, labels):
            clusters.setdefault(int(label), []).append(name)
        result["variable_clusters"] = [
            {
                "cluster_id": cid,
                "variables": vars
            }
            for cid, vars in clusters.items()
        ]
    except:
        result["variable_clusters"] = []

    # ============================================================
    # Graph Statistics
    # ============================================================

    density = 0

    if len(input_columns) > 1:
        density = graph_edges / (
            len(input_columns)
            * (len(input_columns) - 1)
            / 2
        )

    avg_degree = 0

    if len(input_columns) > 0:

        avg_degree = 2 * graph_edges / len(input_columns)

    result["graph_statistics"] = {
        "num_variables": len(input_columns),
        "num_edges": graph_edges,
        "graph_density": round(float(density), 4),
        "average_degree": round(float(avg_degree), 4),
        "average_absolute_correlation":
            round(float(np.mean(avg_corr)), 4)
            if len(avg_corr) > 0
            else 0.0
    }

    logger("=" * 60)
    logger("变量关系分析结果 (analyze_correlations):")
    logger(result)
    return result


# ==================== Tool 调用版本（供Agent调用） ====================

def basic_stats_tool(data: pd.DataFrame) -> str:
    """计算时间序列的基本统计量（供Tool调用，多变量版本）"""
    try:
        stats_dict = get_basic_stats(data)
        result = {}
        for col, stats in stats_dict.items():
            result[col] = {k: stats.get(k, np.nan) for k in
                           ['count', 'mean', 'std', 'min', '25%', 'median', '75%', 'max',
                            'skewness', 'kurtosis']}
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def trend_analysis_tool(data: pd.DataFrame) -> str:
    """检测时间序列的趋势方向和强度（供Tool调用，多变量版本）"""
    try:
        result = analyze_trends(data)
        formatted = {}
        for col, info in result.items():
            formatted[col] = {
                "has_trend": info.get('has_trend', False),
                "direction": info.get('direction', '无'),
                "strength": info.get('strength', 0.0),
                "slope": info.get('slope', 0.0),
            }
            if 'error' in info:
                formatted[col]["error"] = info['error']
        return json.dumps(formatted, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def seasonality_tool(data: pd.DataFrame, max_lag: int) -> str:
    """检测时间序列的季节性模式（供Tool调用，多变量版本）"""
    try:
        max_lag = int(max_lag)
        result = detect_seasonality(data, max_lag=max_lag)
        formatted = {}
        for col, info in result.items():
            formatted[col] = {
                "has_seasonality": info.get('has_seasonality', False),
                "seasonal_period": info.get('seasonal_period'),
                "seasonal_strength": info.get('seasonal_strength', 0.0),
            }
            if 'error' in info:
                formatted[col]["error"] = info['error']
        return json.dumps(formatted, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def stationarity_tool(data: pd.DataFrame) -> str:
    """进行ADF平稳性检验（供Tool调用，多变量版本）"""
    try:
        result = check_stationarity(data)
        formatted = {}
        for col, info in result.items():
            formatted[col] = {
                "is_stationary": info.get('is_stationary', False),
                "p_value": info.get('p_value'),
                "test_statistic": info.get('test_statistic'),
                "critical_values": info.get('critical_values'),
            }
            if 'error' in info:
                formatted[col]["error"] = info['error']
        return json.dumps(formatted, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def correlation_tool(data: pd.DataFrame, input_columns: list,
                     target_column: str) -> str:
    """分析变量间的相关性（供Tool调用，多变量版本）"""
    try:
        if input_columns is None:
            input_columns = input_columns
        if target_column is None:
            target_column = target_column

        result = analyze_correlations(data, input_columns, target_column)
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 频域统计量计算函数（独立封装）
# ============================================================

FREQUENCY_ANALYSIS_SYSTEM_PROMPT = """
你是一位专业的时间序列频域分析专家。

你的任务：基于提供的频域统计量和频谱图，对时间序列的频域特征进行分析。

分析要点：
1. 主导周期：识别能量最强的频率成分及其对应的周期
2. 能量分布：判断能量主要集中在低频、中频还是高频
3. 多周期结构：是否存在多个明显的周期成分
4. 频率结构相似性：不同变量之间的频率结构是否相似
5. 噪声水平：是否存在明显的高频噪声
6. 整体频域特征：数据整体的频域特征总结

输出要求：
1. 分析报告为 Markdown 文本
2. 不要逐项重复统计量
3. 控制在 300-500 字
"""


def compute_frequency_statistics(df: pd.DataFrame, column: str) -> dict:
    """
    计算频域统计量

    Parameters
    ----------
    df : pd.DataFrame
        输入数据
    column : str, optional
        指定分析的列，None表示分析所有数值列

    Returns
    -------
    dict
        频域统计量字典，格式为 {列名: {统计量}}
    """
    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    columns_to_plot = [c for c in columns_to_analyze if c in df.columns]

    if not columns_to_plot:
        raise ValueError("数据中没有可分析的列")

    all_freq_stats = {}

    for idx, col in enumerate(columns_to_plot):
        series = df[col].dropna().values
        if len(series) < 10:
            all_freq_stats[col] = {"error": f"数据太短 ({len(series)} 点)"}
            continue

        n = len(series)
        fft_vals = np.fft.fft(series)
        freqs = np.fft.fftfreq(n)
        magnitude = np.abs(fft_vals)

        positive_idx = freqs > 0
        freqs_pos = freqs[positive_idx]
        magnitude_pos = magnitude[positive_idx]

        total_energy = np.sum(magnitude_pos ** 2)
        n_pos = len(magnitude_pos)

        low_idx = freqs_pos < 0.1
        mid_idx = (freqs_pos >= 0.1) & (freqs_pos < 0.3)
        high_idx = freqs_pos >= 0.3

        low_energy = np.sum(magnitude_pos[low_idx] ** 2) if np.any(low_idx) else 0
        mid_energy = np.sum(magnitude_pos[mid_idx] ** 2) if np.any(mid_idx) else 0
        high_energy = np.sum(magnitude_pos[high_idx] ** 2) if np.any(high_idx) else 0

        peak_idx = np.argmax(magnitude_pos)
        peak_freq = float(freqs_pos[peak_idx])
        peak_amp = float(magnitude_pos[peak_idx])
        peak_period = float(1.0 / peak_freq) if peak_freq > 0 else None

        sorted_idx = np.argsort(magnitude_pos)[::-1][:5]
        top_freqs = [{"freq": float(freqs_pos[i]), "amp": float(magnitude_pos[i])}
                     for i in sorted_idx]

        psd = magnitude_pos ** 2

        # Spectral Entropy
        psd_norm = psd / (np.sum(psd) + 1e-12)
        spectral_entropy = float(
            -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
        )

        # Peak Count
        peaks, _ = find_peaks(
            magnitude_pos,
            height=np.max(magnitude_pos) * 0.2
        )
        peak_count = int(len(peaks))

        # Spectral Roll-off (85%)
        cum_energy = np.cumsum(psd)
        rolloff_idx = np.where(
            cum_energy >= 0.85 * cum_energy[-1]
        )[0]
        spectral_rolloff = float(
            freqs_pos[rolloff_idx[0]]
        ) if len(rolloff_idx) else float(freqs_pos[-1])

        # Effective Bandwidth
        effective_bandwidth = float(
            np.sqrt(
                np.sum(
                    ((freqs_pos - peak_freq) ** 2) * psd
                ) / (np.sum(psd) + 1e-12)
            )
        )

        log_psd = np.log(psd + 1e-10)
        spectral_flatness = float(np.exp(np.mean(log_psd)) / np.mean(psd)) if np.mean(psd) > 0 else 0

        all_freq_stats[col] = {
            "dominant_frequency": peak_freq,
            "dominant_amplitude": peak_amp,
            "dominant_period": peak_period,
            "top_frequencies": top_freqs,
            "spectral_entropy": spectral_entropy,
            "spectral_flatness": spectral_flatness,
            "peak_count": peak_count,
            "effective_bandwidth": effective_bandwidth,
            "spectral_rolloff": spectral_rolloff,
            "spectral_energy_distribution": {
                "low_frequency_power_ratio":
                    float(low_energy / total_energy)
                    if total_energy else 0,
                "mid_frequency_power_ratio":
                    float(mid_energy / total_energy)
                    if total_energy else 0,
                "high_frequency_power_ratio":
                    float(high_energy / total_energy)
                    if total_energy else 0,
            },
            "total_energy": float(total_energy),
            "data_length": n,
        }
    logger("频域统计分析 ")
    logger(all_freq_stats)
    return all_freq_stats

def analyze_frequency(df: pd.DataFrame, column: str, image_dir: str) -> dict:
    """
    频域分析（支持指定列或所有列，多变量/单变量通用）

    1. 代码计算每个变量的频谱统计量（数值特征）
    2. 将所有变量的频谱图画在同一张图上（可视化特征）
    3. 将频域统计结构化摘要和频谱图输入MLLM，生成频域分析报告
    4. 返回包含统计量、图像路径、图像base64和分析报告的字典
    """
    _setup_chinese_font()

    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    columns_to_plot = [c for c in columns_to_analyze if c in df.columns]

    if not columns_to_plot:
        return {"error": "数据中没有可分析的列"}

    all_freq_stats = compute_frequency_statistics(df, column)

    image_path_obj = Path(image_dir)
    image_path_obj.mkdir(exist_ok=True)

    # ★★★ 以下绘图代码保持不变 ★★★
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(columns_to_plot)))

    for idx, col in enumerate(columns_to_plot):
        series = df[col].dropna().values
        if len(series) < 10:
            continue
        n = len(series)
        fft_vals = np.fft.fft(series)
        freqs = np.fft.fftfreq(n)
        magnitude = np.abs(fft_vals)
        positive_idx = freqs > 0
        freqs_pos = freqs[positive_idx]
        magnitude_pos = magnitude[positive_idx]
        ax.plot(freqs_pos, magnitude_pos, color=colors[idx],
                linewidth=1.2, alpha=0.85, label=col)

    ax.set_title('多变量频谱图 (Multi-variable Frequency Spectrum)', fontsize=14, fontweight='bold')
    ax.set_xlabel('频率 (Hz)', fontsize=12)
    ax.set_ylabel('幅度', fontsize=12)
    ax.legend(loc='upper right', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = image_path_obj / f"spectrum_multi_{timestamp}.png"

    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)

    # ★★★ 以下 MLLM 调用代码保持不变 ★★★
    frequency_analysis_report = _generate_frequency_analysis_report(
        all_freq_stats=all_freq_stats,
        img_base64=img_base64
    )

    summary_dict = {
        "frequency_statistics": all_freq_stats,
        "image_path": str(save_path),
        "image_base64": img_base64,
        "frequency_analysis_report": frequency_analysis_report
    }
    logger(f"频域分析完成")
    return summary_dict 


def _generate_frequency_analysis_report(all_freq_stats: dict, img_base64: str) -> str:
    """
    调用MLLM生成频域分析报告

    Parameters
    ----------
    all_freq_stats : dict
        频域统计量
    img_base64 : str
        频谱图的base64编码

    Returns
    -------
    str
        频域分析报告（包含统计量原文 + MLLM生成的摘要）
    """
    from time_series_agent.config.default_config import  task_description

    llm = get_llm_instance()

    stats_json = json.dumps(all_freq_stats, indent=2, ensure_ascii=False)
    system_msg = SystemMessage(content=FREQUENCY_ANALYSIS_SYSTEM_PROMPT)
    logger(f"频域分析系统提示词: {system_msg.content}")
    # ★ 用户消息：数据输入（统计量 + 图片）
    user_content = f"""
请分析以下频域统计量和频谱图。

频域统计量：
{stats_json}

请基于以上信息生成频域分析报告。
"""
    logger(f"频域分析用户提示词: {user_content}")
    
    user_msg = HumanMessage(content=[
        {"type": "text", "text": user_content},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}}
    ])

    try:
        time.sleep(2)
        response = llm.invoke([system_msg, user_msg])
        time.sleep(2)

        mllm_summary = response.content.strip()
        logger(f"频域分析MLLM摘要: {mllm_summary}")
        
        # 拼接：频域统计结构化摘要 + MLLM生成的摘要
        final_report = f"""
# 频域分析报告

## 一、频域统计结构化摘要

{stats_json}

## 二、频域分析摘要（多模态分析）

{mllm_summary}
"""
        logger(f"频域分析报告: {final_report}")
        return final_report

    except Exception as e:
        logger(f"频域分析失败: {e}", exc_info=True)
        # 失败时返回统计量作为报告
        return f"""
# 频域分析报告（MLLM分析失败，仅包含统计量）

## 频域统计结构化摘要

{stats_json}

**错误信息**：{e}
"""

# ============================================================
# 时频域统计量计算函数
# ============================================================

def compute_time_frequency_statistics(df: pd.DataFrame, column: str) -> dict:
    """
    计算时频域统计量（纯数值计算，不包含绘图和MLLM调用）

    Parameters
    ----------
    df : pd.DataFrame
        输入数据
    column : str, optional
        指定分析的列，None表示分析所有数值列

    Returns
    -------
    dict
        时频域统计量字典，格式为 {列名: {统计量}}
    """
    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    columns_to_plot = [c for c in columns_to_analyze if c in df.columns]

    if not columns_to_plot:
        raise ValueError("数据中没有可分析的列")

    all_tf_stats = {}

    for idx, col in enumerate(columns_to_plot):
        series = df[col].dropna().values
        if len(series) < 10:
            all_tf_stats[col] = {"error": f"数据太短 ({len(series)} 点)"}
            continue

        fs = 1.0
        nperseg = min(64, len(series) // 4)
        if nperseg < 4:
            nperseg = 4

        f, t, Sxx = spectrogram(series, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

        mean_power = np.mean(Sxx)

        # Dominant Frequency Drift
        dominant_idx = np.argmax(Sxx, axis=0)
        dominant_freq = f[dominant_idx]
        frequency_drift = float(np.std(dominant_freq))

        # Time-Frequency Entropy
        P = Sxx / (np.sum(Sxx) + 1e-12)
        tf_entropy = float(
            -np.sum(P * np.log2(P + 1e-12))
        )

        # Energy Concentration
        sorted_energy = np.sort(Sxx.flatten())[::-1]
        energy_concentration = float(
            np.sum(sorted_energy[: int(0.2 * len(sorted_energy))]) / (np.sum(sorted_energy) + 1e-12)
        )

        # Dominant Frequency Stability
        dominant_frequency_stability = float(1 / (1 + frequency_drift))

        max_power = np.max(Sxx)
        mean_freq = np.sum(f[:, np.newaxis] * Sxx, axis=0).sum() / (np.sum(Sxx) + 1e-10)
        freq_band_energy = {
            "low": float(np.sum(Sxx[f < 0.1])),
            "mid": float(np.sum(Sxx[(f >= 0.1) & (f < 0.3)])),
            "high": float(np.sum(Sxx[f >= 0.3])),
        }
        total_energy = sum(freq_band_energy.values()) + 1e-10

        time_segments = 4
        seg_len = len(t) // time_segments
        segment_energies = []
        for seg_i in range(time_segments):
            start = seg_i * seg_len
            end = start + seg_len if seg_i < time_segments - 1 else len(t)
            if start < len(t):
                seg_energy = float(np.mean(Sxx[:, start:end]))
                segment_energies.append(seg_energy)

        all_tf_stats[col] = {
            "mean_power": float(mean_power),
            "max_power": float(max_power),
            "mean_frequency": float(mean_freq),
            "frequency_drift": frequency_drift,
            "time_frequency_entropy": tf_entropy,
            "energy_concentration": energy_concentration,
            "dominant_frequency_stability": dominant_frequency_stability,
            "freq_band_energy_ratio": {
                "low": freq_band_energy["low"] / total_energy,
                "mid": freq_band_energy["mid"] / total_energy,
                "high": freq_band_energy["high"] / total_energy,
            },
            "segment_energy_variation": segment_energies,
            "data_length": len(series),
        }
    logger("时频域统计分析 ")
    logger(all_tf_stats)
    return all_tf_stats


def analyze_time_frequency(df: pd.DataFrame, column: str, image_dir: str) -> dict:
    """
    时频域分析（支持指定列或所有列，多变量/单变量通用）
    """
    _setup_chinese_font()

    if column:
        columns_to_analyze = [column]
    else:
        columns_to_analyze = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]

    columns_to_plot = [c for c in columns_to_analyze if c in df.columns]

    if not columns_to_plot:
        return {"error": "数据中没有可分析的列"}

    # ============================================================
    # ★★★ 修改：调用独立函数获得统计摘要 ★★★
    # ============================================================
    all_tf_stats = compute_time_frequency_statistics(df, column)

    image_path_obj = Path(image_dir)
    image_path_obj.mkdir(exist_ok=True)

    # ★★★ 以下绘图代码保持不变 ★★★
    n_cols = len(columns_to_plot)
    n_rows = (n_cols + 1) // 2

    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4 * n_rows))
    if n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, col in enumerate(columns_to_plot):
        series = df[col].dropna().values
        if len(series) < 10:
            axes[idx].text(0.5, 0.5, f'{col}: 数据太短', ha='center', va='center',
                           transform=axes[idx].transAxes)
            axes[idx].set_title(f'{col}')
            continue

        fs = 1.0
        nperseg = min(64, len(series) // 4)
        if nperseg < 4:
            nperseg = 4

        f, t, Sxx = spectrogram(series, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

        pcm = axes[idx].pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10),
                                   shading='gouraud', cmap='inferno')
        axes[idx].set_title(f'{col}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('时间', fontsize=9)
        axes[idx].set_ylabel('频率 (Hz)', fontsize=9)
        plt.colorbar(pcm, ax=axes[idx], label='强度 (dB)', shrink=0.8)

    for idx in range(n_cols, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = image_path_obj / f"spectrogram_multi_{timestamp}.png"

    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)

    # ★★★ 以下 MLLM 调用代码保持不变 ★★★
    time_frequency_analysis_report = _generate_time_frequency_analysis_report(
        all_tf_stats=all_tf_stats,
        img_base64=img_base64
    )

    summary_dict = {
        "time_frequency_statistics": all_tf_stats,
        "image_path": str(save_path),
        "image_base64": img_base64,
        "time_frequency_analysis_report": time_frequency_analysis_report
    }

    logger("=" * 60)
    logger("时频域分析完成")
    return summary_dict 

# ============================================================
# 时频域分析系统提示词（固定）
# ============================================================
TIME_FREQUENCY_ANALYSIS_SYSTEM_PROMPT = """
你是一位专业的时间序列时频域分析专家。

你的任务：基于提供的时频统计量和时频图，对时间序列的时频域特征进行分析。

时频域分析关注信号在**时间和频率两个维度**上的变化，用于检测：
- 周期是否随时间保持稳定
- 频率成分是否发生漂移
- 是否存在局部突变或瞬态事件

分析要点：
1. **周期稳定性**：主导频率是否随时间保持稳定，还是存在明显变化
2. **频率漂移**：是否存在频率随时间缓慢漂移的现象（如设备老化、系统状态变化）
3. **局部突变**：是否存在局部时段频率突然变化（如故障、模式切换）
4. **瞬态事件**：是否存在短暂的高频或低频异常事件
5. **能量集中度**：能量在时频平面是集中还是分散
6. **信号复杂度**：时频熵反映的信号复杂程度

输出要求：
1. 分析报告为 Markdown 文本
2. 不要逐项重复统计量
3. 控制在 300-500 字
4. 基于统计量进行判断，图像仅作为辅助参考
"""

def _generate_time_frequency_analysis_report(all_tf_stats: dict, img_base64: str) -> str:
    """
    调用MLLM生成时频域分析报告

    Parameters
    ----------
    all_tf_stats : dict
        时频域统计量
    img_base64 : str
        时频图的base64编码

    Returns
    -------
    str
        时频域分析报告（包含统计量原文 + MLLM生成的摘要）
    """
    from time_series_agent.config.default_config import  task_description
    llm = get_llm_instance()
    stats_json = json.dumps(all_tf_stats, indent=2, ensure_ascii=False)
    system_msg = SystemMessage(content=TIME_FREQUENCY_ANALYSIS_SYSTEM_PROMPT)
    logger(f"时频分析系统提示词·: {system_msg.content}")
    user_content = f"""请分析以下时频统计量，并参考时频图生成时频域分析报告。

时频统计量：
{stats_json}

请基于以上信息生成时频域分析报告。
"""
    logger(f"时频分析用户提示词: {user_content}")
    user_msg = HumanMessage(content=[
        {"type": "text", "text": user_content},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}}
    ])


    try:
        time.sleep(2)
        response = llm.invoke([system_msg, user_msg])
        time.sleep(2)

        mllm_summary = response.content.strip()
        logger(f"MLLM时频域分析摘要: {mllm_summary}")
        # 拼接：时频统计结构化摘要 + MLLM生成的摘要
        final_report = f"""
# 时频域分析报告

## 一、时频域统计结构化摘要

{stats_json}

## 二、时频域分析摘要（多模态分析）

{mllm_summary}
"""
        logger(f"时频域分析报告生成完成")
        return final_report

    except Exception as e:

        logger(f"MLLM时频域分析失败: {e}", exc_info=True)
        # 失败时返回统计量作为报告
        return f"""
# 时频域分析报告（MLLM分析失败，仅包含统计量）

## 时频域统计结构化摘要

{stats_json}

**错误信息**：{e}
"""


# ==================== Tool 调用版本（供Agent调用，保持兼容） ====================

def frequency_analysis_tool(data: pd.DataFrame, column: str, image_dir: str) -> str:
    """
    频域分析（供Tool调用，多变量/单变量通用）
    返回包含统计量和分析报告的JSON字符串
    """
    try:
        result = analyze_frequency(data, column=column, image_dir=image_dir)
        if "error" in result:
            return json.dumps(result, ensure_ascii=False)
        # Tool版本返回统计量和分析报告，不返回base64（节省token）
        tool_result = {
            "frequency_statistics": result["frequency_statistics"],
            "image_path": result["image_path"],
            "frequency_analysis_report": result["frequency_analysis_report"]
        }
        return json.dumps(tool_result, indent=2, ensure_ascii=False)
    except Exception as e:
        raise ValueError(f"时频域分析工具异常: {e}")


def time_frequency_tool(data: pd.DataFrame, column: str, image_dir: str) -> str:
    """
    时频域分析（供Tool调用，多变量/单变量通用）
    返回包含统计量和分析报告的JSON字符串
    """
    try:
        result = analyze_time_frequency(data, column=column, image_dir=image_dir)
        if "error" in result:
            return json.dumps(result, ensure_ascii=False)
        # Tool版本返回统计量和分析报告，不返回base64（节省token）
        tool_result = {
            "time_frequency_statistics": result["time_frequency_statistics"],
            "image_path": result["image_path"],
            "time_frequency_analysis_report": result["time_frequency_analysis_report"]
        }
        return json.dumps(tool_result, indent=2, ensure_ascii=False)
    except Exception as e:
        raise ValueError(f"时频域分析工具异常: {e}")


def single_variable_time_series_analyzer(
        df: pd.DataFrame,
        column: str
) -> dict:
    """
    单变量时间序列分析器 - 返回分析结果字典

    对指定的单变量时间序列进行全面分析，包括：
    - 基本统计量
    - 趋势分析
    - 季节性检测
    - 平稳性检验
    - 频域统计分析
    - 时频域统计分析
    - 最近10个数据点

    Parameters
    ----------
    df : pd.DataFrame
        包含时间序列数据的DataFrame
    column : str
        要分析的列名

    Returns
    -------
    dict
        包含所有分析结果的字典
    """
    from datetime import datetime
    max_lag = 24
    # 验证输入
    if column not in df.columns:
        return {"error": f"列 '{column}' 不存在于数据中"}

    series = df[column].dropna()
    if len(series) < 10:
        return {"error": f"列 '{column}' 的数据点不足（当前 {len(series)} 个，至少需要10个）"}

    if not pd.api.types.is_numeric_dtype(series):
        return {"error": f"列 '{column}' 不是数值类型"}

    # 构建结果字典
    results = {
        "column_name": column,
        "data_length": len(series),
        "recent_values": series.tail(10).tolist(),
    }

    # 1. 基本统计量
    try:
        stats = get_basic_stats(df)
        if column in stats:
            results["basic_statistics"] = stats[column]
    except Exception as e:
        results["basic_statistics"] = {"error": str(e)}

    # 2. 趋势分析
    try:
        trend = analyze_trends(df, column=column)
        if column in trend:
            results["trend_analysis"] = trend[column]
    except Exception as e:
        results["trend_analysis"] = {"error": str(e)}

    # 3. 季节性检测
    try:
        seasonality = detect_seasonality(df, column=column, max_lag=max_lag)
        if column in seasonality:
            results["seasonality_detection"] = seasonality[column]
    except Exception as e:
        results["seasonality_detection"] = {"error": str(e)}

    # 4. 平稳性检验
    try:
        stationarity = check_stationarity(df, column=column)
        if column in stationarity:
            results["stationarity_test"] = stationarity[column]
    except Exception as e:
        results["stationarity_test"] = {"error": str(e)}

    # 5. 频域统计量
    try:
        freq_stats = compute_frequency_statistics(df, column=column)
        if column in freq_stats:
            results["frequency_statistics"] = freq_stats[column]
    except Exception as e:
        results["frequency_statistics"] = {"error": str(e)}

    # 6. 时频域统计量
    try:
        tf_stats = compute_time_frequency_statistics(df, column=column)
        if column in tf_stats:
            results["time_frequency_statistics"] = tf_stats[column]
    except Exception as e:
        results["time_frequency_statistics"] = {"error": str(e)}
    logger(f"单变量序列分析结果: {results}")
    return results


def _generate_narrative_summary(results: dict) -> str:
    """
    根据分析结果字典生成结构化文本

    Parameters
    ----------
    results : dict
        包含所有分析结果的字典

    Returns
    -------
    str
        结构化的文本摘要
    """
    import json

    lines = []

    for key, value in results.items():
        lines.append(f"{key}:")
        if isinstance(value, dict):
            for sub_key, sub_val in value.items():
                if sub_val is None:
                    lines.append(f"  {sub_key}: None")
                elif isinstance(sub_val, float):
                    lines.append(f"  {sub_key}: {sub_val:.4f}")
                elif isinstance(sub_val, list):
                    if sub_val and isinstance(sub_val[0], dict):
                        lines.append(f"  {sub_key}: {json.dumps(sub_val, ensure_ascii=False)}")
                    else:
                        formatted_list = [f"{x:.4f}" if isinstance(x, float) else str(x) for x in sub_val]
                        lines.append(f"  {sub_key}: [{', '.join(formatted_list)}]")
                elif isinstance(sub_val, dict):
                    lines.append(f"  {sub_key}:")
                    for k, v in sub_val.items():
                        if isinstance(v, float):
                            lines.append(f"    {k}: {v:.4f}")
                        else:
                            lines.append(f"    {k}: {v}")
                else:
                    lines.append(f"  {sub_key}: {sub_val}")
        elif isinstance(value, list):
            if value and isinstance(value[0], float):
                formatted_list = [f"{x:.4f}" for x in value]
                lines.append(f"  {formatted_list}")
            else:
                lines.append(f"  {value}")
        elif isinstance(value, float):
            lines.append(f"  {value:.4f}")
        else:
            lines.append(f"  {value}")
        lines.append("")
    logger(f"单变量序列分析文本摘要: {lines}")
    return "\n".join(lines)


# np.random.seed(42)
# n = 500
# time = np.arange(n)

# # 包含趋势 + 季节性 + 噪声
# series = 0.02 * time + 5 * np.sin(2 * np.pi * time / 50) + np.random.normal(0, 1, n)

# df = pd.DataFrame({'target': series})

# # 分析
# print("正在分析时间序列...")
# results = single_variable_time_series_analyzer(df, 'target')

# if "error" in results:
#     print(f"错误: {results['error']}")

# # 生成并打印摘要
# print("\n" + "=" * 80)
# print("分析报告")
# print("=" * 80 + "\n")

# summary = _generate_narrative_summary(results)
# print(summary)