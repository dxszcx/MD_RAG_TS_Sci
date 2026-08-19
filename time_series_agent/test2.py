import pandas as pd
import numpy as np
from typing import Dict

def difference_statistics(df: pd.DataFrame) -> Dict:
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


def logger(message):
    """简单的日志输出函数"""
    print(message)

# 示例数据（包含日期列）
df = pd.DataFrame({
    'date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
    'ot_value': [6.402, 6.753, 3.658, 3.658, 4.150],
    'temperature': [25.1, 25.3, 24.8, 24.9, 25.0],
    'pressure': [101.2, 101.5, 100.8, 100.9, 101.0]
})

# 计算每个数值列的差分统计量
diff_stats = difference_statistics(df)

# 查看结果
for var, stats in diff_stats.items():
    print(f"\n{var} 的差分统计量:")
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}")