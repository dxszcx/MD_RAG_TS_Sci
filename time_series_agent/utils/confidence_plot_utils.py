"""
时间序列预测Agent系统 - 置信区间图生成工具
提供公共的置信区间图生成函数，供ForecastAgent和ReportAgent使用
"""

import io
import base64
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import os
from datetime import datetime


def generate_confidence_interval_plots(
    predictions_dict: dict[str, List[float]],
    save_to_disk: bool = False,
    save_dir: str = "confidence_plots"
) -> dict[str, str]:
    """
    生成3种置信水平的置信区间图，返回base64编码

    Args:
        predictions_dict: 各模型预测值字典，key为模型名称，value为预测值列表
        save_to_disk: 是否保存到磁盘
        save_dir: 保存目录（默认为 confidence_plots）

    Returns:
        dict[str, str]: 置信水平 -> base64编码的字典
    """
    if not predictions_dict:
        return {}

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
    plt.rcParams['axes.unicode_minus'] = False

    predictions_array = np.array(list(predictions_dict.values()))
    model_names = list(predictions_dict.keys())
    horizon = len(list(predictions_dict.values())[0])
    time_steps = np.arange(horizon)

    model_colors = ['#FF6B6B', '#2ECC71', '#F39C12', '#9B59B6', '#3498DB', '#E74C3C', '#1ABC9C']
    model_markers = ['o', 's', '^', 'D', 'v', '<', '>']

    confidence_levels = [0.8, 0.9, 0.95]
    plot_base64_dict = {}

    if save_to_disk:
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for confidence_level in confidence_levels:
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100

        lower_bounds = np.percentile(predictions_array, lower_percentile, axis=0)
        upper_bounds = np.percentile(predictions_array, upper_percentile, axis=0)

        fig, ax = plt.subplots(figsize=(12, 7))

        ax.fill_between(time_steps, lower_bounds, upper_bounds,
                        alpha=0.25,
                        color='#3498DB',
                        label=f'{int(confidence_level * 100)}% 置信区间')

        ax.plot(time_steps, lower_bounds,
                color='#2980B9',
                linestyle='--',
                linewidth=1.5,
                alpha=0.6,
                label='置信区间下界')

        ax.plot(time_steps, upper_bounds,
                color='#2980B9',
                linestyle='--',
                linewidth=1.5,
                alpha=0.6,
                label='置信区间上界')

        for i, model_name in enumerate(model_names):
            color = model_colors[i % len(model_colors)]
            marker = model_markers[i % len(model_markers)]
            linewidth = 2.5 if model_name == '集成预测' else 2
            ax.plot(time_steps, predictions_array[i],
                    color=color,
                    marker=marker,
                    markersize=6,
                    linewidth=linewidth,
                    alpha=0.8,
                    label=model_name)

        ax.set_xlabel('时间点', fontsize=12, fontweight='bold')
        ax.set_ylabel('预测值', fontsize=12, fontweight='bold')
        ax.set_title(f'各模型预测曲线与 {int(confidence_level * 100)}% 置信区间',
                     fontsize=14, fontweight='bold', pad=20)

        ax.set_xticks(time_steps[::max(1, horizon // 12)])
        ax.set_xticklabels([f'步 {i + 1}' for i in time_steps[::max(1, horizon // 12)]])

        ax.grid(True, alpha=0.3, linestyle='--')

        ax.legend(loc='upper left', fontsize=10, framealpha=0.9, ncol=2)

        y_min = min(np.min(predictions_array), np.min(lower_bounds)) - 0.8
        y_max = max(np.max(predictions_array), np.max(upper_bounds)) + 0.8
        ax.set_ylim(y_min, y_max)

        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
        img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        buf.close()

        plot_base64_dict[f'{int(confidence_level * 100)}%'] = img_base64

        if save_to_disk:
            filename = f"confidence_interval_{int(confidence_level * 100)}pct_{timestamp}.png"
            filepath = os.path.join(save_dir, filename)
            fig.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')

        plt.close(fig)

    return plot_base64_dict
