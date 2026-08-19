from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Union, List, Dict, Optional, Tuple
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import io
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _setup_chinese_font_plt() -> None:
    """设置matplotlib中文字体，复用data_analysis_tools.py中的逻辑"""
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


def evaluate_forecast(
    y_true: Union[np.ndarray, List[float], pd.Series],
    y_pred: Union[np.ndarray, List[float], pd.Series],
    series_length: Optional[int] = None
) -> dict[str, float]:
    """
    评估预测结果，计算MAE、MSE、MAPE指标

    Parameters
    ----------
    y_true : Union[np.ndarray, List[float], pd.Series]
        真实值序列
    y_pred : Union[np.ndarray, List[float], pd.Series]
        预测值序列
    series_length : Optional[int]
        序列长度（可选，用于校验）

    Returns
    -------
    dict[str, float]
        包含MAE、MSE、MAPE的字典
    """
    try:
        y_true_arr = np.asarray(y_true, dtype=np.float64)
        y_pred_arr = np.asarray(y_pred, dtype=np.float64)

        if series_length is not None:
            if len(y_true_arr) != series_length or len(y_pred_arr) != series_length:
                logger.warning(
                    f"序列长度校验失败: y_true长度={len(y_true_arr)}, "
                    f"y_pred长度={len(y_pred_arr)}, 期望长度={series_length}"
                )
                return {"MAE": float("inf"), "MSE": float("inf"), "MAPE": float("inf"), "error": "length_mismatch"}

        if len(y_true_arr) != len(y_pred_arr):
            logger.warning(
                f"真实值和预测值长度不一致: y_true长度={len(y_true_arr)}, y_pred长度={len(y_pred_arr)}"
            )
            return {"MAE": float("inf"), "MSE": float("inf"), "MAPE": float("inf"), "error": "length_mismatch"}

        if len(y_true_arr) == 0:
            logger.warning("输入序列为空")
            return {"MAE": float("inf"), "MSE": float("inf"), "MAPE": float("inf"), "error": "empty_input"}

        nan_mask_true = np.isnan(y_true_arr)
        nan_mask_pred = np.isnan(y_pred_arr)
        valid_mask = ~(nan_mask_true | nan_mask_pred)
        valid_count = np.sum(valid_mask)

        if valid_count == 0:
            logger.warning("所有数据点均为NaN")
            return {"MAE": float("inf"), "MSE": float("inf"), "MAPE": float("inf"), "error": "all_nan"}

        if valid_count < 3:
            logger.warning(
                f"有效数据点太少 ({valid_count} < 3)，评估结果可能不可靠"
            )

        y_true_valid = y_true_arr[valid_mask]
        y_pred_valid = y_pred_arr[valid_mask]

        errors = y_true_valid - y_pred_valid
        abs_errors = np.abs(errors)

        mae = float(np.mean(abs_errors))
        mse = float(np.mean(errors ** 2))

        epsilon = 1e-10
        y_true_safe = np.where(np.abs(y_true_valid) < epsilon, epsilon, y_true_valid)
        mape = float(np.mean(np.abs(errors / y_true_safe)) * 100)

        return {"MAE": mae, "MSE": mse, "MAPE": mape}

    except Exception as e:
        logger.error(f"evaluate_forecast执行异常: {e}", exc_info=True)
        return {"MAE": float("inf"), "MSE": float("inf"), "MAPE": float("inf"), "error": str(e)}


def split_train_test(
    data: pd.DataFrame,
    test_ratio: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    按时间顺序划分训练集和测试集（默认8:2划分）

    Parameters
    ----------
    data : pd.DataFrame
        输入数据
    test_ratio : float
        测试集比例，默认0.2

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (train_data, test_data)
    """
    try:
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"data必须是pd.DataFrame类型，当前类型: {type(data)}")

        if test_ratio <= 0 or test_ratio >= 1:
            raise ValueError(f"test_ratio必须在(0, 1)之间，当前值: {test_ratio}")

        total_length = len(data)
        if total_length == 0:
            logger.warning("输入数据为空，返回空DataFrame")
            return pd.DataFrame(), pd.DataFrame()

        test_size = int(total_length * test_ratio)
        train_size = total_length - test_size

        if train_size == 0:
            logger.warning("训练集大小为0，调整划分比例")
            train_size = max(1, total_length - 1)
            test_size = total_length - train_size

        train_data = data.iloc[:train_size].copy()
        test_data = data.iloc[train_size:].copy()

        logger.info(
            f"数据集划分完成: 训练集={len(train_data)}条, 测试集={len(test_data)}条, "
            f"测试集比例={len(test_data)/total_length:.4f}"
        )

        return train_data, test_data

    except Exception as e:
        logger.error(f"split_train_test执行异常: {e}", exc_info=True)
        raise


def calculate_metrics_multi_model(
    y_true: Union[np.ndarray, List[float], pd.Series],
    predictions_dict: dict[str, Union[np.ndarray, List[float], pd.Series]]
) -> dict[str, dict[str, float]]:
    """
    批量评估多个模型的预测结果

    Parameters
    ----------
    y_true : Union[np.ndarray, List[float], pd.Series]
        真实值序列
    predictions_dict : dict[str, Union[np.ndarray, List[float], pd.Series]]
        模型预测结果字典，key为模型名，value为预测值序列

    Returns
    -------
    dict[str, dict[str, float]]
        各模型的评估指标 {model_name: {MAE, MSE, MAPE}}
    """
    try:
        if not predictions_dict:
            logger.warning("predictions_dict为空，返回空字典")
            return {}

        results = {}
        for model_name, y_pred in predictions_dict.items():
            logger.info(f"正在评估模型: {model_name}")
            metrics = evaluate_forecast(y_true, y_pred)
            results[model_name] = metrics

        logger.info(
            f"多模型评估完成，共评估 {len(results)} 个模型: {list(results.keys())}"
        )

        return results

    except Exception as e:
        logger.error(f"calculate_metrics_multi_model执行异常: {e}", exc_info=True)
        return {}


def select_best_models(
    metrics_dict: dict[str, dict[str, float]],
    k: int = 3,
    criterion: str = "MSE"
) -> List[str]:
    """
    按指定指标选择Top-K最优模型

    Parameters
    ----------
    metrics_dict : dict[str, dict[str, float]]
        各模型的评估指标 {model_name: {MAE, MSE, MAPE}}
    k : int
        选择的模型数量，默认3
    criterion : str
        评估标准，支持"MAE"、"MSE"、"MAPE"，默认"MSE"

    Returns
    -------
    List[str]
        Top-K模型名列表（按性能从好到差排序）
    """
    try:
        if not metrics_dict:
            logger.warning("metrics_dict为空，返回空列表")
            return []

        valid_criteria = ["MAE", "MSE", "MAPE"]
        if criterion not in valid_criteria:
            logger.warning(
                f"不支持的评估标准: {criterion}，使用默认标准 MSE"
            )
            criterion = "MSE"

        model_scores = []
        for model_name, metrics in metrics_dict.items():
            score = metrics.get(criterion, float("inf"))
            if "error" in metrics:
                logger.info(f"模型 {model_name} 存在错误标记，排序靠后")
                score = float("inf")
            model_scores.append((model_name, score))

        model_scores.sort(key=lambda x: x[1])
        sorted_models = [name for name, _ in model_scores]
        best_models = sorted_models[:k]

        logger.info(
            f"按 {criterion} 选择 Top-{k} 模型: {best_models}, "
            f"对应分数: {[metrics_dict[m].get(criterion) for m in best_models]}"
        )

        return best_models

    except Exception as e:
        logger.error(f"select_best_models执行异常: {e}", exc_info=True)
        return []


def plot_prediction_comparison(
    history_series: Union[pd.Series, np.ndarray, List[float]],
    prediction_series: Union[pd.Series, np.ndarray, List[float]],
    target_column: str,
    save_dir: Union[str, Path],
    title: str = "Prediction vs History"
) -> Tuple[str, str]:
    """
    绘制历史真实值与预测值的对比折线图，并保存为PNG文件

    Parameters
    ----------
    history_series : Union[pd.Series, np.ndarray, List[float]]
        历史真实值序列
    prediction_series : Union[pd.Series, np.ndarray, List[float]]
        预测值序列
    target_column : str
        目标列名称（用于标注Y轴）
    save_dir : Union[str, Path]
        图像保存目录
    title : str
        图表标题，默认"Prediction vs History"

    Returns
    -------
    Tuple[str, str]
        (save_path_str, base64_str) 保存路径和base64编码的图像字符串
    """
    try:
        _setup_chinese_font_plt()

        history_arr = np.asarray(history_series, dtype=np.float64)
        prediction_arr = np.asarray(prediction_series, dtype=np.float64)

        if len(history_arr) == 0 and len(prediction_arr) == 0:
            logger.warning("历史序列和预测序列均为空")
            return "", ""

        save_dir_path = Path(save_dir)
        save_dir_path.mkdir(parents=True, exist_ok=True)

        history_len = len(history_arr)
        prediction_len = len(prediction_arr)

        history_x = np.arange(history_len)
        prediction_x = np.arange(history_len, history_len + prediction_len)

        fig, ax = plt.subplots(figsize=(12, 6))

        if history_len > 0:
            ax.plot(
                history_x, history_arr,
                color="#1f77b4", linestyle="-", linewidth=1.5,
                label="历史真实值 (History)", alpha=0.9
            )

        if prediction_len > 0:
            ax.plot(
                prediction_x, prediction_arr,
                color="#d62728", linestyle="--", linewidth=2.0,
                label="预测值 (Prediction)", alpha=0.9
            )

        if history_len > 0 and prediction_len > 0:
            ax.axvline(
                x=history_len - 0.5,
                color="gray", linestyle=":", linewidth=1.5,
                alpha=0.7, label="预测起始点"
            )

        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("时间步 (Time Step)", fontsize=12)
        ax.set_ylabel(f"{target_column} 数值", fontsize=12)
        ax.legend(loc="best", fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle="-")

        all_values = np.concatenate([
            history_arr[~np.isnan(history_arr)] if history_len > 0 else np.array([]),
            prediction_arr[~np.isnan(prediction_arr)] if prediction_len > 0 else np.array([])
        ])
        if len(all_values) > 0:
            y_min = np.min(all_values)
            y_max = np.max(all_values)
            y_margin = (y_max - y_min) * 0.1 if y_max != y_min else 1.0
            ax.set_ylim(y_min - y_margin, y_max + y_margin)

        plt.tight_layout()

        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_filename = f"prediction_comparison_{target_column}_{timestamp}.png"
        save_path = save_dir_path / save_filename

        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        plt.close(fig)

        save_path_str = str(save_path)
        logger.info(f"预测对比图已保存: {save_path_str}")

        return save_path_str, img_base64

    except Exception as e:
        logger.error(f"plot_prediction_comparison执行异常: {e}", exc_info=True)
        return "", ""


def save_final_evaluation_csv(
    best_situation: dict,
    future_data: dict,
    target_column: str,
    save_dir: str,
) -> str:
    """
    从 best_situation 中提取最优轮次的模型独立预测和集成预测，
    使用 future_data 作为真值，调用 calculate_metrics_multi_model 评估，
    结果以 CSV 表格保存到本地。

    Parameters
    ----------
    best_situation : dict
        State 中的 best_situation，包含 best_model_selection_report、best_ensemble_prediction
    future_data : dict
        未来真值数据（序列化 dict，key 为列名，value 为列表）
    target_column : str
        目标列名
    save_dir : str
        CSV 保存目录

    Returns
    -------
    str
        保存的 CSV 文件路径，失败时返回空字符串
    """
    try:
        if not best_situation:
            logger.warning("best_situation 为空，跳过最终评估")
            return ""

        # 提取真值
        if target_column not in future_data:
            logger.warning(f"future_data 中找不到目标列: {target_column}")
            return ""
        y_true = future_data[target_column]

        # 构建 predictions_dict
        predictions_dict: dict[str, list] = {}

        # 1. 从 best_model_selection_report 中提取 is_selected_finally=True 的模型
        selection_report = best_situation.get("best_model_selection_report") or {}
        for model_name, entry in selection_report.items():
            if isinstance(entry, dict) and entry.get("is_selected_finally", False):
                pred = entry.get("prediction", [])
                if pred:
                    predictions_dict[model_name] = pred

        # 2. 添加 ensemble 预测
        ensemble_pred = best_situation.get("best_ensemble_prediction", [])
        if ensemble_pred:
            predictions_dict["ensemble"] = ensemble_pred

        if not predictions_dict:
            logger.warning("best_situation 中无有效预测结果，跳过最终评估")
            return ""

        # 调用评估工具
        metrics = calculate_metrics_multi_model(y_true, predictions_dict)
        if not metrics:
            logger.warning("最终评估结果为空")
            return ""

        # 构建 DataFrame 表格
        rows = []
        for model_name, m in metrics.items():
            rows.append({
                "模型": model_name,
                "MAE": f"{m.get('MAE', 'N/A'):.6f}",
                "MSE": f"{m.get('MSE', 'N/A'):.6f}",
                "MAPE(%)": f"{m.get('MAPE', 'N/A'):.4f}",
            })
        df = pd.DataFrame(rows)

        # 保存 CSV
        save_dir_path = Path(save_dir)
        save_dir_path.mkdir(parents=True, exist_ok=True)

        from datetime import datetime
        best_round = best_situation.get("best_round", "?")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"best_situation_eval_round{best_round}_{timestamp}.csv"
        csv_path = save_dir_path / csv_filename

        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(
            f"最优轮次评估结果已保存: {csv_path}\n"
            f"评估指标:\n{df.to_string(index=False)}"
        )

        return str(csv_path)

    except Exception as e:
        logger.error(f"save_final_evaluation_csv 执行异常: {e}", exc_info=True)
        return ""
