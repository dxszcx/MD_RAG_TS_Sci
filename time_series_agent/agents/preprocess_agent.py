"""
时间序列预测Agent系统 - 数据预处理Agent（多变量版本）

预处理流程：
1. 缺失值处理：纯Python规则插补（不使用LLM）
2. 生成各变量统计摘要
3. 由LLM根据统计摘要为各变量选择异常值检测策略（仅检测策略，不含处理策略）
4. 按策略检测异常值，并用全局保形插值(PCHIP)处理，得到最终 cleaned_history
"""

import json

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.interpolate import PchipInterpolator
from langchain_core.messages import HumanMessage,SystemMessage

from time_series_agent.utils.logger import logger
from time_series_agent.utils.data_analysis_tools import (
    detect_seasonality,
    difference_statistics,
    get_basic_stats,
)
from time_series_agent.config.configs import (
    get_llm_instance,
    Public_Config,
    PreprocessAgent_Config,
)


class OutlierDetectionResult(BaseModel):
    """各列异常值检测策略（仅包含检测策略，不包含处理策略）"""
    data: dict[str, str] = Field(description="各列异常值检测策略，键为列名，值为检测策略")


class PreprocessAgent:
    """
    数据预处理Agent（多变量版本）
    核心流程：缺失值规则插补 → 统计摘要 → LLM选择检测策略 → PCHIP处理异常值
    """
    SYSTEM_PROMPT = f"""你是一位专业的时间序列数据异常值检测专家。

你的任务：
- 根据给定的各变量统计摘要，为每个变量选择最合适的异常值检测策略。

可选的检测策略：
- "iqr"：四分位距法，稳健，适合分布偏态或存在较多极端值的情况
- "zscore"：Z分数法，适合近似正态分布的数据
- "percentile"：百分位数法，根据分位数边界检测极端值
- "none"：不检测异常值，适合数据平稳、无明显异常的情况

数据集描述：
{Public_Config["dataset_description"]}

输出要求：
- 严格按照指定的 JSON 格式输出
- 每个变量独立给出检测策略
"""

    def __init__(self):
        self._system_prompt = PreprocessAgent.SYSTEM_PROMPT
        self.llm = get_llm_instance()
        self.structured_llm = self.llm.with_structured_output(
            OutlierDetectionResult,
            method='json_mode'
        )
        self.outlier_threshold = PreprocessAgent_Config["outlier_threshold"]
        self.all_columns = Public_Config["input_columns"]

        logger("预处理Agent初始化完成")

    # ==================== 主流程 ====================
    def run(self, raw_history: pd.DataFrame) -> pd.DataFrame:
        """运行数据预处理，返回最终的 cleaned_history"""
        # 1. 缺失值处理（纯Python规则实现）
        cleaned_history = self._handle_missing_values(raw_history)

        # 2. 生成各变量统计摘要
        statistical_summary = self._generate_statistical_summary(cleaned_history)

        # 3. LLM根据统计摘要选择异常值检测策略
        detect_strategies = self._get_outlier_detection_strategies(statistical_summary)

        # 4. 按策略检测异常值并用PCHIP处理
        cleaned_history = self._handle_outliers(cleaned_history, detect_strategies)

        logger(f"数据预处理完成：{len(cleaned_history)} 行 × {len(cleaned_history.columns)} 列")
        return cleaned_history

    # ==================== 缺失值处理 ====================
    def _handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        缺失值处理（纯Python规则实现，不使用LLM）：
        对每个变量列定位缺失值位置，并按前后取值情况选择插补规则。
        """
        logger("开始缺失值处理（规则插补）")
        cleaned = data.copy()
        for col in self.all_columns:
            if col not in cleaned.columns:
                continue
            missing_positions = cleaned.index[cleaned[col].isna()].tolist()
            logger(f"列 '{col}'：缺失值位置 {missing_positions}")
            cleaned[col] = self._impute_missing_column(cleaned[col])
        return cleaned

    def _impute_missing_column(self, series: pd.Series) -> pd.Series:
        """
        对单列执行缺失值规则插补：
        - 前后均为正常值：线性插值
        - 仅前一个值为正常值：用前一个值填充
        - 仅后一个值为正常值：用后一个值填充
        - 前后均为缺失值：全局保形插值(PCHIP)
        """
        values = series.to_numpy(dtype=float)
        missing_mask = np.isnan(values)
        if not missing_mask.any():
            return series

        valid_positions = np.where(~missing_mask)[0]
        valid_values = values[valid_positions]
        result = values.copy()
        missing_positions = np.where(missing_mask)[0]

        # 将连续缺失位置划分为若干缺失段
        runs = []
        start = missing_positions[0]
        prev = missing_positions[0]
        for idx in missing_positions[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                runs.append((start, prev))
                start = idx
                prev = idx
        runs.append((start, prev))

        for start, end in runs:
            prev_idx = start - 1
            next_idx = end + 1
            has_prev = prev_idx >= 0
            has_next = next_idx < len(values)
            run_len = end - start + 1

            if has_prev and has_next:
                if run_len == 1:
                    # 前后均为正常值：线性插值
                    result[start] = (values[prev_idx] + values[next_idx]) / 2.0
                else:
                    # 段首仅前一个为正常值：用前一个值填充
                    result[start] = values[prev_idx]
                    # 段尾仅后一个为正常值：用后一个值填充
                    result[end] = values[next_idx]
                    if run_len >= 3:
                        # 段中前后均为缺失值：全局保形插值(PCHIP)
                        pchip = PchipInterpolator(valid_positions, valid_values)
                        mid = np.arange(start + 1, end, dtype=float)
                        result[start + 1:end] = pchip(mid)
            elif has_prev:
                # 尾部缺失段：仅前一个为正常值，用前一个值填充
                result[start:end + 1] = values[prev_idx]
            else:
                # 头部缺失段：仅后一个为正常值，用后一个值填充
                result[start:end + 1] = values[next_idx]

        return pd.Series(result, index=series.index, name=series.name)

    # ==================== 统计摘要 ====================
    def _generate_statistical_summary(self, data: pd.DataFrame) -> dict:
        """调用 data_analysis_tools 中的统计函数生成各变量统计摘要"""
        basic_stats = get_basic_stats(data)
        diff_stats = difference_statistics(data)
        seasonal_stats = detect_seasonality(data, column=None, max_lag=24)

        summary = {}
        for col in self.all_columns:
            if col not in data.columns:
                continue
            summary[col] = {
                "basic_stats": basic_stats[col],
                "diff_stats": diff_stats[col],
                "seasonal_stats": seasonal_stats[col],
            }
        return summary

    # ==================== 异常值检测策略 ====================
    def _get_outlier_detection_strategies(self, summary: dict) -> dict[str, str]:
        """使用统计摘要作为输入，由LLM为各变量生成异常值检测策略（仅检测策略）"""
        user_content = f"""{self._system_prompt}

给定以下各变量的统计摘要（JSON）：
{json.dumps(summary, ensure_ascii=False)}

请为每个变量选择异常值检测策略，并以 JSON 格式返回。
输出必须是一个包含 "data" 字段的对象，"data" 为键值对（键为列名，值为检测策略），
策略取值只能为："iqr"、"zscore"、"percentile" 或 "none"。

JSON 格式示例：
{{"data": {{"HUFL": "iqr", "HULL": "zscore", "MUFL": "iqr", "MULL": "none", "LUFL": "zscore", "LULL": "percentile", "OT": "iqr"}}}}

要求：
1. 每个变量都必须给出检测策略。
2. 仅返回纯 JSON 对象，不要 markdown 代码块，不要额外解释。
"""
        logger(f"LLM 用户输入: {user_content}")
        result: OutlierDetectionResult = self.structured_llm.invoke([
        SystemMessage(content=self._system_prompt),
        HumanMessage(content=user_content)
    ])
        logger(f"LLM 返回结果: {result}")
        
        strategies = result.data
        logger(f"LLM 返回的异常值检测策略: {strategies}")
        missing_cols = [col for col in self.all_columns if col not in strategies]
        if missing_cols:
            raise ValueError(f"LLM 返回结果中缺少以下列的检测策略: {missing_cols}")

        logger(f"LLM 返回的异常值检测策略: {strategies}")
        return strategies

    # ==================== 异常值处理 ====================
    def _handle_outliers(self, data: pd.DataFrame, detect_strategies: dict[str, str]) -> pd.DataFrame:
        """按各列检测策略检测异常值，并对异常值使用PCHIP处理"""
        logger("开始异常值检测与PCHIP处理")
        cleaned = data.copy()
        for col, strategy in detect_strategies.items():
            if col not in cleaned.columns:
                continue
            if strategy == "none":
                logger(f"列 '{col}'：检测策略=none，跳过异常值处理")
                continue

            outlier_positions = self._detect_outliers(cleaned[col], strategy)
            if len(outlier_positions) == 0:
                logger(f"列 '{col}'：未检测到异常值")
                continue

            logger(f"列 '{col}'：检测到 {len(outlier_positions)} 个异常值，位置 {outlier_positions.tolist()}")
            cleaned[col] = self._replace_outliers_pchip(cleaned[col], outlier_positions)
        return cleaned

    def _detect_outliers(self, series: pd.Series, strategy: str) -> np.ndarray:
        """按指定策略检测异常值，返回异常值所在的位置索引数组"""
        values = series.to_numpy(dtype=float)

        if strategy == "iqr":
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            lower = q1 - self.outlier_threshold * iqr
            upper = q3 + self.outlier_threshold * iqr
            return np.where((values < lower) | (values > upper))[0]

        if strategy == "zscore":
            z = (values - values.mean()) / values.std()
            return np.where(np.abs(z) > self.outlier_threshold)[0]

        if strategy == "percentile":
            lower = np.percentile(values, 1)
            upper = np.percentile(values, 99)
            return np.where((values < lower) | (values > upper))[0]

        raise ValueError(f"不支持的异常值检测策略: {strategy}")

    def _replace_outliers_pchip(self, series: pd.Series, outlier_positions: np.ndarray) -> pd.Series:
        """使用全局保形插值(PCHIP)替换检测到的异常值"""
        values = series.to_numpy(dtype=float)
        result = values.copy()

        outlier_mask = np.zeros(len(values), dtype=bool)
        outlier_mask[outlier_positions] = True
        valid_positions = np.where(~outlier_mask)[0]

        pchip = PchipInterpolator(valid_positions, result[valid_positions])
        result[outlier_positions] = pchip(outlier_positions.astype(float))

        return pd.Series(result, index=series.index, name=series.name)