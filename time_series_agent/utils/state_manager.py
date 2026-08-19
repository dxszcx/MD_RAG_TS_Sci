from __future__ import annotations

from typing import Annotated, Any, List, Optional, Sequence
from typing_extensions import TypedDict
from datetime import datetime
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
import pandas as pd
import json
from time_series_agent.utils.logger import logger



# ============================================================
# 自定义 Reducer 函数
# ============================================================

def reduce_forecast_history(
    existing: Optional[List[dict]] = None,
    new: Optional[List[dict] | dict] = None,
) -> List[dict]:
    """合并 forecast_history 列表，采用追加策略而非覆盖。

    Args:
        existing: 已存在的 forecast_history 列表，可能为 None。
        new: 新增的记录，可以是单个 dict 或 dict 列表，可能为 None。

    Returns:
        合并后的 forecast_history 列表。
    """
    if existing is None:
        existing = []
    if new is None:
        logger("reduce_forecast_history: 无新增记录，返回现有历史")
        return existing

    if isinstance(new, dict):
        new_list = [new]
    else:
        new_list = list(new)

    result = existing + new_list
    logger(
        f"reduce_forecast_history: 追加 {len(new_list)} 条记录，历史总长度={len(result)}"
    )
    return result


def reduce_score_history(
    existing: Optional[List[dict]] = None,
    new: Optional[List[dict] | dict] = None,
) -> List[dict]:
    """合并 score_history 列表，采用追加策略而非覆盖。

    Args:
        existing: 已存在的 score_history 列表，可能为 None。
        new: 新增的记录，可以是单个 dict 或 dict 列表，可能为 None。

    Returns:
        合并后的 score_history 列表。
    """
    if existing is None:
        existing = []
    if new is None:
        logger("reduce_score_history: 无新增记录，返回现有历史")
        return existing

    if isinstance(new, dict):
        new_list = [new]
    else:
        new_list = list(new)

    result = existing + new_list
    logger(
        f"reduce_score_history: 追加 {len(new_list)} 条记录，历史总长度={len(result)}"
    )
    return result


def reduce_reflect_history(
    existing: Optional[List[dict]] = None,
    new: Optional[List[dict] | dict] = None,
) -> List[dict]:
    """合并 reflect_history 列表，采用追加策略而非覆盖。

    Args:
        existing: 已存在的 reflect_history 列表，可能为 None。
        new: 新增的记录，可以是单个 dict 或 dict 列表，可能为 None。

    Returns:
        合并后的 reflect_history 列表。
    """
    if existing is None:
        existing = []
    if new is None:
        logger("reduce_reflect_history: 无新增记录，返回现有历史")
        return existing

    if isinstance(new, dict):
        new_list = [new]
    else:
        new_list = list(new)

    result = existing + new_list
    logger(
        f"reduce_reflect_history: 追加 {len(new_list)} 条记录，历史总长度={len(result)}"
    )
    return result


def reduce_model_cache(
    existing: Optional[dict] = None,
    new: Optional[dict] = None,
) -> dict:
    """合并模型缓存字典，保留已有键，更新新增键。
    对同模型名条目：deep merge 字段，新增字段覆盖旧字段，未出现的字段保留。

    Args:
        existing: 已存在的模型缓存字典，可能为 None。
        new: 新增/更新的缓存字典，可能为 None。

    Returns:
        合并后的模型缓存字典。
    """
    if existing is None:
        existing = {}
    if new is None:
        logger("reduce_model_cache: 无新增缓存，返回现有缓存")
        return existing.copy()

    result = dict(existing)
    for model_name, new_entry in new.items():
        if model_name not in result:
            result[model_name] = dict(new_entry) if isinstance(new_entry, dict) else new_entry
        else:
            old_entry = result[model_name]
            if isinstance(old_entry, dict) and isinstance(new_entry, dict):
                merged = dict(old_entry)
                merged.update(new_entry)  # new 字段覆盖旧字段
                result[model_name] = merged
            else:
                result[model_name] = new_entry

    updated_keys = [k for k in new.keys() if k in existing]
    added_keys = [k for k in new.keys() if k not in existing]
    logger(
        f"reduce_model_cache: 新增 {len(added_keys)} 个键，更新 {len(updated_keys)} 个键，总键数={len(result)}"
    )
    return result


def reduce_model_selection_eval_history(
    existing: Optional[List[dict]] = None,
    new: Optional[List[dict] | dict] = None,
) -> List[dict]:
    """合并 model_selection_eval_history 列表，采用追加策略。

    Args:
        existing: 已存在的 history 列表，可能为 None。
        new: 新增的记录，可以是单个 dict 或 dict 列表，可能为 None。

    Returns:
        合并后的 history 列表（按轮次先后插入表尾）。
    """
    if existing is None:
        existing = []
    if new is None:
        logger(
            "reduce_model_selection_eval_history: 无新增记录，返回现有历史"
        )
        return existing

    if isinstance(new, dict):
        new_list = [new]
    else:
        new_list = list(new)

    result = existing + new_list
    logger(
        f"reduce_model_selection_eval_history: 追加 {len(new_list)} 条记录，历史总长度={len(result)} 条"
    )
    return result


# ============================================================
# 历史记录 TypedDict
# ============================================================

class ForecastRoundRecord(TypedDict, total=False):
    """单轮预测历史记录。

    Attributes:
        round_num: 轮次编号。
        timestamp: 记录创建的 ISO 格式时间戳。
        selected_models: 本轮选中的模型名称列表。
        model_eval_results: 各模型的评估结果字典。
        model_selection_report: 模型选择报告（字符串或字典格式）。
        weight_allocation_report: 权重分配报告（字典格式）。
        individual_predictions: 各模型的单独预测结果，键为模型名，值为预测值列表。
        ensemble_prediction: 集成预测结果列表。
    """

    round_num: int
    timestamp: str
    model_eval_results: dict
    model_selection_report: str | dict
    weight_allocation_report: dict
    individual_predictions: dict[str, list[float]]
    ensemble_prediction: list[float]


class ScoreRoundRecord(TypedDict, total=False):
    """单轮评分历史记录。

    Attributes:
        round_num: 轮次编号。
        timestamp: 记录创建的 ISO 格式时间戳。
        trend_classification: 趋势维度评级（A/B/C/D）。
        trend_score: 趋势维度得分。
        trend_reason: 趋势维度评级理由。
        periodicity_classification: 周期性维度评级（A/B/C/D）。
        periodicity_score: 周期性维度得分。
        periodicity_reason: 周期性维度评级理由。
        dynamic_classification: 动态特性维度评级（A/B/C/D）。
        dynamic_score: 动态特性维度得分。
        dynamic_reason: 动态特性维度评级理由。
        overall_score: 综合加权得分（0-100）。
        passed: 是否通过质量门槛。
    """

    round_num: int
    timestamp: str
    trend_classification: str
    trend_score: int
    trend_reason: str
    periodicity_classification: str
    periodicity_score: int
    periodicity_reason: str
    dynamic_classification: str
    dynamic_score: int
    dynamic_reason: str
    overall_score: float
    passed: bool


class ReflectRoundRecord(TypedDict, total=False):
    """单轮反思历史记录。

    Attributes:
        round_num: 轮次编号。
        timestamp: 记录创建的 ISO 格式时间戳。
        prev_eval_result: 上一轮的评估结果字典。
        suggestion_type: 建议类型（如模型选择调整、权重重新分配等）。
        specific_suggestion: 具体的改进建议描述。
        fallback_direction: 回退方向，"model_selection" 或 "weight_allocation"。
    """

    round_num: int
    timestamp: str
    prev_eval_result: dict
    suggestion_type: str
    specific_suggestion: str
    fallback_direction: str


# ============================================================
# 全局 LangGraph State TypedDict
# ============================================================

class ForecastAgentState(TypedDict, total=False):
    """时间序列预测 Agent 的全局 LangGraph State。

    所有字段均为可选（total=False），便于在图的不同节点逐步填充。
    使用 Annotated + 自定义 Reducer 的字段支持跨节点增量合并。
    """

    # ---- 消息通道（LangGraph 内置 reducer） ----
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ---- 输入数据与任务描述 ----
    raw_history: Any  # 历史数据（供预处理/模型使用）
    dataset_description: str
    prediction_task_description: str
    input_feature_columns: list[str]
    target_column: str

    # ---- 预处理 ----
    preprocess_strategy: dict
    cleaned_data: Any  # 兼容旧字段（保留但不推荐使用）
    cleaned_history: Any  # 预处理后的历史数据（=raw_history经PreprocessAgent处理后）

    # ---- 分析阶段 ----
    history_analysis_report: dict

    # ---- 历史记录（自定义 reducer：追加） ----
    forecast_history: Annotated[List[dict], reduce_forecast_history]
    score_history: Annotated[List[dict], reduce_score_history]
    reflect_history: Annotated[List[dict], reduce_reflect_history]

    # ---- 模型结果缓存（自定义 reducer：合并字典） ----
    model_results_cache: Annotated[dict, reduce_model_cache]

    # ---- 模型选择评估历史（每轮一份报告，自定义 reducer：追加） ----
    # 单份报告结构：{"模型名": {MAE, MSE, MAPE, prediction, selected_reason, is_selected_finally}}
    model_selection_eval_history: Annotated[List[dict], reduce_model_selection_eval_history]

    # ---- 历史目标序列分析（供结果评估和权重分配使用） ----
    # 包含两个子属性: history_target_analysis_results（单变量时序分析结果dict）
    #                history_target_analysis_summary（分析结果文本摘要）
    history_target_analysis: dict

    # ---- 当前轮次状态 ----
    current_round: int
    current_selected_models: list[str]
    current_model_selection_report: dict
    current_weight_alloc_report: dict
    weight_alloc_report_history: list

    # ---- 当前评分状态 ----
    current_score_classification: dict
    current_score_record: dict
    current_overall_score: float
    current_passed: bool

    # ---- 当前反思状态 ----
    current_reflection: dict
    current_fallback_direction: str

    # ---- 最终输出 ----
    final_report: str

    # ---- 控制与元信息 ----
    loop_count: int
    image_dir: str
    thread_ids: dict

    # ---- 各 Agent 独立消息链（存 state，用 add_messages reducer） ----
    # 模型选择 Agent
    model_eval_system_prompt: str
    model_eval_messages: Annotated[Sequence[BaseMessage], add_messages]

    # 权重分配 Agent
    weight_alloc_system_prompt: str
    weight_alloc_messages: Annotated[Sequence[BaseMessage], add_messages]

    # ---- 反思 Agent
    reflection_system_prompt: str
    reflection_messages: Annotated[Sequence[BaseMessage], add_messages]

    # ---- 多域RAG检索结果 ----
    # 每个条目: {similarity, sequence_values}
    rag_results: list[dict]
    rag_summary_text: str

    # ---- 最优轮次记录（存放 score 最高时的各阶段报告） ----
    best_situation: dict


# ============================================================
# 辅助函数
# ============================================================

def get_next_round(state: ForecastAgentState) -> int:
    """从 forecast_history 获取下一轮次编号。

    Args:
        state: 当前 ForecastAgentState。

    Returns:
        下一轮次编号。若历史为空则返回 1。
    """
    history = state.get("forecast_history") or []
    if not history:
        logger("get_next_round: forecast_history 为空，下一轮次 = 1")
        return 1

    max_round = max(record.get("round_num", 0) for record in history)
    next_round = max_round + 1
    logger(
        f"get_next_round: 历史最大轮次 = {max_round}，下一轮次 = {next_round}"
    )
    return next_round


def create_timestamp() -> str:
    """生成 ISO 格式的当前时间戳。

    Returns:
        ISO 8601 格式的时间戳字符串，包含微秒。
    """
    ts = datetime.now().isoformat()
    logger(f"create_timestamp: 生成时间戳 = {ts}")
    return ts


def build_forecast_record(
    state: ForecastAgentState,
    round_num: Optional[int] = None,
    timestamp: Optional[str] = None,
    selected_models: Optional[list[str]] = None,
    model_eval_results: Optional[dict] = None,
    model_selection_report: Optional[str | dict] = None,
    weight_allocation_report: Optional[dict] = None,
    individual_predictions: Optional[dict[str, list[float]]] = None,
    ensemble_prediction: Optional[list[float]] = None,
) -> ForecastRoundRecord:
    """构建 ForecastRoundRecord 字典。

    未显式传入的参数会优先从 state 中读取对应的 current_* 字段。

    Args:
        state: 当前 ForecastAgentState。
        round_num: 轮次编号，默认为从 history 推算的下一轮。
        timestamp: ISO 时间戳，默认实时生成。
        selected_models: 选中模型列表，默认取 state.current_selected_models。
        model_eval_results: 模型评估结果，默认从 state.current_model_selection_report 中各条目提取 MAE/MSE/MAPE。
        model_selection_report: 模型选择报告，默认取 state.current_model_selection_report。
        weight_allocation_report: 权重分配报告，默认取 state.current_weight_alloc_report。
        individual_predictions: 单模型预测，默认取 state.current_weight_alloc_report 中各模型条目。
        ensemble_prediction: 集成预测，默认取 state.current_weight_alloc_report["ensemble"]["prediction"]。

    Returns:
        填充完成的 ForecastRoundRecord 字典。
    """
    if round_num is None:
        round_num = get_next_round(state)
    if timestamp is None:
        timestamp = create_timestamp()

    record: ForecastRoundRecord = {
        "round_num": round_num,
        "timestamp": timestamp,
        "selected_models": selected_models,
        "model_eval_results": model_eval_results,
        "model_selection_report": model_selection_report,
        "weight_allocation_report": weight_allocation_report,
        "individual_predictions": individual_predictions,
        "ensemble_prediction": ensemble_prediction,
    }

    logger(
        f"build_forecast_record: 构建第 {round_num} 轮预测记录，选中模型数={len(record['selected_models'])}，集成预测长度={len(record['ensemble_prediction'])}"
    )
    return record


def build_score_record(
    state: ForecastAgentState,
    round_num: Optional[int] = None,
    timestamp: Optional[str] = None,
    trend_classification: Optional[str] = None,
    trend_score: Optional[int] = None,
    trend_reason: Optional[str] = None,
    periodicity_classification: Optional[str] = None,
    periodicity_score: Optional[int] = None,
    periodicity_reason: Optional[str] = None,
    dynamic_classification: Optional[str] = None,
    dynamic_score: Optional[int] = None,
    dynamic_reason: Optional[str] = None,
    overall_score: Optional[float] = None,
    passed: Optional[bool] = None,
) -> ScoreRoundRecord:
    """构建 ScoreRoundRecord 字典。


    Args:
        state: 当前 ForecastAgentState。
        round_num: 轮次编号，默认从 history 推算。
        timestamp: ISO 时间戳，默认实时生成。
        trend_classification: 趋势评级。
        trend_score: 趋势得分。
        trend_reason: 趋势评级理由。
        periodicity_classification: 周期性评级。
        periodicity_score: 周期性得分。
        periodicity_reason: 周期性评级理由。
        dynamic_classification: 动态特性评级。
        dynamic_score: 动态特性得分。
        dynamic_reason: 动态特性评级理由。
        overall_score: 综合得分。
        passed: 是否通过。

    Returns:
        填充完成的 ScoreRoundRecord 字典。
    """
    if round_num is None:
        round_num = get_next_round(state)
    if timestamp is None:
        timestamp = create_timestamp()

    cls: dict = state.get("current_score_classification") 

    record: ScoreRoundRecord = {
        "round_num": round_num,
        "timestamp": timestamp,
        "trend_classification": trend_classification,
        "trend_score": trend_score,
        "trend_reason": trend_reason,
        "periodicity_classification": periodicity_classification,
        "periodicity_score": periodicity_score,
        "periodicity_reason": periodicity_reason,
        "dynamic_classification": dynamic_classification,
        "dynamic_score": dynamic_score,
        "dynamic_reason": dynamic_reason,
        "overall_score": overall_score,
        "passed": passed
    }

    logger(
        f"build_score_record: 构建第 {round_num} 轮评分记录"
    )
    return record


def build_reflect_record(
    state: ForecastAgentState,
    round_num: Optional[int] = None,
    timestamp: Optional[str] = None,
    prev_eval_result: Optional[dict] = None,
    suggestion_type: Optional[str] = None,
    specific_suggestion: Optional[str] = None,
    fallback_direction: Optional[str] = None,
) -> ReflectRoundRecord:
    """构建 ReflectRoundRecord 字典。

    Args:
        state: 当前 ForecastAgentState。
        round_num: 轮次编号，默认从 history 推算。
        timestamp: ISO 时间戳，默认实时生成。
        prev_eval_result: 上一轮评估结果。
        suggestion_type: 建议类型。
        specific_suggestion: 具体建议。
        fallback_direction: 回退方向。

    Returns:
        填充完成的 ReflectRoundRecord 字典。
    """
    refl: dict = state.get("current_reflection") 

    record: ReflectRoundRecord = {
        "round_num": round_num,
        "timestamp": timestamp,
        "prev_eval_result": prev_eval_result,
        "suggestion_type": suggestion_type,
        "specific_suggestion": specific_suggestion,
        "fallback_direction": fallback_direction
    }

    logger(
        f"build_reflect_record: 构建第 {round_num} 轮反思记录"
    )
    return record


def get_model_from_cache(
    state: ForecastAgentState,
    model_name: str,
) -> Optional[dict]:
    """从 model_results_cache 中查询指定模型的结果。

    Args:
        state: 当前 ForecastAgentState。
        model_name: 要查询的模型名称。

    Returns:
        若命中则返回包含 eval_results 和 predictions 的字典；否则返回 None。
    """
    cache: dict = state.get("model_results_cache") or {}
    result = cache.get(model_name)
    if result is not None:
        logger(f"get_model_from_cache: 命中缓存，模型={model_name}")
    else:
        logger(f"get_model_from_cache: 未命中缓存，模型={model_name}")
    return result


def add_model_to_cache(
    state: ForecastAgentState,
    model_name: str,
    MAE: float | None = None,
    MSE: float | None = None,
    MAPE: float | None = None,
    prediction: list[float] | None = None,
    selected_reason: str | None = None,
    is_selected_finally: bool | None = None
) -> dict:
    """将模型结果写入/更新到 model_results_cache（新条目结构）。

    新条目结构（用户要求）：
        {"MAE", "MSE", "MAPE", "prediction", "selected_reason", "is_selected_finally"}

    此函数返回单键 dict：{model_name: entry}，
    调用方赋值给 state.model_results_cache 后由 reduce_model_cache 合并。

    Args:
        state: 当前 ForecastAgentState（用于读取已有条目做增量更新）。
        model_name: 模型名称（作为 cache key）。
        MAE / MSE / MAPE: （显式）新格式评估指标。如提供则优先使用。
        prediction: （显式）新格式 96 步预测列表。如提供则优先使用。
        selected_reason: LLM 选择理由。
        is_selected_finally: 是否最终入选 Top-3。
        horizon: 最终预测步长，默认 96。

    Returns:
        包含该模型新条目的单键 dict，可直接作为 state 更新值。
    """
    existing_cache: dict = state.get("model_results_cache") or {}
    old_entry = existing_cache.get(model_name) or {}

    # --- 新格式条目（6 字段） ---
    cache_entry = {
        "MAE": MAE,
        "MSE": MSE,
        "MAPE": MAPE,
        "prediction": list(prediction) if isinstance(prediction, (list, tuple)) else prediction,
        "selected_reason": selected_reason,
        "is_selected_finally": bool(is_selected_finally)
    }

    logger(f"add_model_to_cache: 模型={model_name} MAE={MAE} MSE={MSE} MAPE={MAPE} prediction_len={len(cache_entry['prediction'])} is_final={cache_entry['is_selected_finally']}")
    return {model_name: cache_entry}


def ensure_model_entry(
    state: ForecastAgentState,
    model_name: str,
) -> dict:
    """获取或初始化 state.model_results_cache 中的单个模型条目。
    对不存在或字段缺失的条目补齐 6 个标准字段为 None/False。

    Returns:
        条目字典（副本，修改后需用 add_model_to_cache 写回）。
    """
    cache: dict = state.get("model_results_cache") or {}
    entry = cache.get(model_name)
    if not isinstance(entry, dict):
        entry = {}
    entry = dict(entry)  # copy

    # 补齐 6 标准字段（缺失 → None）
    for key in ["MAE", "MSE", "MAPE", "prediction", "selected_reason"]:
        if key not in entry:
            entry[key] = None
    if "is_selected_finally" not in entry:
        entry["is_selected_finally"] = False
    return entry


def classification_to_score(classification: str) -> int:
    """将分类等级（A/B/C/D）映射为整数分数。

    映射规则：
        - A: 100 分
        - B: 80 分
        - C: 50 分
        - D 或其他: 0 分

    Args:
        classification: 分类等级字符串，大小写不敏感。

    Returns:
        对应的整数分数。
    """
    mapping = {
        "A": 100,
        "B": 80,
        "C": 50,
        "D": 0,
    }
    key = (classification or "").strip().upper()
    score = mapping.get(key, 0)
    logger(
        f"classification_to_score: 分类 '{classification}' -> 分数 {score}"
    )
    return score


def calculate_overall_score(
    trend_cls: str,
    per_cls: str,
    dyn_cls: str,
) -> tuple[float, dict]:
    """根据三个维度的分类计算综合加权得分及各维得分明细。

    权重：
        - 趋势（trend）: 0.4
        - 周期性（periodicity）: 0.3
        - 动态特性（dynamic）: 0.3

    Args:
        trend_cls: 趋势维度分类（A/B/C/D）。
        per_cls: 周期性维度分类（A/B/C/D）。
        dyn_cls: 动态特性维度分类（A/B/C/D）。

    Returns:
        tuple:
            - overall_score: 综合加权得分（0.0 - 100.0）。
            - breakdown: 包含各维度分类和得分的明细字典。
    """
    t_score = classification_to_score(trend_cls)
    p_score = classification_to_score(per_cls)
    d_score = classification_to_score(dyn_cls)

    overall = t_score * 0.4 + p_score * 0.3 + d_score * 0.3

    breakdown = {
        "trend": {
            "classification": trend_cls,
            "score": t_score,
            "weight": 0.4,
        },
        "periodicity": {
            "classification": per_cls,
            "score": p_score,
            "weight": 0.3,
        },
        "dynamic": {
            "classification": dyn_cls,
            "score": d_score,
            "weight": 0.3,
        },
        "overall": overall,
    }

    logger(
        f"calculate_overall_score: 趋势={trend_cls}({t_score})*0.4 + 周期={per_cls}({p_score})*0.3 + 动态={dyn_cls}({d_score})*0.3 = {overall:.2f}"
    )
    return overall, breakdown


def should_pass(score: float) -> bool:
    """判断综合得分是否达到通过门槛。

    通过阈值：>= 80 分。

    Args:
        score: 综合得分。

    Returns:
        达到门槛返回 True，否则返回 False。
    """
    result = score >= 80.0
    logger(f"should_pass: 得分={score:.2f}，门槛=80，结果={result}")
    return result
