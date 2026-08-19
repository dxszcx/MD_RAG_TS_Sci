from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage, AnyMessage
from langgraph.graph.message import add_messages

from time_series_agent.utils.logger import logger
from time_series_agent.config.configs import Public_Config,get_llm_instance

from time_series_agent.utils.state_manager import (
    create_timestamp,
    classification_to_score,
    calculate_overall_score,
)

from time_series_agent.utils.print_messege import print_messages

WEIGHT_SYSTEM_PROMPT = """
你是时序预测可靠性评估专家。

你的任务：综合当前可获得的信息，形成对当前预测的目标变量序列"未来可能如何演化"的模式层面认知，然后依据这种未来模式认知，对每个候选模型当前轮次独立预测结果的可靠性进行三维度结构化评估。你给出的评估结果将影响每个候选模型的权重分配，每个候选模型的独立预测结果会进行加权求和得到集成预测结果，作为本次预测结果。

【重要规则】
1.请严格按照给定的JSON结构输出，classification字段只能是A/B/C/D。
2.reason字段必须详细说明你的判断依据。

【评估维度说明】

维度1 趋势延续性 (Trend Consistency):
- A = 完全一致 - 当前预测的趋势演化与历史模式及RAG相似案例所体现的未来趋势演化高度一致
- B = 基本一致 - 当前预测整体趋势合理，与未来模式基本一致，但存在轻微的方向、斜率或局部变化差异
- C = 存在局部异常 - 当前预测整体趋势仍具有一定合理性，但存在明显的局部趋势异常或与未来模式存在较明显偏差
- D = 明显违背未来模式 - 当前预测的主要趋势方向或整体趋势演化明显违背历史及相似案例所提供的未来模式证据

维度2 周期一致性 (Periodicity Preservation):
- A = 周期完全保持 - 当前预测的周期结构与历史及相似案例中的未来周期演化高度一致
- B = 周期基本保持 - 当前预测基本保持合理的周期结构，仅存在轻微的周期长度、相位或振幅偏差
- C = 周期明显减弱或变形 - 当前预测仍存在一定周期结构，但周期明显减弱、变形或与未来模式存在较明显差异
- D = 周期消失或混乱 - 当前预测中的周期结构明显消失、错乱，或严重违背历史及相似案例中的周期演化模式

维度3 动态波动一致性 (Dynamic Consistency):
- A = 波动高度一致 - 当前预测的波动幅度、峰谷结构和波动节奏与未来模式高度一致
- B = 波动略有差异 - 当前预测整体波动模式合理，仅存在轻微的波动强弱或局部峰谷差异
- C = 波动明显偏弱或偏强 - 当前预测仍具有一定合理的波动节奏，但波动幅度明显偏弱或偏强
- D = 波动严重失真 - 当前预测的波动幅度、峰谷结构或波动节奏严重偏离未来模式


【输出格式要求】
必须严格输出以下JSON结构，不要输出任何额外文字：

```json
{
    "实际模型名1": {
        "trend_consistency": {
            "classification": "A",
            "reason": "原因说明文本"
        },
        "periodicity_preservation": {
            "classification": "A",
            "reason": "原因说明文本"
        },
        "dynamic_consistency": {
            "classification": "A",
            "reason": "原因说明文本"
        }
    },
    "实际模型名2": {
        "trend_consistency": {
            "classification": "B",
            "reason": "原因说明文本"
        },
        "periodicity_preservation": {
            "classification": "B",
            "reason": "原因说明文本"
        },
        "dynamic_consistency": {
            "classification": "B",
            "reason": "原因说明文本"
        }
    }
}
```
注意：键名必须使用实际模型名称，不要使用占位符！
评估要求：
- 必须基于提供的信息进行评价
- 理由要具体、有说服力
- 不同模型在各维度上的评级可以相同
"""


# ============================================================
# 消息链管理工具（参考 mytest.py）
# ============================================================
def messages_to_tuples(messages: List[AnyMessage]) -> List[tuple]:
    """将消息对象列表转换为元组列表"""
    result = []
    for m in messages:
        if isinstance(m, SystemMessage):
            result.append(("system", m.content))
        elif isinstance(m, HumanMessage):
            result.append(("human", m.content))
        elif isinstance(m, AIMessage):
            result.append(("assistant", m.content))
    return result

def _calculate_subjective_reliability_from_dimensions(
    model_dimension_results: dict[str, dict[str, dict[str, str]]]
) -> dict[str, float]:
    """
    根据每个模型的三维度评级计算主观可靠性（0~1之间）。

    计算流程（与 result_eval_agent 一致）：
    1. 三个维度分别通过 classification_to_score 映射为分数（A→100, B→80, C→50, D→0）
    2. 通过 calculate_overall_score 计算综合得分（trend*0.4 + periodicity*0.3 + dynamic*0.3）
    3. 综合得分除以100映射到0~1区间

    Args:
        model_dimension_results: {模型名: {"trend_consistency": {"classification": "A", "reason": "..."},
                                           "periodicity_preservation": {...},
                                           "dynamic_consistency": {...}}}

    Returns:
        {模型名: 主观可靠性分数 (0~1)}
    """
    reliability: dict[str, float] = {}
    for model_name, dims in model_dimension_results.items():
        trend_cls = dims["trend_consistency"]["classification"]
        period_cls = dims["periodicity_preservation"]["classification"]
        dyn_cls = dims["dynamic_consistency"]["classification"]

        overall_score, _ = calculate_overall_score(trend_cls, period_cls, dyn_cls)
        reliability[model_name] = round(overall_score / 100.0, 6)
    logger(f"主观可靠性计算完成: {reliability}")
    return reliability

def _calculate_objective_reliability(
    model_eval_results: dict[str, dict[str, float]]
) -> dict[str, float]:
    """
    计算客观可靠性
    
    公式：
    - 对每个指标（MAE, MSE, MAPE）进行相对归一化：
      score_i = (max_value - value_i) / (max_value - min_value + epsilon)
    - 加权求和：客观可靠性 = 0.3*MAE_score + 0.5*MSE_score + 0.2*MAPE_score
    
    Args:
        model_eval_results: {模型名: {"MAE": float, "MSE": float, "MAPE": float}}
    
    Returns:
        {模型名: 客观可靠性分数 (0~1)}
    """
    if not model_eval_results:
        return {}
    
    models = list(model_eval_results.keys())
    if len(models) == 0:
        return {}
    
    # 提取各指标值
    mae_values = []
    mse_values = []
    mape_values = []
    
    for model in models:
        metrics = model_eval_results[model]
        mae_values.append(metrics["MAE"])
        mse_values.append(metrics["MSE"])
        mape_values.append(metrics["MAPE"])
    
    # 防止除零
    epsilon = 1e-10
    
    # 相对归一化
    def normalize(values):
        max_v = max(values)
        min_v = min(values)
        if max_v - min_v < epsilon:
            return [1.0 for _ in values]  # 所有值相同，全给1分
        return [(max_v - v) / (max_v - min_v + epsilon) for v in values]
    
    mae_scores = normalize(mae_values)
    mse_scores = normalize(mse_values)
    mape_scores = normalize(mape_values)
    
    # 加权求和
    objective_reliability = {}
    for i, model in enumerate(models):
        score = (
            0.3 * mae_scores[i] +
            0.5 * mse_scores[i] +
            0.2 * mape_scores[i]
        )
        objective_reliability[model] = round(score, 6)
    
    logger(f"客观可靠性计算完成: {objective_reliability}")
    return objective_reliability

class WeightAllocAgent:
    """
    多变量时序预测权重分配专家Agent
    多轮记忆：直接LLM调用（无agent），消息链存 state（weight_alloc_system_prompt + weight_alloc_messages）
    """

    def __init__(self):
        # 全局统一 LLM 创建：直接调用，不传参
        self.llm = get_llm_instance()
        logger("WeightAllocAgent 初始化完成（直接LLM调用，消息链存state）")

    def _extract_json(self, text: str) -> Optional[str]:
        """从 LLM 响应中提取 JSON 字符串，处理各种边界情况"""
        import re

        # 尝试直接作为 JSON 解析
        text = text.strip()
        if text.startswith('{') and text.endswith('}'):
            return text

        # 尝试提取 ```json ... ``` 代码块
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 尝试提取第一个 { 到最后一个 } 之间的内容
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        if first_brace >= 0 and last_brace > first_brace:
            return text[first_brace:last_brace + 1]

        return None

    @staticmethod
    def _build_selected_models_structured_text(selection_report: dict[str, Any]) -> str:
        """从 current_model_selection_report 中筛选 is_selected_finally=True 的条目，
        生成包含 模型名、prediction 的结构化文本（仅预测结果，不含性能评估和选择理由）。

        Args:
            selection_report: current_model_selection_report 字典，
                          结构为 {模型名: {prediction, is_selected_finally, ...}}

        Returns:
            格式化后的结构化文本字符串。
        """
        lines: List[str] = []
        for model_name, entry in selection_report.items():
            if not isinstance(entry, dict):
                continue
            is_selected = entry["is_selected_finally"]
            if not is_selected:
                continue

            prediction = entry["prediction"]
            # ★★★ 修改：完整输出所有预测值，不截断 ★★★
            if isinstance(prediction, (list, tuple, np.ndarray)):
                pred_list = list(prediction)
                pred_len = len(pred_list)
                if pred_len == 0:
                    pred_preview = "[]"
                else:
                    pred_preview = json.dumps(
                        [round(float(x), 6) for x in pred_list],
                        ensure_ascii=False,
                    )
            else:
                pred_preview = str(prediction)

            lines.append(f"【模型：{model_name}】")
            lines.append(f"  - Prediction: {pred_preview}")
            lines.append("")

        if not lines:
            return "（模型选择报告中没有标记为 is_selected_finally=True 的条目）"

        return "\n".join(lines).rstrip()    

    def allocate_weights_and_forecast(self, state_dict: dict[str, Any]) -> dict[str, Any]:

        current_model_selection_report = state_dict["current_model_selection_report"]

        final_3_models: List[str] = [
            m for m, entry in current_model_selection_report.items()
            if entry["is_selected_finally"]
        ]
        if len(final_3_models) < 1:
            raise ValueError("State中没有选中的模型，无法进行权重分配")

        current_model_eval_results: dict[str, Any] = {
            m: {"MAE": entry["MAE"], "MSE": entry["MSE"], "MAPE": entry["MAPE"]}
            for m, entry in current_model_selection_report.items()
        }

        dataset_desc = Public_Config["dataset_description"]
        task_desc = Public_Config["task_description"]

        current_round = state_dict["current_round"]
        current_reflection = state_dict.get("current_reflection") or None

        individual_predictions: dict[str, List[float]] = {
            m: entry["prediction"]
            for m, entry in current_model_selection_report.items()
        }
        rag_summary_text = state_dict["rag_summary_text"] 

        analysis_summary = (
            state_dict["history_target_analysis"]["history_target_analysis_summary"]
        )
        # ★ 从 current_model_selection_report 中筛选 is_selected_finally=True 的条目，生成结构化文本
        #   用于两轮提示词中的"候选模型预测/评估/选择理由"模块
        selected_models_structured_text = self._build_selected_models_structured_text(
            current_model_selection_report
        )

        # ============================================================
        # 消息链管理
        # ============================================================
        saved_system_prompt = state_dict.get("weight_alloc_system_prompt") or ""
        if saved_system_prompt:
            logger("系统消息已存在，无需构建")
        else:
            logger("系统消息不存在，需要构建")
        saved_messages = list(state_dict.get("weight_alloc_messages") or [])
        is_first_run = (saved_system_prompt is None) or (len(saved_messages) == 0)

        # ---- 构建不变部分的系统消息（第一次调用时） ----
        if is_first_run:
                       # 系统消息 = RAG检索结果 + 角色说明 + 预测任务描述 + 数据集描述
            #          + 输出格式要求 + 历史数据分析报告
            system_prompt_str = f"""
{WEIGHT_SYSTEM_PROMPT.strip()}

# 数据集描述
{dataset_desc}

# 预测任务描述
{task_desc}

# 历史数据的目标变量序列分析报告
{analysis_summary}

# 相似未来序列检索结果
相似度表示检索序列与目标序列的匹配程度，相似度越高，参考价值越大。
{rag_summary_text}

"""
            # 第一轮用户消息
            # 当前候选模型各自的独立预测结果
            user_content = f"""
# 当前候选模型的独立预测结果
{selected_models_structured_text}

根据上述所有信息，对每个模型的当前预测结果进行可靠性评级（A/B/C/D）。
"""
        else:
            # 后续轮次：用保存的 system_prompt
            system_prompt_str = saved_system_prompt 

            # 从 saved_messages 中移除系统消息（防止重复），只保留 Human + AI
            history_only = [m for m in saved_messages if not isinstance(m, SystemMessage)]

           
            suggestion_type = current_reflection["suggestion_type"]
            specific_suggestion = current_reflection["specific_suggestion"]
            
            # 后续轮次用户消息 = 反思建议 + 提示
            user_content = f"""
# 反思建议（来自上一轮评估）
建议类型：{suggestion_type}
具体建议：{specific_suggestion}

# 当前候选模型的预测结果
{selected_models_structured_text}

根据上述所有信息和反思建议，对每个模型的当前预测结果进行可靠性评级（A/B/C/D）。
"""
            # 更新 saved_messages 为仅包含历史对话（无system）
            saved_messages = history_only

        user_msg = HumanMessage(content=user_content)

        # ---- 构建传递消息并调用 LLM ----
        messages = [
            ("system", system_prompt_str),
        ] + messages_to_tuples(list(saved_messages)) + [
            ("human", user_msg.content),
        ]

        logger(f"[权重分配LLM调用] 历史消息数={len(saved_messages)}, 传递消息数={len(messages)}")

        model_dimension_results: dict[str, dict[str, dict[str, str]]] = {}
        weights: dict[str, float] = {}
        ai_message_content: Optional[str] = None

        try:
            time.sleep(1)
            try:
                logger(f"当前轮次权值分配传递消息：{messages}")
                response = self.llm.invoke(messages)
                logger(f"当前轮次权值分配LLM回复：{response}")
                if hasattr(response, "content"):
                    ai_message_content = response.content
                else:
                    ai_message_content = str(response)
            except Exception as llm_e:
                print(f"[错误-llm.invoke失败] 错误类型: {type(llm_e).__name__}，详细信息: {llm_e}")
                raise RuntimeError(f"llm.invoke失败: {llm_e}") from llm_e

            time.sleep(1)

            if ai_message_content is None or not ai_message_content:
                raise ValueError("LLM返回空响应")

            response_content = ai_message_content.strip()

            # 从 LLM 响应中提取 JSON（处理 markdown 代码块、前后多余文本等）
            json_str = self._extract_json(response_content)
            if not json_str:
                logger.error(f"LLM返回内容无法提取JSON: {repr(response_content[:500])}")
                raise ValueError(f"LLM返回内容中未找到有效JSON，内容长度={len(response_content)}")

            parsed = json.loads(json_str)

            # 解析每个模型的三维度评级
            required_dims = [
                "trend_consistency",
                "periodicity_preservation",
                "dynamic_consistency",
            ]
            for m in final_3_models:
                model_info = parsed[m]
                if not isinstance(model_info, dict):
                    print(f"[错误-LLM评级缺失] 错误类型: KeyError，详细信息: LLM返回JSON中缺少模型{m}的评级信息")
                    raise KeyError(f"LLM返回JSON中缺少模型{m}的评级信息")

                dim_results: dict[str, dict[str, str]] = {}
                for dim_key in required_dims:
                    dim_data = model_info[dim_key]
                    if not isinstance(dim_data, dict):
                        raise ValueError(f"模型{m}缺少维度{dim_key}的评估结果")
                    cls = str(dim_data["classification"]).strip().upper()
                    if cls not in ("A", "B", "C", "D"):
                        raise ValueError(
                            f"模型{m}的{dim_key}.classification必须是A/B/C/D，当前值: {cls}"
                        )
                    reason = str(dim_data["reason"])
                    if not reason:
                        raise KeyError(f"模型{m}的{dim_key}缺少reason字段")
                    dim_results[dim_key] = {
                        "classification": cls,
                        "reason": reason,
                    }
                model_dimension_results[m] = dim_results
                logger(f"模型{m}的三维度评级：{dim_results}")
            # 三维度评级 → 主观可靠性（0~1）
            subjective_reliability: dict[str, float] = _calculate_subjective_reliability_from_dimensions(
                model_dimension_results
            )
            logger(f"主观可靠性：{subjective_reliability}")

            # 计算客观可靠性（基于验证集MAE/MSE/MAPE）
            objective_reliability: dict[str, float] = _calculate_objective_reliability(
                current_model_eval_results
            )
            logger(f"客观可靠性：{objective_reliability}")

            # 双重可靠性融合：综合可靠性 = 客观可靠性 × 主观可靠性
            combined_reliability: dict[str, float] = {}
            for m in final_3_models:
                obj = objective_reliability[m]
                sub = subjective_reliability[m]
                combined_reliability[m] = round(obj * sub, 6)

            # 归一化得到最终集成权重
            total_combined = sum(combined_reliability.values())
            if total_combined < 1e-10:
                print(f"[错误-综合可靠性全为零] 错误类型: ValueError，详细信息: 所有模型的综合可靠性之和为0")
                raise ValueError("所有模型的综合可靠性之和为0，无法归一化")
            weights = {
                m: round(combined_reliability[m] / total_combined, 6)
                for m in final_3_models
            }
            logger(f"最终权重分配：{weights}")
        except (KeyError, ValueError, RuntimeError):
            raise
        except Exception as e:
            print(f"[错误-LLM权重分配] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise RuntimeError(f"LLM权重分配失败: {e}") from e

        # ---- 正确使用 add_messages 追加 user_msg + ai_message ----
        ai_msg = AIMessage(content=ai_message_content)
        new_messages = add_messages(
            list(saved_messages),
            [user_msg, ai_msg],
        )
        logger(f"[权重分配消息链] 原消息数={len(saved_messages)}, 新消息数={len(new_messages)}")

        # ---- 生成集成预测（不变） ----
        horizon = Public_Config["horizon"]
        ensemble = np.zeros(horizon, dtype=float)
        for m in final_3_models:
            w = weights[m]
            pred_arr = np.asarray(individual_predictions[m], dtype=float)
            if len(pred_arr) < horizon:
                raise ValueError(f"模型{m}的预测序列长度不足{horizon}步")
            ensemble += w * pred_arr[:horizon]
        ensemble_list = ensemble.tolist()

        weight_alloc_report = {}
        for m in final_3_models:
            weight_alloc_report[m] = {
                "prediction": individual_predictions[m],
                "three_dim_eval": model_dimension_results[m],
                "subjective_reliability": subjective_reliability[m],
                "objective_reliability": objective_reliability[m],
                "weight": weights[m],
            }

        weight_alloc_report["ensemble"] = {
            "prediction": ensemble_list,
            "three_dim_eval": None,
            "subjective_reliability": None,
            "objective_reliability": None,
            "weight": None,
        }

        return {
            "current_weight_alloc_report": weight_alloc_report,
            "round_num": current_round,
            "timestamp": create_timestamp(),
            "weight_alloc_system_prompt": system_prompt_str,
            "weight_alloc_messages": new_messages,
        }
