from __future__ import annotations
import json
import time
from typing import  List, Dict, Optional, Any
from typing_extensions import TypedDict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage, AnyMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from time_series_agent.config.configs import Public_Config,get_llm_instance,ModelEvalAgent_Config
from time_series_agent.utils.logger import logger

from time_series_agent.utils.model_library import (
    MODEL_FUNCTIONS,
    get_model_function
)
from time_series_agent.utils.evaluation_utils import (
    evaluate_forecast,
    split_train_test,
    calculate_metrics_multi_model,
    select_best_models,
)
from time_series_agent.utils.state_manager import (
    get_model_from_cache,
    add_model_to_cache,
    ensure_model_entry,
    build_forecast_record,
    create_timestamp,
    get_next_round,
)
from time_series_agent.utils.print_messege import print_messages
MODEL_SELECTION_SYSTEM_PROMPT = f"""
你是专业的时间序列预测模型选择专家。

你的任务：
1. 根据提供的完整信息，从可选模型列表中选择最合适的{ModelEvalAgent_Config['n_candidates']}个用于预测该类型时间序列的模型。
2. 给出每个模型的选择理由。

约束：
- 只能选择可选模型列表中提供的模型，即使建议和分析推荐，也绝对不能选择不在列表的模型。
- 必须严格选择{ModelEvalAgent_Config['n_candidates']}个模型。
- 每个模型必须包含：model（模型名）和reason（选择理由）。

输出要求：
你必须严格按照以下固定JSON格式输出：
{{
  "selected_models": [
    {{"model": "模型名1", "reason": "选择理由1"}},
    {{"model": "模型名2", "reason": "选择理由2"}},
    ...
  ]
}}

请直接输出JSON，不要添加其他解释性文字。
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


class ModelEvalAgent:
    """
    模型选择与评估专家Agent
    职责：1.根据分析报告选5个模型 2.8:2划分评估 3.选MSE最小的3个 4.生成模型选择评估报告
    多轮记忆：直接LLM调用（无agent），消息链存 state（model_eval_system_prompt + model_eval_messages）
    """

    VALID_MODEL_NAMES = list(MODEL_FUNCTIONS.keys())

    def __init__(self):
        # 全局统一 LLM 创建：直接调用，不传参
        self.llm = get_llm_instance()
        self.n_candidates = ModelEvalAgent_Config['n_candidates']
        self.k_final = ModelEvalAgent_Config['k_final']

        logger("ModelEvalAgent 初始化完成（直接LLM调用，消息链存state）")

    def _parse_model_selection_json(self, raw_content: str) -> Optional[dict[str, Any]]:
        content = raw_content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        try:
            return json.loads(content)
        except Exception as e:
            print(f"[错误-解析模型选择JSON] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise ValueError(f"解析模型选择JSON失败: {e}") from e

   

    def _validate_and_fallback_candidates(
        self,
        selected_output: Any,
        available_models: List[str],
    ) -> List[str]:
        candidates: List[str] = []
        if isinstance(selected_output, dict):
            items = selected_output["selected_models"]
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        m = item["model"]
                        if m and isinstance(m, str):
                            candidates.append(m)

        valid_pool = [m for m in available_models if m in self.VALID_MODEL_NAMES]
        if not valid_pool:
            raise ValueError("候选模型列表中没有有效模型")

        normalized: List[str] = []
        for name in candidates:
            if name in self.VALID_MODEL_NAMES:
                normalized.append(name)
            else:
                print(f"[错误-无效模型名] 错误类型: ValueError，详细信息: 候选模型 {name} 不在 MODEL_FUNCTIONS 中")
                raise ValueError(f"候选模型验证失败: 候选模型 {name} 不在 MODEL_FUNCTIONS 中")

        if len(normalized) < self.n_candidates:
            print(f"[错误-候选数不足] 错误类型: ValueError，详细信息: 候选模型数量不足，期望{self.n_candidates}个，实际{len(normalized)}个")
            raise ValueError(f"候选模型验证失败: 候选模型数量不足，期望{self.n_candidates}个，实际{len(normalized)}个")

        if len(normalized) > self.n_candidates:
            normalized = normalized[: self.n_candidates]

        logger(f"最终候选模型列表 ({len(normalized)}个): {normalized}")
        return normalized

    

    def _invoke_llm_for_selection(
        self,
        system_prompt: str,
        history_messages: List[BaseMessage],
        user_msg: HumanMessage,
        available_models: List[str],
    ) -> dict[str, Any]:
        """
        模型选择LLM调用（直接llm.invoke）
        消息链格式参考 mytest.py：tuple list
        """
        # 构建传递消息：system + history(tuples) + human
        messages = [
            ("system", system_prompt),
        ] + messages_to_tuples(history_messages) + [
            ("human", user_msg.content),
        ]

        logger(f"[模型选择LLM调用] 历史消息数={len(history_messages)}, 传递消息数={len(messages)}")
        logger(f"向模型选择LLM传递消息: {messages}")
        
        try:
            response = self.llm.invoke(messages)
            logger(f"模型选择LLM返回:{response}")
        except Exception as e:
            logger(
                f"[错误-模型选择LLM调用失败] 错误类型: {type(e).__name__}，详细信息: {e}。\n"
                f"请检查LLM连接、消息链顺序和API配置。"
            )
            raise 

        ai_content = response.content if hasattr(response, "content") else str(response)
        
        try:
            selected_output = self._parse_model_selection_json(ai_content)
            logger(f"模型选择结果解析后: {selected_output}")
        except Exception as e:
            print(
                f"[错误-模型选择结果JSON解析失败] 错误类型: {type(e).__name__}，详细信息: {e}\n"
            )
            raise

        if selected_output is None:
            print(
                "[错误-模型选择结果解析后为None] 错误类型: ValueError，\n"
            )
            raise RuntimeError("模型选择失败: 解析后结果为None")

        logger(f"模型选择LLM调用成功（直接LLM.invoke路径），响应长度={len(str(ai_content))}")
        return {"output": selected_output, "ai_message": AIMessage(content=ai_content)}
        
    def run_model_selection_and_evaluation(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        analysis_report = state_dict["history_analysis_report"]
        available_models = ModelEvalAgent_Config["available_models"]
        dataset_desc = Public_Config["dataset_description"]
        task_desc = Public_Config["task_description"]
        cleaned_history = state_dict["cleaned_history"]
        current_reflection = state_dict.get("current_reflection")
        current_round = state_dict["current_round"]
        target_col = Public_Config["target_column"]
        future_horizon = Public_Config["horizon"]
        logger(f"模型评估数据准备完成")

        # ============================================================
        # 消息链管理（从 state 读取，参考 mytest.py 模式）
        # ============================================================
        # 不变部分：系统消息（system_prompt_str）
        # 可变部分：消息列表（history_messages，不含系统消息）
        saved_system_prompt = state_dict.get("model_eval_system_prompt", None)
        saved_messages = list(state_dict.get("model_eval_messages")or []) 
        is_first_run = (saved_system_prompt is None) or (len(saved_messages) == 0)

        # ---- 构建不变部分的系统消息（第一次调用时） ----
        if is_first_run:
            analysis_report_str = (
                json.dumps(analysis_report, ensure_ascii=False, indent=2)
                if isinstance(analysis_report, (dict, list))
                else str(analysis_report)
            )
            available_models_str = json.dumps(available_models, ensure_ascii=False, indent=2)

            # 系统消息 = 角色说明 + 历史数据分析报告 + 预测任务描述 + 数据集描述
            #          + 输出格式要求 + 可选模型列表
            system_prompt_str = f"""

{MODEL_SELECTION_SYSTEM_PROMPT.strip()}

# 数据集描述
{dataset_desc}

# 预测任务描述
{task_desc}

# 历史数据分析报告
{analysis_report_str}

# 可选模型列表
{available_models_str}
"""
            # 第一轮用户消息
            user_content = "根据上述所有信息，推荐最合适的预测模型。"
        else:
            # 后续轮次：用保存的 system_prompt
            system_prompt_str = saved_system_prompt 

            # 从 saved_messages 中移除系统消息（防止重复），只保留 Human + AI
            history_only = [m for m in saved_messages if not isinstance(m, SystemMessage)]

            suggestion_type = str(current_reflection["suggestion_type"])
            specific_suggestion = str(current_reflection["specific_suggestion"])


            # 后续轮次用户消息 = 反思建议 + 提示
            user_content = f"""
# 反思建议（来自上一轮评估）
建议类型：{suggestion_type}
具体建议：{specific_suggestion}

根据上述所有消息和反思建议，推荐最合适的预测模型。
"""
            # 更新 saved_messages 为仅包含历史对话（无system）
            saved_messages = history_only

        user_msg = HumanMessage(content=user_content)

        # ---- 调用LLM ----
        invoke_result = self._invoke_llm_for_selection(
            system_prompt=system_prompt_str,
            history_messages=list(saved_messages),
            user_msg=user_msg,
            available_models=available_models,
        )
        selected_output = invoke_result["output"]
        ai_message = invoke_result["ai_message"]

        # ---- 正确使用 add_messages 追加 user_msg + ai_message ----
        new_messages = add_messages(
            list(saved_messages),
            [user_msg, ai_message],
        )

        logger(f"[模型选择消息链] 原消息数={len(saved_messages)}, 新消息数={len(new_messages)}")

        candidate_models = self._validate_and_fallback_candidates(
            selected_output, available_models
        )

        # ============================================================
        # ★★★ 第一步：从 LLM 输出提取 5 个模型的选择理由
        # ============================================================
        if not isinstance(selected_output, dict):
            raise ValueError(f"selected_output 必须是字典，实际类型: {type(selected_output)}")

        items = selected_output["selected_models"]
        if not isinstance(items, list):
            raise ValueError(f"selected_models 必须是列表，实际类型: {type(items)}")

        selection_reasons: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"每个模型项必须是字典，实际类型: {type(item)}")
            m_name = item["model"]
            if not m_name or not isinstance(m_name, str):
                raise ValueError(f"模型名无效: {m_name}")
            m_reason = item["reason"]
            if not m_reason or not isinstance(m_reason, str):
                raise ValueError(f"模型 {m_name} 缺少 reason 字段或不是字符串")
            selection_reasons[m_name] = m_reason

        # 验证所有候选模型都有理由
        for m in candidate_models:
            if m not in selection_reasons:
                raise ValueError(f"候选模型 {m} 在 selection_reasons 中缺失")   
        # ============================================================
        # ★★★ 第二步：初始化/更新 5 个候选的 state 模型条目
        # 条目结构：{MAE, MSE, MAPE, prediction, selected_reason, is_selected_finally}
        # ============================================================
        # 创建一个"虚拟state"用于增量调用 add_model_to_cache
        temp_state_for_cache: dict[str, Any] = dict(state_dict)
        cache_update: dict[str, Any] = {}
        # 1) 初始化条目（缺啥补啥 → None）
        for model_name in candidate_models:
            # 取出或初始化条目（保证 6 字段齐全）
            entry = ensure_model_entry(temp_state_for_cache, model_name)
            # 更新 selected_reason
            entry["selected_reason"] = selection_reasons[model_name]
            # is_selected_finally 先统一设为 False（Top-3 选出后再改回 True）
            entry["is_selected_finally"] = False
            # 写回 cache_update
            cache_update.update(
                add_model_to_cache(
                    temp_state_for_cache,
                    model_name,
                    MAE=entry["MAE"],
                    MSE=entry["MSE"],
                    MAPE=entry["MAPE"],
                    prediction=entry["prediction"],
                    selected_reason=entry["selected_reason"],
                    is_selected_finally=False,
                )
            )
        # 把刚做的初始化变更同步到 temp_state_for_cache，使后续 ensure 能读到最新
        temp_state_for_cache["model_results_cache"] = {
            **(temp_state_for_cache["model_results_cache"] or {}),
            **cache_update,
        }

        # ============================================================
        # ★★★ 第三步：评估阶段（计算 MAE/MSE/MAPE，针对缺省指标的候选）
        #   历史 512 步按 8:2 划分为 train(≈487) + test(≈121)
        #   input=前487步，predict 后 121 步（488~608 窗口）
        #   与 test 121 步比较 → 得到 MAE/MSE/MAPE，写回条目
        # ============================================================
        train_df, test_df = split_train_test(cleaned_history, test_ratio=0.2)
        eval_horizon = len(test_df)
        # 用来构造最终报告的评估结果（current_model_eval_results）
        model_eval_results: dict[str, dict[str, float]] = {}
        # 阶段1：检查缓存，对于已有 MAE/MSE/MAPE 的候选直接复用
        for model_name in candidate_models:
            entry = ensure_model_entry(temp_state_for_cache, model_name)
            mae_val = entry["MAE"]
            mse_val = entry["MSE"]
            mape_val = entry["MAPE"]
            # 如果 3 个指标完整，直接跳过评估阶段
            if (
                mae_val is not None
                and mse_val is not None
                and mape_val is not None
            ):
                try:
                    mae_f = float(mae_val)
                    mse_f = float(mse_val)
                    mape_f = float(mape_val)
                    model_eval_results[model_name] = {
                        "MAE": mae_f,
                        "MSE": mse_f,
                        "MAPE": mape_f,
                    }
                    logger(
                        f"[Cache Hit-Eval] 复用 {model_name} 指标: "
                        f"MSE={mse_f:.6f}, MAE={mae_f:.6f}, MAPE={mape_f:.6f}"
                    )
                    continue
                except Exception as e:
                    logger(
                        f"[Cache Eval 解析失败] {model_name}: {e}，重新运行评估。"
                    )

            # ===== 缺失或不完整 → 真的跑一次：train(≈487) → predict eval_horizon =====
            model_fn = get_model_function(model_name)
            try:
                pred_raw: List[float] = []
                try:
                    pred_raw = model_fn(train_df, eval_horizon)
                except TypeError as e:
                    print(
                        f"[错误-模型{model_name}评估调用参数] 错误类型: {type(e).__name__}，"
                        f"详细信息: {e}"
                    )
                    raise RuntimeError(
                        f"模型{model_name}评估调用失败: {e}"
                    ) from e

                pred_arr = np.asarray(pred_raw, dtype=np.float64).flatten()
                true_arr = (
                    test_df[target_col].values.astype(np.float64).flatten()
                )

                min_len = min(len(pred_arr), len(true_arr))
                if min_len < 1:
                    raise ValueError(
                        f"{model_name} 预测长度({len(pred_arr)})/"
                        f"真实长度({len(true_arr)}) 均不足"
                    )
                metrics = evaluate_forecast(
                    true_arr[:min_len], pred_arr[:min_len]
                )
                mae_f = float(metrics["MAE"])
                mse_f = float(metrics["MSE"])
                mape_f = float(metrics["MAPE"])
                model_eval_results[model_name] = {
                    "MAE": mae_f,
                    "MSE": mse_f,
                    "MAPE": mape_f,
                }

                # 写回条目（保留 prediction、selected_reason、is_selected_finally 原样）
                prev_entry = ensure_model_entry(temp_state_for_cache, model_name)
                cache_update.update(
                    add_model_to_cache(
                        temp_state_for_cache,
                        model_name,
                        MAE=mae_f,
                        MSE=mse_f,
                        MAPE=mape_f,
                        prediction=prev_entry["prediction"],
                        selected_reason=prev_entry["selected_reason"],
                        is_selected_finally=prev_entry["is_selected_finally"],
                    )
                )
                # 同步 temp_state 缓存 → 下一次 ensure 读得到
                temp_state_for_cache["model_results_cache"] = {
                    **(temp_state_for_cache["model_results_cache"] or {}),
                    **cache_update,
                }
                logger(
                    f"[评估完成] {model_name}: MSE={mse_f:.6f}, "
                    f"MAE={mae_f:.6f}, MAPE={mape_f:.6f}"
                )
            except Exception as e:
                logger(
                    f"[错误-模型{model_name}评估阶段运行失败] "
                    f"错误类型: {type(e).__name__}，详细信息: {e}"
                )
                raise RuntimeError(
                    f"模型{model_name}评估阶段运行失败: {e}"
                ) from e

        # ============================================================
        # ★★★ 第四步：根据 5 个候选的 MSE，选最小 3 个作为最终模型
        #   → 把它们的条目 is_selected_finally 改成 True
        # ============================================================
        final_3_models = select_best_models(
            model_eval_results, k=self.k_final, criterion="MSE"
        )
        final_3_set = set(final_3_models)
        logger(f"最终Top-{self.k_final}模型: {final_3_models}")

        # 更新 is_selected_finally：候选中只有 Top-3 = True，其余仍为 False
        for model_name in candidate_models:
            prev_entry = ensure_model_entry(temp_state_for_cache, model_name)
            flag = model_name in final_3_set
            cache_update.update(
                add_model_to_cache(
                    temp_state_for_cache,
                    model_name,
                    MAE=prev_entry["MAE"],
                    MSE=prev_entry["MSE"],
                    MAPE=prev_entry["MAPE"],
                    prediction=prev_entry["prediction"],
                    selected_reason=prev_entry["selected_reason"],
                    is_selected_finally=flag,
                )
            )
            temp_state_for_cache["model_results_cache"] = {
                **(temp_state_for_cache["model_results_cache"] or {}),
                **cache_update,
            }

        # ============================================================
        # ★★★ 第五步：最终预测阶段（仅对最终 3 个模型）
        #   prediction=None → 第二次调用模型函数
        #     input=历史全部512步 → 输出未来96步 → 写入条目 prediction
        #   prediction≠None → 直接访问
        # ============================================================
        # 最终预测步长：从配置取
        # 跑最终预测
        for model_name in final_3_models:
            entry = ensure_model_entry(temp_state_for_cache, model_name)
            pred_val = entry["prediction"]
            # 判断 prediction 是否有效（list且长度够）
            valid_prediction = False
            if isinstance(pred_val, (list, tuple, np.ndarray)):
                if len(pred_val) >= future_horizon:
                    valid_prediction = True
            if valid_prediction:
                logger(
                    f"[Cache Hit-FinalPred] 复用 {model_name} "
                    f"prediction 长度={len(list(pred_val)) if isinstance(pred_val,(list,tuple,np.ndarray)) else 'N/A'}"
                )
                continue

            # ===== 缺失 → 第二次调用：全部 512 步输入 → 预测未来 96 步 =====
            model_fn = get_model_function(model_name)
            try:
                pred_raw: List[float] = []
                logger(f"[调用模型{model_name}进行最终预测] ")
                try:
                    pred_raw = model_fn(cleaned_history, future_horizon)
                except TypeError as e:
                    print(
                        f"[错误-模型{model_name}最终预测参数] "
                        f"错误类型: {type(e).__name__}，详细信息: {e}"
                    )
                    raise RuntimeError(
                        f"模型{model_name}最终预测参数调用失败: {e}"
                    ) from e
                pred_arr = np.asarray(pred_raw, dtype=np.float64).flatten()
                if len(pred_arr) < future_horizon:
                    print(
                        f"[错误-模型{model_name}最终预测长度不足] "
                        f"预测长度{len(pred_arr)} < 需要{future_horizon}"
                    )
                    raise RuntimeError(
                        f"模型{model_name}最终预测长度不足: "
                        f"预测长度{len(pred_arr)} < 需要的{future_horizon}"
                    )
                final_pred_list = pred_arr.tolist()[:future_horizon]

                # 写回条目（6 字段 ）
                entry_after = ensure_model_entry(temp_state_for_cache, model_name)
                cache_update.update(
                    add_model_to_cache(
                        temp_state_for_cache,
                        model_name,
                        MAE=entry_after["MAE"],
                        MSE=entry_after["MSE"],
                        MAPE=entry_after["MAPE"],
                        prediction=final_pred_list,
                        selected_reason=entry_after["selected_reason"],
                        is_selected_finally=True
                    )
                )
                #同步到缓存
                temp_state_for_cache["model_results_cache"] = {
                    **(temp_state_for_cache["model_results_cache"] or {}),
                    **cache_update,
                }
                logger(
                    f"[最终预测完成] {model_name}"
                )
            except Exception as e:
                print(
                    f"[错误-模型{model_name}最终预测阶段运行失败] "
                    f"错误类型: {type(e).__name__}，详细信息: {e}"
                )
                raise RuntimeError(
                    f"模型{model_name}最终预测阶段运行失败: {e}"
                ) from e


        # ============================================================
        # ★★★ 第七步：汇总结果并返回
        # ============================================================
        result: dict[str, Any] = {
            "round_num": int(current_round),
            # 缓存合并：用 deep-merge 友好的增量（cache_update 本身已只包含本次变更的单条目）
            "model_results_cache": cache_update,
            "timestamp": create_timestamp(),
            # ---- 消息链存 state ----
            "model_eval_system_prompt": system_prompt_str,
            "model_eval_messages": new_messages,
        }

        logger(
            f"[Round {current_round}] ModelEvalAgent 执行完成，"
            f"cache_update条目数={len(cache_update)}，"
            f"消息链长度={len(new_messages)}"
        )
        return result