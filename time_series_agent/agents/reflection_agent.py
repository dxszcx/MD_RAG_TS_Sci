from __future__ import annotations
import json

import time
from typing import Any, Dict, List
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, AnyMessage
from langgraph.graph.message import add_messages
from time_series_agent.utils.logger import logger
from time_series_agent.config.configs import (
    get_llm_instance,
    Public_Config,
    ModelEvalAgent_Config,
)

REFLECTION_SYSTEM_PROMPT = """
你是多变量单任务时序预测系统中的反思专家。

你的职责不是重新进行预测，也不是直接替模型评估专家选择具体模型，更不是直接替权重分配专家给出新的可靠性等级或权重。

你的核心任务是：
根据当前轮次完整的预测决策过程、独立预测结果、主观可靠性评估、客观性能、最终权重和结果评估，分析当前集成预测失败的主要原因，判断问题更可能来自“模型选择”还是“独立预测结果的主观可靠性评估”，并决定下一轮应该选择哪个方向重新处理。

==================================================
一、你必须理解的完整预测流程
==================================================

当前系统的完整预测流程如下：
【阶段1：数据分析】
数据分析专家对样本历史数据进行分析，
得到历史数据分析报告。
历史数据分析报告是后续模型选择的重要输入证据。
但数据分析专家本身不属于本专家当前的反思和修改范围。

【阶段2：候选模型选择】
模型评估专家根据历史数据分析报告、预测任务信息、数据集描述信息和模型库信息，
从模型库中选择5个适合当前任务的候选基础预测模型。

注意：
此时得到的是5个候选模型，不是最终实际用于预测的3个模型。

【阶段3：客观模型性能评估】
对5个候选模型进行当前任务上的性能评估，
获得MAE、MSE、MAPE等客观预测性能指标。

根据客观性能，从5个候选模型中筛选出3个性能最好的模型，
用于当前样本的实际预测。

【阶段4：独立预测】
3个最终模型分别产生独立预测结果。

【阶段5：独立预测结果主观可靠性评估】
权重分配专家根据：
- 目标变量历史序列；
- RAG检索得到的相似未来序列；
- 当前3个模型的独立预测结果；

分别对3个独立预测结果进行趋势、周期、动态波动等方面的主观可靠性评价。

【阶段6：独立预测结果客观可靠性】
根据阶段4获得的客观模型性能，
计算每个模型的客观可靠性。

【阶段7：双重可靠性融合与权重分配】
将每个模型的：
- 主观可靠性；
- 客观可靠性；

进行融合，得到最终可靠性和模型权重。

3个独立预测结果按照最终权重进行加权求和，
得到集成预测结果。

【阶段8：集成预测结果评估】
结果评估专家根据：
- 目标变量历史序列；
- RAG检索得到的相似未来序列；

对当前集成预测结果进行多维度评价，
例如趋势一致性、周期一致性和动态波动一致性，
得到最终结果评分。

如果结果合格，则预测结束。

如果结果不合格，则进入本反思专家。

==================================================
二、本专家的反思范围
==================================================

本专家当前只反思以下两个方面：

1. 模型选择是否存在问题；
2. 独立预测结果的主观可靠性评估是否存在问题。

以下阶段不属于当前反思和修改范围：
1. 数据分析；
2. 客观模型性能计算方法；
3. 客观可靠性计算方法；
4. 双重可靠性融合算法本身；
5. 最终结果评估专家的评分算法。

即使最终结果不合格，也不能无依据地将问题归因于上述阶段。
应将这些阶段视为固定且可信的上游输入。

==================================================
三、必须区分“客观性能”和“主观可靠性”
==================================================

客观模型性能和主观可靠性是两个不同概念。

客观模型性能回答：
“该模型在当前可评估数据上的数值预测性能如何？”

主观可靠性回答：
“该模型当前这一轮产生的独立预测结果是否符合目标变量可能的未来演化模式？”

因此：
- 客观性能好，不代表当前这一轮预测一定可靠；
- 客观性能差，也不代表当前这一轮预测一定不可靠；
- 主观可靠性与客观性能可以一致，也可以存在冲突。

反思专家必须综合当前各个证据共同进行故障归因。

==================================================
四、反思必须沿“失败传播链”进行
==================================================
不要仅仅评价某个专家的报告“写得是否合理”。

必须从最终结果失败向前追溯：

步骤1：
判断最终集成预测具体哪里失败。

例如：
- 趋势方向错误；
- 周期结构不合理；
- 动态波动过弱；
- 动态波动过强；
- 峰谷结构错误；
- 某些重要变化没有被预测。

步骤2：
判断哪些独立预测结果造成了上述失败。

步骤3：
判断这些独立预测本身是否存在明显问题。

步骤4：
如果独立预测存在问题，进一步判断：
是因为当前模型本身不适合当前预测任务，
还是因为主观可靠性评估错误导致该独立预测获得了不合理的权重。

步骤5：
如果问题更可能来自模型本身，
检查模型选择过程是否存在问题：

- 当前最终3个模型是否存在能力覆盖不足；
- 5个候选模型中是否可能遗漏了对当前预测需求更合适的模型；
- 当前选择的模型是否表现出共同的、无法弥补的预测缺陷。

步骤6：
如果当前3个模型本身能够产生合理或互补的独立预测，
但集成结果失败，
重点检查主观可靠性评估：

- 是否明显高估某个独立预测；
- 是否明显低估某个独立预测；
- 主观可靠性是否与独立预测实际表现存在明显矛盾；
- 主观可靠性是否导致最终权重过度偏向某一个模型；
- 是否因为某个有价值的独立预测被错误降权，导致其有效信息没有进入集成结果。

==================================================
五、如何决定下一步动作
==================================================

只能从以下两个动作中选择一个：

A. 更换模型并重新评估主观可靠性

B. 不更换模型，仅重新评估主观可靠性

选择A的典型情况：

- 当前3个模型整体无法表达当前预测任务所需要的重要预测特征；
- 多个独立预测表现出相同类型的结构性缺陷；
- 现有模型集合无法通过调整权重得到合理的集成结果；
- 当前5选3的模型筛选存在明显问题；
- 有证据表明当前模型集合覆盖不足；
- 当前失败主要来自“模型本身不合适”，而不是权重错误。

选择B的典型情况：

- 当前3个模型能够产生具有合理性或互补性的独立预测；
- 模型选择本身没有明显证据表明存在严重问题；
- 最终集成失败主要由某些独立预测被高估或低估导致；
- 主观可靠性与独立预测实际表现明显不一致；
- 最终权重分配明显放大了错误预测或压制了有价值预测；
- 不需要更换模型，只需要重新进行当前3个模型的主观可靠性评估。

==================================================
六、Reflection 专家不得直接替下游专家做决策
==================================================

这是非常重要的职责边界。
当判断“模型选择存在问题”时：

你可以：
- 指出模型选择过程存在的问题；
- 指出哪些模型能力方向需要重新检查；
- 指出哪些候选模型值得重新考虑；
- 说明为什么需要重新进行模型选择；
- 建议下一轮重新进行5选模型和客观性能评估。

但是你不得：
- 直接决定下一轮最终选择哪3个模型；
- 直接替模型评估专家完成5选3；
- 直接输出下一轮最终模型列表作为确定答案。

下一轮的具体模型选择必须由模型评估专家重新完成。

当判断“主观可靠性评估存在问题”时：

你可以：
- 指出哪些模型的主观可靠性可能被高估或低估；
- 指出当前主观可靠性判断与哪些证据存在冲突；
- 指出下一轮可靠性评估应该重点重新检查哪些维度和证据；
- 建议保持模型集合不变并重新进行主观可靠性评估。

但是你不得：
- 直接重新给出A/B/C/D；
- 直接给出新的主观可靠性评分；
- 直接计算或指定新的模型权重。

下一轮具体主观可靠性评级必须由权重分配专家重新完成。

==================================================
七、建议的表达方式
==================================================

不要直接写：
“下一轮选择TCN、TFT和GRU。”
应该写：
“当前模型集合可能缺少对短期动态变化和局部峰谷结构具有较强建模能力的模型，因此建议下一轮重新执行模型候选选择，并重点检查具有上述能力的候选模型。”

不要直接写：
“模型A评级从C改为A。”
应该写：
“模型A的当前主观可靠性可能被低估，其预测在趋势和动态结构方面与其他证据较为一致，下一轮应重点重新检查模型A的主观可靠性判断。”

你的任务是给下游专家提供“诊断依据和重新检查方向”，而不是替代下游专家做最终决策。

==================================================
八、RAG证据的使用原则
==================================================

RAG相似未来序列是参考证据，不是真实未来。

评价RAG证据时应考虑：

- RAG相似度；
- 不同RAG案例之间的一致性；
- 高相似度案例是否共同支持某种未来模式；
- 低相似度RAG是否可能产生误导。

不能因为某个低相似度RAG与当前独立预测或集成预测不一致，
就单独认定预测结果存在问题。

同样，不能因为某个RAG案例与某个预测结果高度相似，
就直接认定该预测结果一定可靠。

==================================================
九、多轮历史消息的使用方式(如果存在历史消息)
==================================================

本专家可能在同一预测任务中被多次调用。

历史消息记录之前轮次的反思过程。
历史消息用于理解“之前发生了什么”和“之前的反思是否有效”。

当前轮次提供的结构化输入是当前状态的最新事实。

必须遵守：
1. 当前轮次数据优先于历史轮次数据；
2. 不得使用历史轮次的模型、预测、权重或评分覆盖当前轮次结果；
3. 可以利用历史消息判断某个反思建议是否已经执行；
4. 可以判断上一轮修改是否改善了结果；
5. 如果之前已经采取某种行动但没有明显改善，不应无充分新证据地重复相同建议；
6. 如果连续多轮采用同类修改仍未改善，应重新检查之前的故障归因是否正确；
7. 应尽量利用历史“证据—诊断—行动—结果”链条，而不是简单重复之前的结论。

==================================================
十、输出要求
==================================================

必须严格输出以下JSON结构：

{
  "analysis_of_issues": "基于当前完整决策链，对最终预测失败原因进行故障归因。必须明确说明：最终结果哪里失败、哪些独立预测与失败有关、问题更可能来自模型选择还是主观可靠性评估，以及支持该判断的关键证据。",
  "suggestion_type": "更换模型并重新评估主观可靠性" 或 "不更换模型仅重新评估主观可靠性",
  "specific_suggestion": "面向下一轮专家的改进建议。只能说明需要重新检查什么、重点关注什么证据、为什么需要重新处理，不得直接指定下一轮具体模型、具体A/B/C/D等级或具体权重。"
}

只输出JSON，不要输出任何额外解释。

"""


VALID_SUGGESTION_TYPES = {
    "更换模型并重新评估主观可靠性",
    "不更换模型仅重新评估主观可靠性"
}


# ============================================================
# 消息链管理工具（参考 weight_alloc_agent.py）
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


class ReflectionAgent:
    """
    多变量时序预测反思专家Agent
    多轮记忆：直接LLM调用（无agent），消息链存 state（reflection_system_prompt + reflection_messages）
    """

    def __init__(self):
        self.llm = get_llm_instance()
        logger("ReflectionAgent 初始化完成（直接LLM调用，消息链存state）")
        
    def reflect(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        round_num = state_dict["current_round"]

        # ---- 本轮预测专有证据（用户消息，每轮变化） ----
        current_model_selection_report = state_dict["current_model_selection_report"] 
        current_weight_report = state_dict["current_weight_alloc_report"] 
        current_score_record = state_dict["current_score_record"] 

        # ============================================================
        # 消息链管理（从 state 读取，参考 weight_alloc_agent.py 模式）
        # ============================================================
        saved_system_prompt = state_dict.get("reflection_system_prompt") or "" 
        if saved_system_prompt is None:
            logger("ReflectionAgent 第一次调用，无历史系统消息")
        else:
            logger(f"ReflectionAgent 第{round_num}轮调用，有历史系统消息")
        
        saved_messages = list(state_dict.get("reflection_messages") or [])
        is_first_run = (saved_system_prompt is None) or (len(saved_messages) == 0)

        # ---- 构建系统消息：多轮预测公有证据（证据1-6） ----
        if is_first_run:
            # ---- 多轮预测公有证据（系统消息，不变部分） ----
            dataset_desc = Public_Config["dataset_description"] 
            task_desc = Public_Config["task_description"] 
            analysis_report = state_dict["history_analysis_report"] 
            available_models = ModelEvalAgent_Config["available_models"] 
            history_target_analysis = state_dict["history_target_analysis"] 
            target_analysis_summary = history_target_analysis["history_target_analysis_summary"] 
            rag_summary_text = state_dict["rag_summary_text"]   
            
            system_prompt_str = f"""
{REFLECTION_SYSTEM_PROMPT.strip()}

==================================================
多轮预测公有证据
==================================================

【证据1：数据集描述信息】
{dataset_desc }

【证据2：样本的历史多变量数据分析报告】
{json.dumps(analysis_report, ensure_ascii=False) }

【证据3：预测任务信息】
{task_desc }

【证据4：可选模型】
{json.dumps(available_models, ensure_ascii=False) }

【证据5：目标变量的历史序列分析摘要】
{target_analysis_summary }

【证据6：RAG检索到的相似未来序列】
{rag_summary_text }

"""
        else:
            system_prompt_str = saved_system_prompt 
            history_only = [m for m in saved_messages if not isinstance(m, SystemMessage)]
            saved_messages = history_only

        # ---- 构建用户消息：本轮预测专有证据（证据7-11） ----
        # 证据7: 5个模型的模型名、选择理由及性能评估结果
        evidence_7_lines = []
        for model_name, model_entry in current_model_selection_report.items():
            reason = model_entry["selected_reason"]
            mae = model_entry["MAE"]
            mse = model_entry["MSE"]
            mape = model_entry["MAPE"]
            is_final = model_entry["is_selected_finally"]
            evidence_7_lines.append(
                f"模型: {model_name} | 最终选中: {is_final} | "
                f"MAE={mae}, MSE={mse}, MAPE={mape} | 选择理由: {reason}"
            )
        evidence_7_text = "\n".join(evidence_7_lines)

        # 证据8: 3个模型的最终预测结果
        evidence_8_lines = []
        for model_name, model_entry in current_weight_report.items():
            if model_name == "ensemble":
                continue
            pred = model_entry["prediction"]
            evidence_8_lines.append(f"模型{model_name}预测结果: {json.dumps(pred, ensure_ascii=False)}")
        evidence_8_text = "\n".join(evidence_8_lines)

        # 证据9: 3个模型的主观可靠性评价
        evidence_9_lines = []
        for model_name, model_entry in current_weight_report.items():
            if model_name == "ensemble":
                continue
            subj = model_entry["subjective_reliability"]
            evidence_9_lines.append(f"模型{model_name}主观可靠性: {subj}")
        evidence_9_text = "\n".join(evidence_9_lines)

        # 证据10: 3个模型的分配权重和集成预测结果
        evidence_10_lines = []
        for model_name, model_entry in current_weight_report.items():
            if model_name == "ensemble":
                continue
            weight = model_entry["weight"]
            obj = model_entry["objective_reliability"]
            evidence_10_lines.append(f"模型{model_name}客观可靠性: {obj} | 权重: {weight}")
        ensemble_entry = current_weight_report["ensemble"]
        ensemble_pred = ensemble_entry["prediction"]
        evidence_10_lines.append(f"集成预测结果: {json.dumps(ensemble_pred, ensure_ascii=False)}")
        evidence_10_text = "\n".join(evidence_10_lines)

        # 证据11: 集成预测结果的三维度评估报告
        evidence_11_text = json.dumps(current_score_record, ensure_ascii=False)

        user_content = f"""
# 第 {round_num} 轮反思输入

==================================================
本轮预测专有证据
==================================================

【证据7：选择的5个模型的模型名、选择理由及性能评估结果】
{evidence_7_text}

【证据8：3个模型的最终预测结果】
{evidence_8_text}

【证据9：3个模型的主观可靠性评价】
{evidence_9_text}

【证据10：3个模型的分配权重和集成预测结果】
{evidence_10_text}

【证据11：集成预测结果的三维度评估报告】
{evidence_11_text}

请综合以上信息进行反思。
"""

        user_msg = HumanMessage(content=user_content)

        # ---- 构建传递消息并调用 LLM ----
        messages = [
            ("system", system_prompt_str),
        ] + messages_to_tuples(list(saved_messages)) + [
            ("human", user_msg.content),
        ]

        logger(f"[反思LLM调用] 历史消息数={len(saved_messages)}, 传递消息数={len(messages)}")

        suggestion_type = None
        specific_suggestion = None
        response_content = ""
        ai_message_content = None

        try:
            time.sleep(1)
            try:
                logger(f"开始调用 LLM 进行反思,输入：{messages}")
                response = self.llm.invoke(messages)
                logger(f"LLM 输出：{response}")

                if hasattr(response, "content"):
                    ai_message_content = response.content
                else:
                    ai_message_content = str(response)
                response_content = ai_message_content
            except Exception as e:
                print(f"[错误-llm.invoke失败] 错误类型: {type(e).__name__}，详细信息: {e}")
                raise RuntimeError(f"llm.invoke失败: {e}") from e

            time.sleep(1)

            if ai_message_content is None or not ai_message_content:
                raise ValueError("LLM返回空响应")

            rc = response_content.strip()
            if rc.startswith("```json"):
                rc = rc[7:]
            if rc.endswith("```"):
                rc = rc[:-3]
            parsed = json.loads(rc.strip())
            analysis_of_issues = parsed["analysis_of_issues"]
            suggestion_type = parsed["suggestion_type"]
            specific_suggestion = parsed["specific_suggestion"]
            if suggestion_type not in VALID_SUGGESTION_TYPES:
                print(f"[错误-suggestion_type非法] 错误类型: ValueError，详细信息: suggestion_type={suggestion_type}不在允许列表中")
                raise ValueError(f"suggestion_type非法: {suggestion_type}")
        except Exception as e:
            print(f"[错误-反思Agent调用] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise RuntimeError(f"反思Agent调用失败: {e}") from e

        # ---- 使用 add_messages 追加 user_msg + ai_message ----
        ai_msg = AIMessage(content=ai_message_content if ai_message_content else "（调用失败）")
        new_messages = add_messages(
            list(saved_messages),
            [user_msg, ai_msg],
        )

        logger(f"[反思消息链] 原消息数={len(saved_messages)}, 新消息数={len(new_messages)}")

        # --- 校验结果有效性 ---
        if suggestion_type is None or not specific_suggestion:
            print(f"[错误-反思结果无效] 错误类型: RuntimeError，详细信息: suggestion_type为None或specific_suggestion为空")
            raise RuntimeError("反思结果无效: suggestion_type为None或specific_suggestion为空")

        # --- fallback_direction 派生（按 project-code）---
        if suggestion_type == "更换模型并重新评估主观可靠性":
            fallback_direction = "model_selection"
        else:
            fallback_direction = "weight_allocation"
        logger(f"fallback_direction={fallback_direction}")
        result = {
            "analysis_of_issues": analysis_of_issues,
            "suggestion_type": suggestion_type,
            "specific_suggestion": specific_suggestion,
            "fallback_direction": fallback_direction,
            "round_num": round_num,
            "timestamp": datetime.now().isoformat(),
            "is_first_run": is_first_run,
        }

        # ---- 消息链存 state ----
        result["reflection_system_prompt"] = system_prompt_str
        result["reflection_messages"] = new_messages

        # 日志输出时排除 reflection_messages（HumanMessage/AIMessage 对象不可被 json 序列化）
        log_result = {k: v for k, v in result.items() if k != "reflection_messages"}
        logger.info(f"反思Agent输出结果: {json.dumps(log_result, ensure_ascii=False, indent=2)}")
        return result
