from __future__ import annotations
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from time_series_agent.utils.evaluation_utils import plot_prediction_comparison
from time_series_agent.utils.state_manager import (
    classification_to_score,
    calculate_overall_score,
    should_pass,
    build_score_record,
    create_timestamp,
)
from time_series_agent.config.configs import Public_Config,get_llm_instance
from time_series_agent.utils.logger import logger

RESULT_EVAL_SYSTEM_PROMPT = """你是一位时序预测结果评估专家。

你的任务是：利用所有提供的信息形成对当前预测任务“未来可能如何演化”的模式层面认知，然后依据这种未来模式认知，对当前集成预测结果进行结构化评估。

【重要规则】
1.请严格按照给定的JSON结构输出，classification字段只能是A/B/C/D。
2.reason字段必须详细说明你的判断依据.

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
}
```

"""


class ResultEvalAgent:
    """结果评估专家Agent，对集成预测结果进行三维度结构化评分。"""

    def __init__(self):
        # 全局统一 LLM 创建：直接调用，不传参
        self.llm = get_llm_instance()
        logger("ResultEvalAgent 初始化完成")

    def plot_and_encode(
        self,
        history_target: np.ndarray | List[float],
        predict_target: np.ndarray | List[float],
        target_col: str,
        image_dir: str,
    ) -> Tuple[str, str]:
        """绘制预测折线图并返回保存路径和base64编码。"""
        try:
            plot_path, base64_str = plot_prediction_comparison(
                history_series=history_target,
                prediction_series=predict_target,
                target_column=target_col,
                save_dir=image_dir,
                title=f"Prediction vs History - {target_col}",
            )
            return plot_path, base64_str
        except Exception as e:
            print(f"[错误-绘图编码] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise RuntimeError(f"绘图编码失败: {e}") from e


    def evaluate(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        """核心评估方法：从state读取数据，调用LLM进行三维度评分。"""
        logger.info("=" * 60)
        logger.info("ResultEvalAgent.evaluate 开始执行")
        logger.info("=" * 60)

        cleaned_history: pd.DataFrame = state_dict["cleaned_history"]
        
        ensemble_prediction = state_dict["current_weight_alloc_report"]["ensemble"]["prediction"]
        target_col = Public_Config["target_column"]
        current_round = state_dict["current_round"]
        image_dir = Public_Config["image_dir"]
        dataset_description = Public_Config["dataset_description"]
        prediction_task_description = Public_Config["task_description"]

        logger(f"目标列: {target_col}, 当前轮次: {current_round}")
        logger(f"历史数据长度: {len(cleaned_history)}")
        logger(f"预测序列长度: {len(ensemble_prediction)}")

        if target_col not in cleaned_history.columns:
            raise ValueError(f"目标列 '{target_col}' 不在 cleaned_history 中: {list(cleaned_history.columns)}")

        history_series = cleaned_history[target_col].values
        predict_series = np.asarray(ensemble_prediction, dtype=np.float64)

        # ★ 从 state 直接读取预计算的历史目标序列分析摘要
        history_target_analysis = state_dict["history_target_analysis"]
        analysis_summary = history_target_analysis["history_target_analysis_summary"]

        rag_summary_text = state_dict["rag_summary_text"] 

        plot_path, plot_base64 = self.plot_and_encode(
            history_target=history_series,
            predict_target=predict_series,
            target_col=target_col,
            image_dir=image_dir,
        )

        classification_result: dict[str, Any] = {}

        try:
            # 系统消息 = 角色说明 + 数据集描述 + 预测任务描述 + 历史目标序列分析摘要 + 任务要求
            system_prompt_str = f"""
{RESULT_EVAL_SYSTEM_PROMPT.strip()}

# 数据集描述
{dataset_description }

# 预测任务描述
{prediction_task_description }

# 目标变量的历史序列分析摘要
{analysis_summary}

# 相似未来序列检索结果
相似度表示检索序列与目标序列的匹配程度，相似度越高，参考价值越大。
{rag_summary_text}

# 任务要求
请仔细观察下方的预测对比图，并结合上述信息和要求，对本次集成预测结果进行评估。
从三个维度（趋势延续性、周期一致性、动态波动一致性）分别选择最合适的等级（A/B/C/D），
并在reason中详细说明你的判断依据。
"""
            logger(f"结果评估系统提示词: {system_prompt_str}")
            messages = [SystemMessage(content=system_prompt_str)]

            # 构建集成预测结果的文本说明（完整序列）
            pred_values = ensemble_prediction
            if isinstance(pred_values, np.ndarray):
                pred_values = pred_values.tolist()
            pred_text = json.dumps(
                [round(float(x), 6) for x in pred_values],
                ensure_ascii=False,
            ) 
            user_text = (
                f"请综合所有信息，对本次集成预测结果进行评估。\n\n"
                f"# 本次集成预测结果\n{pred_text}"
            )
            logger(f"结果评估用户提示词: {user_text}")
            
            content = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{plot_base64}"},
                },
            ]
            messages.append(HumanMessage(content=content))

            time.sleep(1)
            response = self.llm.invoke(messages)
            logger(f"结果评估llm回复: {response}")
            time.sleep(1)

            response_text = response.content if hasattr(response, "content") else str(response)

            json_str = response_text.strip()
            if json_str.startswith("```json"):
                json_str = json_str[len("```json") :]
            if json_str.startswith("```"):
                json_str = json_str[3:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            json_str = json_str.strip()

            classification_result = json.loads(json_str)
            logger(f"LLM评估结果: {classification_result}")

            required_keys = [
                "trend_consistency",
                "periodicity_preservation",
                "dynamic_consistency",
            ]
            for key in required_keys:
                if key not in classification_result:
                    raise ValueError(f"LLM输出缺少必要字段: {key}")
                cls = classification_result[key]["classification"]
                if cls not in ("A", "B", "C", "D"):
                    raise ValueError(
                        f"{key} 的 classification 必须是 A/B/C/D，当前值: {cls}"
                    )
                if "reason" not in classification_result[key]:
                    print(f"[错误-reason字段缺失] 错误类型: KeyError，详细信息: {key} 缺少reason字段")
                    raise KeyError(f"{key} 缺少reason字段")
            logger("LLM评估结果解析成功")

        except Exception as e:
            print(f"[错误-LLM评估或解析] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise RuntimeError(f"LLM评估或解析失败: {e}") from e

        trend_cls = classification_result["trend_consistency"]["classification"]
        period_cls = classification_result["periodicity_preservation"]["classification"]
        dyn_cls = classification_result["dynamic_consistency"]["classification"]

        trend_reason = classification_result["trend_consistency"]["reason"]
        period_reason = classification_result["periodicity_preservation"]["reason"]
        dyn_reason = classification_result["dynamic_consistency"]["reason"]

        trend_score = classification_to_score(trend_cls)
        periodicity_score = classification_to_score(period_cls)
        dynamic_score = classification_to_score(dyn_cls)

        overall_score, _ = calculate_overall_score(trend_cls, period_cls, dyn_cls)
        passed = should_pass(overall_score)

        timestamp = create_timestamp()

        score_record = build_score_record(
            state=state_dict,
            round_num=current_round,
            timestamp=timestamp,
            trend_classification=trend_cls,
            trend_score=trend_score,
            trend_reason=trend_reason,
            periodicity_classification=period_cls,
            periodicity_score=periodicity_score,
            periodicity_reason=period_reason,
            dynamic_classification=dyn_cls,
            dynamic_score=dynamic_score,
            dynamic_reason=dyn_reason,
            overall_score=float(overall_score),
            passed=passed,
        )

        result = {
            "score_record": score_record,
            "round_num": current_round,
            "timestamp": timestamp,
        }

        logger(
            f"结果评估完成 - 趋势: {trend_cls}, 周期: {period_cls}, 动态: {dyn_cls}, 综合: {overall_score:.2f}, 通过: {passed}"
        )

        return result
