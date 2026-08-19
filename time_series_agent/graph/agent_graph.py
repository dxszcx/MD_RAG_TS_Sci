"""
时间序列预测Agent系统 - LangGraph 7节点闭环编排器
=================================================

拓扑结构（预测专家小组4节点内闭环）：
        START
          │
    preprocess_node ──► rag_node ──► analysis_node
                                          │
                                          │
    model_selection_node ◄─────────────────┘
          │
          ▼
    weight_allocation_node ◄──────────────┐
          │                                │ (fallback=weight_allocation)
          ▼                                │
    result_eval_node                       │
       │    │                             │
passed=True │ passed=False (and round<MAX)│
       │    │                             │
       ▼    ▼                             │
      END  reflection_node ───────────────┤
                 │                        │
                 └── (fallback=model_selection)
                     │
                     ▼
              model_selection_node

"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
import torch
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from time_series_agent.utils.logger import logger
# ============================================================
# 1. 导入 State 定义 + 辅助构建函数
# ============================================================
from time_series_agent.utils.state_manager import (
    ForecastAgentState,
    get_next_round,
    create_timestamp,
    build_forecast_record,
    build_score_record,
    build_reflect_record,
)


# 节点1：数据预处理
from time_series_agent.agents.preprocess_agent import PreprocessAgent

# 节点2：RAG检索
from time_series_agent.utils.rag_builder import RAGBuilder
from time_series_agent.config.configs import Rag_Config, Public_Config

# 节点3：数据分析Agent
from time_series_agent.agents.data_analysis_agent import DataAnalysisAgent

# 节点4：模型选择评估
from time_series_agent.agents.model_eval_agent import ModelEvalAgent

# 节点5：权重分配
from time_series_agent.agents.weight_alloc_agent import WeightAllocAgent

# 节点6：结果评估
from time_series_agent.agents.result_eval_agent import ResultEvalAgent

# 节点7：反思专家
from time_series_agent.agents.reflection_agent import ReflectionAgent


# ============================================================
# 3. 核心多Agent系统类
# ============================================================

class ForecastMultiAgentSystem:
    """
    多变量单任务预测多Agent系统（LangGraph StateGraph 实现）
    7 个 Agent 节点 + 预测专家小组 4 节点（模型选择/权重分配/结果评估/反思）
    构成自适应反思-重调用的闭环。
    """

    MAX_ROUNDS = Public_Config["MAX_ROUNDS"]  # 最大轮次（防止死循环）

    def __init__(self):
        # --------------------------------------------------------
        # 初始化 7 个 Agent 实例
        # --------------------------------------------------------

        # 节点1：预处理（无降级：初始化失败直接报错）
        self.preprocess_agent = PreprocessAgent()
        self.data_analysis_agent = DataAnalysisAgent()
        # 节点3：模型选择评估
        self.model_eval_agent = ModelEvalAgent()
        # 节点4：权重分配
        self.weight_alloc_agent = WeightAllocAgent()
        # 节点5：结果评估
        self.result_eval_agent = ResultEvalAgent()
        # 节点6：反思专家
        self.reflection_agent = ReflectionAgent()

        # --------------------------------------------------------
        # 每个需要多轮记忆的 Agent 的独立 thread_id
        # --------------------------------------------------------
        self.thread_ids = {
            "model_selector": f"ms-{uuid.uuid4().hex[:8]}",
            "weight_allocator": f"wa-{uuid.uuid4().hex[:8]}",
            "reflector": f"rf-{uuid.uuid4().hex[:8]}",
        }

        # 构建并编译图
        self.app = self._build_graph()

        logger(
            f"[ForecastMultiAgentSystem] 初始化完成，MAX_ROUNDS={self.MAX_ROUNDS}",
        )

    # ============================================================
    # 节点1：数据预处理
    # ============================================================
    def _preprocess_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        预处理节点：
          - 读取 raw_history（历史数据）
          - 调用 PreprocessAgent.run(df)
          - 保存 preprocess_strategy（dict）和 cleaned_history（可JSON序列化）
        """
        logger("=" * 60)
        logger("[Node 1/7] 预处理节点启动（处理raw_history）")
        logger("=" * 60)

        raw_history = state["raw_history"]

        # 调用 PreprocessAgent（无降级：失败直接报错，不再 fallback 到原始数据）
        cleaned_history: Optional[pd.DataFrame] = None

        cleaned_history = self.preprocess_agent.run(raw_history)
        if cleaned_history is None:
            print(
                "[错误-预处理返回None(无降级)] 错误类型: ValueError，详细信息: PreprocessAgent.run返回None"
            )
            raise RuntimeError("预处理失败: 预处理Agent返回了None（无降级，不使用原始数据作为fallback）")

        logger(
            f"[Node 1/7] 预处理（raw_history）完成：{len(cleaned_history)} 行 × {len(cleaned_history.columns)} 列"
        )

        return {
            "cleaned_history": cleaned_history
        }

    # ============================================================
    # 节点2：RAG检索
    # ============================================================
    def _rag_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        RAG检索节点：
          - 读取 cleaned_history（预处理后的历史数据）
          - 使用完整 ETTh2.csv 数据集构建/加载多域RAG库
          - 用 cleaned_history 作为查询序列进行多域检索
          - 保存 rag_results 和 rag_summary_text 到 state
        """
        logger("=" * 60)
        logger("[Node 2/7] RAG检索节点启动")
        logger("=" * 60)

        cleaned_history = state["cleaned_history"]

        # 选取输入特征列
        input_cols = Public_Config["input_columns"]
        existing_cols = [c for c in input_cols if c in cleaned_history.columns]
        query_array = cleaned_history[existing_cols].values.astype(np.float64)

        # 构建/加载多域RAG库（使用完整数据集）
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        rag_builder = RAGBuilder(
            save_dir=Rag_Config["save_dir"],
            embedding_dim=Rag_Config["embedding_dim"],
            history_len=Public_Config["input_length"],
            future_len=Public_Config["horizon"],
            device=device,
            input_columns=Public_Config["input_columns"],
            n_epochs=Rag_Config["n_epochs"],
            rag_file_path=Rag_Config["rag_data_path"],
            domains=Rag_Config["domains"],
        )

        # 多域检索
        rag_results = rag_builder.multi_domain_search(
            query_array,
            top_k=Rag_Config["top_k"],
            domains=Rag_Config["domains"],
        )

        logger(f"[Node 2/7] RAG检索完成，检索到 {len(rag_results)} 条结果")

        rag_lines = []
        for i, item in enumerate(rag_results):
            similarity = item["similarity"]
            seq_values = item["sequence_values"]
            seq_preview = json.dumps(
                [round(float(x), 6) for x in seq_values],
                ensure_ascii=False,
            ) if seq_values else "[]"
            rag_lines.append(f"【RAG序列 {i+1}】相似度: {similarity:.4f}")
            rag_lines.append(f"完整序列: {seq_preview}")
            rag_lines.append("")
        rag_summary_text = "\n".join(rag_lines)

        return {"rag_results": rag_results, "rag_summary_text": rag_summary_text}

    # ============================================================
    # 节点3：数据分析
    # ============================================================
    def _analysis_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        分析节点：
          - 读取 cleaned_history（预处理后的历史数据，来自raw_history）
          - 调用 DataAnalysisAgent.run(cleaned_history)
          - 保存 analysis_report
        """
        logger("=" * 60)
        logger(f"[Node 3/7] 数据分析节点启动（第 {state['current_round']} 轮）")
        logger("=" * 60)

        # ★ 优先使用 cleaned_history，fallback 到 cleaned_data
        cleaned_history = state["cleaned_history"]
        current_round = int(state["current_round"])

        try:
            result = self.data_analysis_agent.run(
                cleaned_history=cleaned_history
            )
            analysis_report = result["history_analysis_report"]
            history_target_analysis = result["history_target_analysis"]
        except Exception as e:
            raise RuntimeError(
                f"数据分析Agent执行失败（无降级）: {type(e).__name__}: {e}"
            ) from e

        logger(
            f"[Node 3/7] 分析报告生成完成"
        )

        # ★ 保存历史目标序列分析到 state
        output = {"history_analysis_report": analysis_report}
        if history_target_analysis is not None:
            output["history_target_analysis"] = history_target_analysis
        return output

    # ============================================================
    # 节点4：模型选择 + 验证评估
    # ============================================================
    def _model_selection_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        模型选择节点：
          - 调用 ModelEvalAgent.run_model_selection_and_evaluation(state)
          - 返回：current_selected_models / current_model_selection_report /
                  model_results_cache / model_selection_eval_history
        """
        logger("=" * 60)
        round_num = state["current_round"] 
        logger(f"[Node 4/7] 模型选择评估节点启动（第 {round_num} 轮）")
        logger("=" * 60)

        try:
            result = self.model_eval_agent.run_model_selection_and_evaluation(
                dict(state)
            )
        except Exception as e:
            print(
                f"[错误-模型选择评估Agent执行失败(无降级)] 错误类型: {type(e).__name__}，详细信息: {e}\n"
                f"已禁止降级：不会自动使用默认模型列表作为fallback。请修复模型选择Agent或重试。"
            )
            raise RuntimeError(
                f"模型选择评估Agent执行失败（无降级）: {type(e).__name__}: {e}"
            ) from e

        cache_update = result["model_results_cache"]

        current_selected_models = [
            m for m, entry in cache_update.items()
            if entry["is_selected_finally"]
        ]

        output: dict[str, Any] = {
            "current_round": result["round_num"],
            "current_selected_models": current_selected_models,
            "current_model_selection_report": cache_update,
            "model_results_cache": cache_update,
            "model_selection_eval_history": [cache_update],
            "model_eval_system_prompt": result["model_eval_system_prompt"],
            "model_eval_messages": result["model_eval_messages"],
        }

        logger("[Node 4/7] 模型选择完成")

        return output

    # ============================================================
    # 节点5：权重分配
    # ============================================================
    def _weight_allocation_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        权重分配节点：
          - 调用 WeightAllocAgent.allocate_weights_and_forecast(state)
          - 返回：current_weight_alloc_report / weight_alloc_report_history
                  （全部从 current_weight_alloc_report 派生）
        """
        logger("=" * 60)
        round_num = state["current_round"] 
        logger(f"[Node 5/7] 权重分配节点启动（第 {round_num} 轮）")
        logger("=" * 60)

        try:
            result = self.weight_alloc_agent.allocate_weights_and_forecast(
                dict(state)
            )
        except Exception as e:
            print(
                f"[错误-权重分配Agent执行失败(无降级)] 错误类型: {type(e).__name__}，详细信息: {e}\n"
                f"已禁止降级：不会自动输出全0预测作为fallback。请修复权重分配Agent或重试。"
            )
            raise RuntimeError(
                f"权重分配Agent执行失败（无降级）: {type(e).__name__}: {e}"
            ) from e

        weight_alloc_report = result["current_weight_alloc_report"]

        output: dict[str, Any] = {
            "current_round": result["round_num"],
            "current_weight_alloc_report": weight_alloc_report,
            "weight_alloc_report_history": (
                state.get("weight_alloc_report_history") or []
            ) + [weight_alloc_report],
            # ---- 权重分配 Agent 消息链（存 state） ----
            "weight_alloc_system_prompt": result["weight_alloc_system_prompt"],
            "weight_alloc_messages": result["weight_alloc_messages"],
        }
        logger("[Node 5/7] 权重分配完成")
        return output

    # ============================================================
    # 节点6：结果评估
    # ============================================================
    def _result_eval_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        结果评估节点：
          - 调用 ResultEvalAgent.evaluate(state)
          - 追加 score_history（返回单元素列表，Reducer 自动追加）
        """
        logger("=" * 60)
        round_num = state["current_round"] 
        logger(f"[Node 6/7] 结果评估节点启动（第 {round_num} 轮）")
        logger("=" * 60)

        try:
            result = self.result_eval_agent.evaluate(dict(state))
            current_score_record = result["score_record"]
            current_passed = current_score_record["passed"]
            current_overall_score = current_score_record["overall_score"]
        except Exception as e:
            print(
                f"[错误-结果评估Agent执行失败(无降级)] 错误类型: {type(e).__name__}，详细信息: {e}\n"
                f"已禁止降级：不会自动输出D级全0评分记录作为fallback。请修复评估Agent或重试。"
            )
            raise RuntimeError(
                f"结果评估Agent执行失败（无降级）: {type(e).__name__}: {e}"
            ) from e

        logger("[Node 6/7] 评估完成")

        output: dict[str, Any] = {
            "current_round": round_num,
            "current_score_record": current_score_record,
            "score_history": [current_score_record],
        }
        # ★ 若评估通过或已达最大轮次，最终记录
        if current_passed or round_num >= self.MAX_ROUNDS:
            try:
                output["final_record"] = {
                    "round_num": round_num,
                    "passed": current_passed,
                    "score_record": current_score_record,
                    "history_analysis_report": state["history_analysis_report"],
                    "current_weight_alloc_report": state["current_weight_alloc_report"],
                }
            except Exception as e:
                raise RuntimeError(f"构建预测记录失败: {e}") from e
            logger("[Node 6/7] 最终轮次")

        else:
            # ★ 更新 best_situation：若当前 score 高于历史最优，则记录本轮各阶段报告
            prev_best = state.get("best_situation") or {}
            prev_best_score = float(prev_best.get("best_score", -1.0))
            overall_score = float(current_overall_score)
            if overall_score > prev_best_score:
                output["best_situation"] = {
                    "best_score": overall_score,
                    "best_round": round_num,
                    "best_model_selection_report": state["current_model_selection_report"],
                    "best_weight_report": state["current_weight_alloc_report"],
                }
                logger("[Node 6/7] 更新 best_situation")
        
            logger("[Node 6/7] 评估完成")
        return output

    # ============================================================
    # 条件路由 A：评估通过 → END，未通过 → 反思（或到轮次上限→END）
    # ============================================================
    def _route_after_eval(self, state: ForecastAgentState) -> Literal["END", "reflection"]:
        passed = bool(state["current_score_record"]["passed"])
        score = float(state["current_score_record"]["overall_score"])
        round_num = state["current_round"] 

        logger(
            f"[Route-A] 评估路由：round={round_num}, passed={passed}, score={score:.2f}, MAX_ROUNDS={self.MAX_ROUNDS}"
        )

        if passed:
            logger("[Route-A] → 通过，流程结束（END）")
            return "END"

        if round_num >= self.MAX_ROUNDS:
            logger(
                f"[Route-A] 未通过但已达最大轮次 {self.MAX_ROUNDS}，强制结束（避免死循环）"
            )
            return "END"

        logger("[Route-A] → 未通过且轮次未满，进入反思")
        return "reflection"

    # ============================================================
    # 节点7：反思专家
    # ============================================================
    def _reflection_node(self, state: ForecastAgentState) -> dict[str, Any]:
        """
        反思节点：
          - 调用 ReflectionAgent.reflect(state)
          - 将当前轮的预测记录保存进 forecast_history（Reducer 自动追加）
          - reflect_history 追加
          - current_round + 1
        """
        logger("=" * 60)
        round_num = state["current_round"] 
        logger(f"[Node 7/7] 反思专家节点启动（第 {round_num} 轮）")
        logger("=" * 60)

        # 先调用反思Agent
        try:
            reflect_result = self.reflection_agent.reflect(dict(state))
        except Exception as e:
            raise RuntimeError(f"反思Agent执行失败: {e}") from e

        fallback_direction = reflect_result["fallback_direction"]
        if fallback_direction not in {"model_selection", "weight_allocation"}:
            raise ValueError(f"fallback_direction={fallback_direction} 非法，必须为 model_selection 或 weight_allocation")

        next_round = round_num + 1
        logger(
            f"[Node 7/7] 反思完成：fallback={fallback_direction}"
        )

        return {
            "current_reflection": dict(reflect_result),
            "current_round": next_round,
            "reflect_history": [dict(reflect_result)],
            # ---- 反思 Agent 消息链（存 state） ----
            "reflection_system_prompt": reflect_result["reflection_system_prompt"],
            "reflection_messages": reflect_result["reflection_messages"],
        }

    # ============================================================
    # 条件路由 B：反思后 → 模型选择 或 权重分配
    # ============================================================
    def _route_after_reflection(
        self, state: ForecastAgentState
    ) -> Literal["model_selection"]:
        direction = state["current_reflection"]["fallback_direction"]

        if direction == "model_selection":
            logger("[Route-B] 反思路由 → 回到模型选择节点")
            return "model_selection"

        logger("[Route-B] 反思路由 → 回到权重分配节点")
        return "weight_allocation"

    # ============================================================
    # 构建 LangGraph
    # ============================================================
    def _build_graph(self):
        """
        构建并编译 StateGraph
        节点：preprocess → rag → analysis → model_selection
            → weight_allocation → result_eval
              ├─(passed or round>=MAX)→ END
              └─(not passed)→ reflection
                    ├─→ weight_allocation
                    └─→ model_selection
        """
        graph = StateGraph(ForecastAgentState)

        # 注册 7 个节点
        graph.add_node("preprocess", self._preprocess_node)
        graph.add_node("rag", self._rag_node)
        graph.add_node("analysis", self._analysis_node)
        graph.add_node("model_selection", self._model_selection_node)
        graph.add_node("weight_allocation", self._weight_allocation_node)
        graph.add_node("result_eval", self._result_eval_node)
        graph.add_node("reflection", self._reflection_node)

        # ---- 主路径顺序边 ----
        graph.add_edge(START, "preprocess")
        graph.add_edge("preprocess", "rag")
        graph.add_edge("rag", "analysis")
        graph.add_edge("analysis", "model_selection")
        graph.add_edge("model_selection", "weight_allocation")
        graph.add_edge("weight_allocation", "result_eval")

        # ---- 评估后条件边 ----
        graph.add_conditional_edges(
            "result_eval",
            self._route_after_eval,
            {
                "END": END,
                "reflection": "reflection",
            },
        )

        # ---- 反思后条件边 ----
        graph.add_conditional_edges(
            "reflection",
            self._route_after_reflection,
            {
                "model_selection": "model_selection",
                "weight_allocation": "weight_allocation",
            },
        )

        # 编译（带 checkpointer）
        compiled = graph.compile()
        logger("[LangGraph] 图编译成功，7个节点已注册")
        return compiled

    # ============================================================
    # 便捷入口：运行完整流程
    # ============================================================
    def run_pipeline(
        self,
        raw_history: DataFrame,
    ) -> dict[str, Any]:
        """
        便捷函数：初始化State并运行完整预测流程，返回最终State。

        注意：
          - 最终评估（best_situation + 真值对比）由 main.py 在 run_pipeline 返回后自行完成，
            state 中仅存储 raw_history，不存储 future_data。

        Args:
            raw_history: 历史数据（pd.DataFrame / dict / 可转DF的对象，默认512步）

        Returns:
            最终 ForecastAgentState dict（包含所有评估、预测、历史字段）
        """

        # --- 构造初始 State ---
        initial_state: ForecastAgentState = {
            "raw_history": raw_history,
            "thread_ids": {**self.thread_ids},
            "current_round": 1,
        }


        logger("[Pipeline] 启动完整流程")

        try:
            result = self.app.invoke(initial_state)
        except Exception as e:
            raise ValueError(f"[Pipeline] 图执行异常：{e}")
        logger("[Pipeline] 流程成功完成")
        return dict(result)
