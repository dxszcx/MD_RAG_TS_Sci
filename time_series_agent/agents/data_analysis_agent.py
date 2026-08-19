from __future__ import annotations

# ---- LangChain/LangGraph 组件 ----
try:
    from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
except Exception as e:
    print(f"[错误-导入LangChain消息类型] 错误类型: {type(e).__name__}，详细信息: {e}")
    raise RuntimeError(f"导入LangChain消息类型失败: {e}") from e

try:
    from langchain_core.tools import Tool
except Exception as e:
    print(f"[错误-导入langchain_core.tools.Tool] 错误类型: {type(e).__name__}，详细信息: {e}")
    raise RuntimeError(f"导入langchain_core.tools.Tool失败: {e}") from e

# create_react_agent（LangGraph）
try:
    from langgraph.prebuilt import create_react_agent
except Exception as e:
    print(f"[错误-导入create_react_agent] 错误类型: {type(e).__name__}，详细信息: {e}。\n请先安装: pip install langgraph")
    raise RuntimeError(f"导入create_react_agent失败: {e}") from e



import json, time
from typing import Any, Dict, Optional, List, Union
from datetime import datetime
from pathlib import Path
import pandas as pd
from time_series_agent.utils.logger import logger
from time_series_agent.config.configs import Public_Config,get_llm_instance,DataAnalysisAgent_Config


ANALYSIS_SYSTEM_PROMPT = f"""
你是一位专业的时间序列数据分析专家。

你的职责：对给定的多变量时间序列数据进行**全面的数据分析**，输出**数据特征报告**，不需要提供建模建议。

你的输出将作为模型选择专家的决策依据。模型选择专家会根据你描述的数据特征，自行判断该用什么模型。
因此，你的报告必须：
1. **客观描述数据特征**，不做特征工程建议
2. **明确指出对模型选择有影响的特征**，而不是推荐具体模型
3. **聚焦于"数据是什么样的"**，而非"数据应该怎么处理"

可用工具（自动从缓存读取数据，无需参数）：
- `basic_stats_tool`：获取所有变量的统计概览。
- `trend_analysis_tool`：检测所有变量的趋势方向和强度。
- `seasonality_tool`：检测所有变量的季节性周期和强度。
- `stationarity_tool`：所有变量的ADF平稳性检验。
- `correlation_tool`：分析变量间的相关性。
- `frequency_analysis_tool`：频域分析。
- `time_frequency_tool`：时频域分析。

建议分析顺序：
1. 基本统计概览 → 2. 时域分析（趋势、季节性、平稳性）→ 3. 相关性分析 → 4. 频域、时频域分析 → 5. 综合总结。

输出要求：
- 所有结论必须基于工具返回的实际数据，不得臆造。
- 报告应**客观、具体、可验证**，为后续决策提供充分的事实依据。
- 不要输出JSON，直接输出 Markdown 文本。

{Public_Config["dataset_description"]}

{Public_Config["task_description"]}
"""


class DataAnalysisAgent:
    """
    多变量时序数据分析Agent
    由agent自主调用工具链 → 返回 Markdown 分析报告文本。

    """

    # 实例级缓存：每次 run() 调前设置，7 个 Tool 的内部闭包读取
    _current_df: Optional[pd.DataFrame] = None
    _current_image_dir: Optional[Path] = None
    _input_columns: List[str] = []
    _target_column: str = Public_Config["target_column"]


    def __init__(self):
        # 全局统一 LLM 创建：直接调用，不传参
        self.llm = get_llm_instance()

        self._input_columns = Public_Config["input_columns"]
        self._target_column = Public_Config["target_column"]
        if isinstance(self._target_column, (list, tuple)):
            self._target_column = str(self._target_column[0])

        # --------------------------------------------------------
        # 先导入分析工具函数，再创建 7 个 Tool 闭包（读取 self._current_df / self._current_image_dir）
        # --------------------------------------------------------
        from time_series_agent.utils.data_analysis_tools import (
            basic_stats_tool as _basic_stats_tool_fn,
            trend_analysis_tool as _trend_analysis_tool_fn,
            seasonality_tool as _seasonality_tool_fn,
            stationarity_tool as _stationarity_tool_fn,
            correlation_tool as _correlation_tool_fn,
            frequency_analysis_tool as _frequency_analysis_tool_fn,
            time_frequency_tool as _time_frequency_tool_fn,
        )
        self._basic_stats_tool_fn = _basic_stats_tool_fn
        self._trend_analysis_tool_fn = _trend_analysis_tool_fn
        self._seasonality_tool_fn = _seasonality_tool_fn
        self._stationarity_tool_fn = _stationarity_tool_fn
        self._correlation_tool_fn = _correlation_tool_fn
        self._frequency_analysis_tool_fn = _frequency_analysis_tool_fn
        self._time_frequency_tool_fn = _time_frequency_tool_fn

        self.tools = [
            self._create_basic_stats_tool(),
            self._create_trend_analysis_tool(),
            self._create_seasonality_tool(),
            self._create_stationarity_tool(),
            self._create_correlation_tool(),
            self._create_frequency_analysis_tool(),
            self._create_time_frequency_tool(),
        ]

        # ---- create_react_agent：加载 7 个 Tool + SystemPrompt ----
        self._agent_executor = self._build_agent()

        logger(
            f"DataAnalysisAgent 初始化完成（已注册 {len(self.tools)} 个工具）"
        )

    # ============================================================
    # 构建 Agent
    # ============================================================
    def _build_agent(self):
        try:
            return create_react_agent(
                self.llm,
                tools=self.tools,
                prompt=ANALYSIS_SYSTEM_PROMPT,
            )
        except Exception as e:
            print(f"[错误-DataAnalysisAgent构建Agent] 错误类型: {type(e).__name__}，详细信息: {e}")
            raise RuntimeError(f"DataAnalysisAgent构建Agent失败: {e}") from e


    # ============================================================
    # 7 个 Tool（无参数，内部读取 self._current_df / self._current_image_dir）
    # ============================================================

    def _create_basic_stats_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            return self._basic_stats_tool_fn(self._current_df)

        return Tool(
            name="basic_stats_tool",
            func=_func,
            description="计算所有变量的基本统计量（计数、均值、标准差、最小、四分位、最大、偏度、峰度）。无需参数，自动从缓存读取数据。",
        )

    def _create_trend_analysis_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            return self._trend_analysis_tool_fn(self._current_df)

        return Tool(
            name="trend_analysis_tool",
            func=_func,
            description="检测所有变量的趋势方向和强度（has_trend/direction/strength/slope）。无需参数，自动从缓存读取数据。",
        )

    def _create_seasonality_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            return self._seasonality_tool_fn(self._current_df, max_lag=24)

        return Tool(
            name="seasonality_tool",
            func=_func,
            description="检测所有变量的季节性模式（是否存在、周期长度、强度）。无需参数，自动从缓存读取数据。",
        )

    def _create_stationarity_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            return self._stationarity_tool_fn(self._current_df)

        return Tool(
            name="stationarity_tool",
            func=_func,
            description="对所有变量进行ADF平稳性检验（是否平稳、p值、统计量、临界值）。无需参数，自动从缓存读取数据。",
        )

    def _create_correlation_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            return self._correlation_tool_fn(
                self._current_df,
                input_columns=self._input_columns,
                target_column=self._target_column,
            )

        return Tool(
            name="correlation_tool",
            func=_func,
            description=(
                "分析变量间的相关性，包括输入变量之间以及输入变量与目标变量之间的关系"
                "（Pearson、Spearman、互信息、共线性对、变量聚类等）。无需参数，自动从缓存读取。"
            ),
        )

    def _create_frequency_analysis_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            try:
                # 只分析 input_columns 中存在的列
                cols = [c for c in self._input_columns if c in self._current_df.columns]
                analysis_df = self._current_df[cols] if cols else self._current_df
                image_dir_str = str(self._current_image_dir) if self._current_image_dir else "analysis_images"
                return self._frequency_analysis_tool_fn(
                    analysis_df,
                    column=None,
                    image_dir=image_dir_str,
                )
            except Exception as e:
                logger.error(f"frequency_analysis_tool异常: {e}", exc_info=True)
                return json.dumps({"error": str(e)}, ensure_ascii=False)

        return Tool(
            name="frequency_analysis_tool",
            func=_func,
            description=(
                "多变量频域分析：返回变量频域分析报告。无需参数，自动从缓存读取数据。"
            ),
        )

    def _create_time_frequency_tool(self):
        def _func(*args, **kwargs) -> str:
            if err is not None:
                return err
            try:
                cols = [c for c in self._input_columns if c in self._current_df.columns]
                analysis_df = self._current_df[cols] if cols else self._current_df
                image_dir_str = str(self._current_image_dir) if self._current_image_dir else "analysis_images"
                return self._time_frequency_tool_fn(
                    analysis_df,
                    column=None,
                    image_dir=image_dir_str,
                )
            except Exception as e:
                logger.error(f"time_frequency_tool异常: {e}", exc_info=True)
                return json.dumps({"error": str(e)}, ensure_ascii=False)

        return Tool(
            name="time_frequency_tool",
            func=_func,
            description=(
                "多变量时频域分析：返回变量时频域分析报告。无需参数，自动从缓存读取数据。"
            ),
        )

    # ============================================================
    # 公开入口：run() 
    # ============================================================
    def run(self, cleaned_history: Any) -> str:
        """
        执行数据分析，生成 Markdown 分析报告
        """
        logger("=" * 60)
        logger("DataAnalysisAgent.run 开始执行")
        logger("=" * 60)

        img_path = Path(Public_Config["image_dir"])
        img_path.mkdir(exist_ok=True, parents=True)
        self._current_image_dir = img_path

        # ---------- 1. cleaned_history → DataFrame ----------
        if cleaned_history is None:
            raise ValueError("cleaned_data 为空")

        try:
            if isinstance(cleaned_history, pd.DataFrame):
                cleaned_df = cleaned_history.copy()
            elif isinstance(cleaned_history, dict):
                cleaned_df = pd.DataFrame.from_dict(cleaned_history)
            else:
                cleaned_df = pd.DataFrame(cleaned_history)
        except Exception as e:
            raise ValueError(f"cleaned_data 转 DataFrame 失败: {e}")

        # 同步 input_columns / target_column 为实际存在的列
        actual_inputs = [c for c in self._input_columns if c in cleaned_df.columns]
        if actual_inputs:
            self._input_columns = actual_inputs
        if self._target_column not in cleaned_df.columns:
            raise ValueError("目标列不存在")

        # ---------- 2. 实例级缓存（7个Tool闭包读取）----------
        self._current_df = cleaned_df

        # ---------- 3. 组装用户消息 ----------
        

        user_text = (
            "请对当前多变量时间序列数据进行完整的分析。\n\n"
            "工具会自动从缓存读取数据，无需传参。\n"
            "请依次调用：\n"
            "1. basic_stats_tool - 所有变量的基本统计概览\n"
            "2. trend_analysis_tool - 所有变量的趋势检测\n"
            "3. seasonality_tool - 所有变量的季节性检测\n"
            "4. stationarity_tool - 所有变量的平稳性检验\n"
            "5. correlation_tool - 变量间的相关性分析\n"
            "6. frequency_analysis_tool - 频域分析\n"
            "7. time_frequency_tool - 时频域分析\n\n"
            "最终生成完整的多变量数据分析报告（Markdown格式）"
        )
        user_message = HumanMessage(content=user_text)
        logger(f"user_message: {user_message}")
        
        # ---------- 4. 调用 agent ----------
        try:
            logger("调用 create_react_agent.invoke（DataAnalysisAgent）")
            t0 = time.time()
            result = self._agent_executor.invoke(
                {"messages": [user_message]},
            )
            logger(f"agent.invoke 返回: {result}")
            dt = time.time() - t0
            logger(f"agent.invoke 完成，耗时 {dt:.2f}s")

            all_msgs = result["messages"]
            if not all_msgs:
                raise RuntimeError("agent.invoke 返回为空，无法获取分析报告内容")

            final_message = all_msgs[-1]
            if hasattr(final_message, "content") and final_message.content:
                report_content = final_message.content
            else:
                report_content = str(final_message)
            logger(f"数据分析报告: {report_content}")
            if isinstance(report_content, list):
                text_parts = []
                for item in report_content:
                    if isinstance(item, dict) and item["type"] == "text":
                        text_parts.append(item["text"])
                    elif isinstance(item, str):
                        text_parts.append(item)
                report_content = "\n".join(text_parts)

            if not report_content or not report_content.strip():
                report_content = "⚠️ Agent 返回了空内容。"

        except Exception as e:
            logger.exception(f"DataAnalysisAgent 执行失败: {e}")
            raise RuntimeError(f"数据分析Agent执行失败: {type(e).__name__}: {e}") from e

        
        # ★ 对目标变量序列进行单变量时序分析，生成 history_target_analysis
        history_target_analysis_results = {}
        history_target_analysis_summary = ""
        try:
            from time_series_agent.utils.data_analysis_tools import (
                single_variable_time_series_analyzer,
                _generate_narrative_summary,
            )
            target_col = self._target_column
            if target_col in cleaned_df.columns:
                analysis_df = cleaned_df[[target_col]]
                history_target_analysis_results = single_variable_time_series_analyzer(
                    analysis_df, column=target_col
                )
                history_target_analysis_summary = _generate_narrative_summary(
                    history_target_analysis_results
                )
                logger(f"历史目标变量序列分析完成：{history_target_analysis_summary}")
            else:
                logger(f"目标列 {target_col} 不在数据中，跳过目标序列分析")
        except Exception as e:
            raise RuntimeError(f"历史目标序列分析失败: {e}")

        # ★ 返回报告 + 结构化历史目标序列分析
        return {
            "history_analysis_report": report_content,
            "history_target_analysis": {
                "history_target_analysis_results": history_target_analysis_results,
                "history_target_analysis_summary": history_target_analysis_summary,
            },
        }