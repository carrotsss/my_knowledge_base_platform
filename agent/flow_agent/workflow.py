"""
flow_agent/workflow.py
======================
构建 FlowAgent 的 LangGraph 工作流图。

图结构（线性流水线，支持条件跳过 planner）：
  START → [planner] → retriever → generator → aggregator → END

当 enable_sub_queries=False 时，planner 节点会快速跳过（不调用 LLM）。

通过 astream_events 暴露每个节点的流式事件，
供 SSE 层（flow_agent.py）捕获并推送给前端。
"""

import sys
import os
import logging
from langgraph.graph import StateGraph, START, END

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import MIN_RERANK_SCORE
from .state import FlowAgentState
from .nodes import planner_node, retriever_node, generator_node, aggregator_node

logger = logging.getLogger(__name__)


class FlowAgentGraph:
    """
    FlowAgent 工作流封装。

    使用方式：
        graph = FlowAgentGraph(query="...", session_id="...")
        async for event in graph.stream_run():
            # 处理 LangChain astream_events 事件
            ...
    """

    def __init__(
        self,
        query: str,
        session_id: str = "__default__",
        top_k: int = 20,
        sources: list = None,
        es_mode: str = "both",
        collection_name: str = None,
        graph_workspace: str = None,
        enable_sub_queries: bool = True,
        aggregate_sub_answers: bool = False,
        es_father_index: str = "",
        es_fine_index: str = "",
        min_rerank_score: float = MIN_RERANK_SCORE,
        history: str = "",
        is_casual_chat: bool = False,
        file_id_list: list = None,
        model_name: str = "",
    ):
        self.state: FlowAgentState = FlowAgentState(
            query=query,
            session_id=session_id,
            top_k=top_k,
            sources=sources if sources is not None else ["vector", "es", "graph_rag"],
            es_mode=es_mode,
            es_father_index=es_father_index,
            es_fine_index=es_fine_index,
            collection_name=collection_name,
            graph_workspace=graph_workspace,
            enable_sub_queries=enable_sub_queries,
            aggregate_sub_answers=aggregate_sub_answers,
            min_rerank_score=min_rerank_score,
            history=history,
            is_casual_chat=is_casual_chat,
            file_id_list=file_id_list,
            model_name=model_name,
        )
        self.graph = StateGraph(FlowAgentState)
        self._build_graph()

    def _build_graph(self):
        """注册节点并连线"""
        self.graph.add_node("planner", planner_node)
        self.graph.add_node("retriever", retriever_node)
        self.graph.add_node("generator", generator_node)
        self.graph.add_node("aggregator", aggregator_node)
        # self.graph.add_node("self_eval", self_eval_node)

        # 线性流水线（planner 始终执行，但关闭子查询时不调用 LLM）
        self.graph.add_edge(START, "planner")
        self.graph.add_edge("planner", "retriever")
        self.graph.add_edge("retriever", "generator")
        self.graph.add_edge("generator", "aggregator")
        # self.graph.add_edge("aggregator", "self_eval")
        # self.graph.add_edge("self_eval", END)
        self.graph.add_edge("aggregator", END)

    def compile(self):
        return self.graph.compile()

    async def stream_run(self):
        """
        使用 astream_events 获取所有层级的事件。
        version="v2" 是 LangChain 新版标准事件格式。
        """
        app = self.compile()
        async for event in app.astream_events(
            self.state,
            version="v2",
            stream_subgraphs=True,
        ):
            yield event

    async def async_run(self):
        """直接运行并返回最终状态（不暴露中间事件）"""
        app = self.compile()
        result = await app.ainvoke(self.state)
        return result
