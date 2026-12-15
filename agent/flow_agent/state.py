"""
flow_agent/state.py
===================
定义 FlowAgent 工作流的全局状态结构。

状态流转：
  planner → retriever → generator → aggregator
"""

from typing import List, Dict, Any, TypedDict


class FlowAgentState(TypedDict, total=False):
    """
    FlowAgent 全局状态

    字段说明:
      query:           用户原始问题
      session_id:      会话标识（前端传入，用于追踪）
      top_k:           每个子查询的检索数量
      sources:         检索来源列表 ['vector', 'es', 'graph_rag']
      es_mode:         ES 检索模式 father / fine
      collection_name: Qdrant collection 名称

      sub_queries:     planner 生成的子查询列表
      plan_summary:    planner 对问题的分析摘要

      search_results:  retriever 汇总后的检索结果（去重 + 排序）
      source_stats:    各来源命中数量统计

      context:         generator 拼接后的 LLM 上下文文本
      answer_stream:   generator 流式输出的完整回答文本（逐步累积）
      citations:       从回答中提取的引用编号列表
      all_sources:     所有来源文件列表（供前端展示）

      error:           错误信息（如有）
    """

    # ── 输入 ──
    query: str
    session_id: str
    top_k: int
    sources: List[str]
    es_mode: str
    es_father_index: str
    es_fine_index: str
    collection_name: str
    graph_workspace: str
    enable_sub_queries: bool  # 是否启用子查询拆解（planner 节点）
    aggregate_sub_answers: bool  # 是否开启子查询分搜分答+汇总模式
    min_rerank_score: float  # 提示词上下文最低 rerank 分数阈值
    history: str  # 历史会话记录（前端传入，超过3000字时自动摘要）
    is_casual_chat: bool  # 统一意图识别：是否为闲聊（闲聊走相同 SSE 结构，但跳过检索）
    file_id_list: List[str]  # 用户可访问的文件 ID 白名单（None=不过滤；空列表=无任何权限；graph_rag 结果不参与过滤）
    model_name: str  # LLM 模型名（空=用默认配置；支持 DeepSeek-V4-Flash / Qwen3.6-27B-FP8）

    # ── planner 输出 ──
    sub_queries: List[str]
    plan_summary: str
    rewritten_query: str  # 结合历史改写后的独立问题（用于检索与重排；无历史或改写失败时等于原问题）
    sub_queries_disabled: bool  # 标记子查询是否被关闭

    # ── retriever 输出 ──
    search_results: List[Dict[str, Any]]
    source_stats: Dict[str, int]
    elapsed_seconds: float

    # ── generator 输出 ──
    context: str
    context_sources: List[Dict[str, Any]]  # context 的 file_index → 文件信息映射（单一编号来源，供 SSE 层与 aggregator 统一使用）
    answer_stream: str
    citations: List[int]
    all_sources: List[Dict[str, Any]]
    sub_answers: List[Dict[str, Any]]  # 分答模式下的子答案列表 [{sub_query, answer, context}]

    # ── 自评结果 ──
    self_eval: Dict[str, Any]

    # ── 异常 ──
    error: str
