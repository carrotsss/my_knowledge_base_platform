"""
flow_agent/nodes.py
===================
FlowAgent 工作流的四个核心节点：

  planner_node   → 分析用户问题，生成子查询列表
  retriever_node → 并发检索知识库，汇总去重结果
  generator_node → 构建上下文，流式调用 LLM 生成带引用的回答
  aggregator_node→ 合成最终报告（含回答 + 引用文档列表）
"""

import sys
import os
import re
import json
import time
import asyncio
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

# 确保项目根目录在 sys.path
# 当前文件位于 agent/flow_agent/nodes.py，需向上两级到达项目根目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY, MIN_RERANK_SCORE
from .state import FlowAgentState

logger = logging.getLogger(__name__)

# ─── 图片文件基础路径 ─────────────────────────────────────────────────────────────
# ES 召回结果中 content_struct 的 image 类型条目包含 image_source 字段，
# 图片物理文件存放在: {IMAGE_BASE_DIR}\{doc_name去后缀}\images\{image_source}
IMAGE_BASE_DIR = os.path.join(_PROJECT_ROOT, "rag", "category_chunk", "temp")


# ─── LLM 实例管理（支持动态模型切换） ───────────────────────────────────────────

# 模型注册表：模型名 → 部署地址 + 参数差异
# Qwen 系列思考开关用 enable_thinking，DeepSeek 用 thinking
MODEL_REGISTRY = {
    "Qwen38-27B": {
        "base_url": "http://10.20.2.21:9002/v1/",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "DeepSeek-V4-Flash": {
        "base_url": "http://10.20.2.11:8004/v1/",
        "extra_body": {"chat_template_kwargs": {"thinking": False}},
    },
    "Qwen3.6-27B-FP8": {
        "base_url": "http://10.20.2.11:8006/v1/",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}


def _create_llm(model_name: str) -> ChatOpenAI:
    """按模型名创建 ChatOpenAI 实例（自动匹配 base_url 和思考开关参数）"""
    cfg = MODEL_REGISTRY.get(model_name)
    if cfg:
        return ChatOpenAI(
            model=model_name,
            openai_api_key=LLM_API_KEY or "EMPTY",
            openai_api_base=cfg["base_url"],
            temperature=0.01,
            max_tokens=8192,
            timeout=600.0,
            streaming=True,
            seed=42,
            extra_body=cfg["extra_body"],
        )
    # 未注册的模型：用默认 base_url，尝试 thinking 参数（兼容 DeepSeek 系列）
    logger.warning(f"[LLM] 模型 '{model_name}' 未注册，使用默认地址和参数")
    return ChatOpenAI(
        model=model_name,
        openai_api_key=LLM_API_KEY or "EMPTY",
        openai_api_base=LLM_BASE_URL,
        temperature=0.01,
        max_tokens=8192,
        timeout=600.0,
        streaming=True,
        seed=42,
        extra_body={"chat_template_kwargs": {"thinking": False}},
    )


# 默认实例（全局复用）
llm = _create_llm(LLM_MODEL_NAME)

# 按模型名缓存的实例池
_llm_cache: Dict[str, ChatOpenAI] = {LLM_MODEL_NAME: llm}


def get_llm(model_name: str = "") -> ChatOpenAI:
    """
    获取 LLM 实例：
    - 空或等于默认模型 → 返回全局默认实例
    - 已缓存 → 直接返回
    - 新模型 → 创建并缓存
    """
    if not model_name or model_name == LLM_MODEL_NAME:
        return llm
    if model_name not in _llm_cache:
        _llm_cache[model_name] = _create_llm(model_name)
        logger.info(f"[LLM] 创建新实例: model={model_name}, "
                    f"base_url={MODEL_REGISTRY.get(model_name, {}).get('base_url', LLM_BASE_URL)}")
    return _llm_cache[model_name]


# ─── 节点 1: planner ────────────────────────────────────────────────────────────

REWRITE_PROMPT = """你是一个查询改写助手。请结合历史对话，将用户当前问题中的指代、省略补全为独立完整的问题。

要求：
- 例如历史正在讨论"中国人口"，用户问"美国呢"，应改写为"美国人口是多少"
- 当前问题本身完整独立（无指代、无省略）时，原样返回原问题
- 只补全当前问题缺失的信息，不要引入历史中的其他话题，不要回答问题
- 只输出改写后的问题本身，不要任何解释

历史对话：
{history}

用户当前问题：{query}

改写后的独立问题："""


SUBQUERY_PROMPT = """你是一个智能检索规划器。你的任务是将用户的问题拆解为适合在知识库中检索的子查询。

要求：
1. 分析用户问题的核心意图和关键维度
2. 如果问题需要分解为多个子查询，就生成 1-3 个子查询，每个子查询聚焦问题的一个维度
3. 子查询应该具体、明确，适合向量检索和关键词匹配
4. 如果问题本身已经足够清晰简单，也可以只返回原问题，没有必要非要生成子查询

请严格以 JSON 格式输出，不要包含其他内容：
{{
  "analysis": "对问题的简要分析（50字以内）",
  "sub_queries": ["子查询1", "子查询2", ...]
}}

用户问题：{query}
"""


async def _planner_llm_text(prompt: str, model_name: str = "") -> str:
    """流式调用 LLM 并收集完整文本输出（支持动态模型切换）"""
    _llm = get_llm(model_name)
    chunks = []
    async for chunk in _llm.astream(
            [HumanMessage(content=prompt)],
            config={"metadata": {"node": "planner"}},
    ):
        if hasattr(chunk, "content") and chunk.content:
            chunks.append(chunk.content)
    return "".join(chunks).strip()


async def planner_node(state: FlowAgentState) -> dict:
    """
    第一步：历史查询改写——只要 history 非空就执行，不受任何参数控制
    第二步：子查询分解——由 enable_sub_queries 参数决定，基于改写后的问题
    无历史且子查询关闭时，两步都不需要，直接跳过。
    输出写入 state: rewritten_query, sub_queries, plan_summary
    """
    query = state["query"]
    enable_sub_queries = state.get("enable_sub_queries", True)
    raw_history = (state.get("history", "") or "").strip()
    model_name = state.get("model_name", "")

    # 无历史且子查询关闭：没有需要 LLM 的工作，直接跳过
    if not raw_history and not enable_sub_queries:
        logger.info(f"[planner] 无历史且子查询已关闭，跳过分析: '{query[:60]}...'")
        return {
            "rewritten_query": query,
            "sub_queries": [query],
            "plan_summary": "直接检索（子查询已关闭）",
            "sub_queries_disabled": True,
        }

    rewritten_query = query
    plan_timing = {"rewrite_s": 0.0, "subquery_s": 0.0}

    # ── 第一步：历史查询改写（raw_history 非空即执行） ──
    if raw_history:
        history_display = raw_history[-2500:] + "..." if len(raw_history) > 2500 else raw_history
        logger.info(f"[planner] 注入历史对话上下文: {len(raw_history)} 字")
        _t = time.perf_counter()
        try:
            content = await _planner_llm_text(REWRITE_PROMPT.format(history=history_display, query=query), model_name)
            rewritten = content.strip().strip('"“”').strip()
            if rewritten:
                rewritten_query = rewritten
        except Exception as e:
            logger.warning(f"[planner] 改写失败，使用原问题: {e}")
        plan_timing["rewrite_s"] = round(time.perf_counter() - _t, 3)
        logger.info(f"[planner] 改写: '{query}' → '{rewritten_query}' (耗时={plan_timing['rewrite_s']}s)")

    from ._result_registry import result_sinks
    _sink = result_sinks.get(state.get("session_id", "__default__"))
    if _sink is not None:
        _sink.setdefault("timing", {})["planner"] = plan_timing

    # ── 第二步：子查询分解（enable_sub_queries 参数决定，基于改写后的问题） ──
    if not enable_sub_queries:
        return {
            "rewritten_query": rewritten_query,
            "sub_queries": [rewritten_query],
            "plan_summary": "仅改写（子查询已关闭）",
            "sub_queries_disabled": True,
        }

    _t = time.perf_counter()
    try:
        content = await _planner_llm_text(SUBQUERY_PROMPT.format(query=rewritten_query), model_name)
        plan_timing["subquery_s"] = round(time.perf_counter() - _t, 3)
        json_match = re.search(r'\{[\s\S]*\}', content)
        parsed = json.loads(json_match.group()) if json_match else {}

        sub_queries = parsed.get("sub_queries") or [rewritten_query]
        plan_summary = (parsed.get("analysis") or "").strip()
        logger.info(f"[planner] 子查询分解完成: {len(sub_queries)} 个 (耗时={plan_timing['subquery_s']}s)")

        return {
            "rewritten_query": rewritten_query,
            "sub_queries": sub_queries,
            "plan_summary": plan_summary,
            "sub_queries_disabled": False,
        }

    except Exception as e:
        plan_timing["subquery_s"] = round(time.perf_counter() - _t, 3)
        logger.warning(f"[planner] 子查询分解失败，使用改写后的问题检索: {e}")
        return {
            "rewritten_query": rewritten_query,
            "sub_queries": [rewritten_query],
            "plan_summary": "直接检索（分解失败）",
            "sub_queries_disabled": False,
        }


# ─── 文件分组与引用编号工具 ──────────────────────────────────────────────────────

def _file_key_norm(item: dict) -> str:
    """统一文件分组键：规范化文件名（ES 路带 file_id 而 vector 路可能没有，用文件名最稳）"""
    sf = (item.get("source_file", "") or item.get("doc_name", "") or "").strip().lower()
    return f"name:{sf}"


def _group_results_by_file(results: List[Dict]) -> List[Dict]:
    """
    按文件聚合排序：文件按其最高 rerank 分数降序排列，同文件的块连续放置（块间保持原顺序）。
    使 context 中同一文件的内容相邻，[参考N] 编号更贴近引用出现顺序。
    """
    if len(results) <= 1:
        return results
    groups: Dict[str, List[Dict]] = {}
    best_score: Dict[str, float] = {}
    for item in results:
        key = _file_key_norm(item)
        groups.setdefault(key, []).append(item)
        score = item.get("rerank_score", 0) or item.get("score", 0) or 0
        if key not in best_score or score > best_score[key]:
            best_score[key] = score
    ordered_keys = sorted(groups.keys(), key=lambda k: best_score.get(k, 0), reverse=True)
    merged: List[Dict] = []
    for key in ordered_keys:
        merged.extend(groups[key])
    return merged


def _file_first_appearance_map(results: list) -> List[Dict]:
    """
    按结果列表中文件首次出现顺序构建 file_index → 文件信息映射。
    必须与 build_context_from_results 基于同一份结果（精选后）调用，
    保证编号与 context 头部 [参考N：文件名] 完全一致（单一编号来源）。
    """
    file_key_to_index: Dict[str, int] = {}
    sources: List[Dict] = []
    next_index = 1
    for item in results:
        sf = item.get("source_file", "")
        if not sf:
            continue
        key = _file_key_norm(item)
        if key not in file_key_to_index:
            file_key_to_index[key] = next_index
            sources.append({
                "file_index": next_index,
                "source_file": sf,
                "file_id": item.get("file_id", ""),
                "source_type": item.get("source_type", ""),
                "content_preview": (item.get("content", "") or item.get("text", ""))[:200],
                "score": round(item.get("rerank_score", 0) or item.get("score", 0), 4),
            })
            next_index += 1
    return sources


def _filter_results_by_file_id(results: List[Dict], file_id_list) -> List[Dict]:
    """
    重排后的文件权限过滤（file_id 白名单）。
    - file_id_list 为 None：未启用权限，原样返回
    - 空列表：无任何权限，非图谱条目全部过滤
    - graph_rag 条目不参与过滤
    - 非图谱条目 file_id 为空视为无权限（数据异常，计数告警）
    """
    if file_id_list is None:
        return results
    allowed = {str(f) for f in file_id_list}

    logger.info("#####################################")
    logger.info("允许的file id 如下：")
    logger.info(allowed)

    logger.info("召回的file id 如下：")
    logger.info(results)
    logger.info("#####################################")

    kept: List[Dict] = []
    dropped = 0
    empty_id = 0
    for r in results:
        if r.get("source_type") == "graph_rag":
            kept.append(r)
            continue
        fid = str(r.get("file_id", "") or "")
        if fid and fid in allowed:
            kept.append(r)
        else:
            dropped += 1
            if not fid:
                empty_id += 1
    graph_kept = sum(1 for r in kept if r.get("source_type") == "graph_rag")
    logger.info(f"[权限过滤] file_id 白名单 {len(allowed)} 个: {len(results)} 条 → 保留 {len(kept)}（含图谱 {graph_kept}），"
                f"过滤 {dropped}（其中 file_id 为空 {empty_id}）")
    return kept


# ─── 节点 2: retriever ──────────────────────────────────────────────────────────

async def _search_single_query(
        query: str, sub_query: str,
        recall_k_vector: int, recall_k_es: int,
        collection_name: str,
        es_mode: str, es_father_index: str, es_fine_index: str,
        do_vector: bool, do_es: bool, do_graph: bool,
        graph_workspace: str,
        top_k: int,
) -> Dict[str, Any]:
    """
    分答汇总模式：为单个子查询执行完整的检索 + 后处理管线。
    返回 {results, source_stats, graph_items}。
    """
    from rag.rerank.unified_search_service import rerank_results, balance_source_results, apply_mmr

    # ── 并发执行三路检索 ──
    tasks = []
    task_labels = []
    if do_vector:
        async def _v():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: _do_vector_search(sub_query, recall_k_vector, collection_name))
        tasks.append(_v()); task_labels.append("vector")
    if do_es:
        async def _e():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: _do_es_search(sub_query, recall_k_es, es_mode, es_father_index, es_fine_index))
        tasks.append(_e()); task_labels.append("es")
    if do_graph:
        async def _g():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: _do_graph_search(sub_query, graph_workspace))
        tasks.append(_g()); task_labels.append("graph_rag")

    results_list = await asyncio.gather(*tasks, return_exceptions=True)

    # ── 收集结果 ──
    es_items, vector_items, graph_items = [], [], []
    source_stats: Dict[str, int] = {}
    for label, res in zip(task_labels, results_list):
        if isinstance(res, Exception):
            logger.warning(f"[search_single] {label} 失败: {res}")
            continue
        items = res.get("items", [])
        for k, v in res.get("stats", {}).items():
            source_stats[k] = source_stats.get(k, 0) + v
        if label == "es": es_items.extend(items)
        elif label == "vector": vector_items.extend(items)
        elif label == "graph_rag": graph_items.extend(items)

    # ── 合并所有结果（不去重，排序完全交给重排模型） ──
    all_results: List[Dict] = []
    all_results.extend(es_items)
    all_results.extend(vector_items)

    # ── 重排 ──
    reranked = rerank_results(query=query, results=all_results, top_k=top_k) if all_results else []

    # ── MMR 多样性（暂时停用，恢复时取消注释） ──
    # if len(reranked) <= 60 and len(reranked) > top_k:
    #     reranked = apply_mmr(reranked, top_k=top_k, query=query, lambda_param=0.7)
    # elif len(reranked) > 60:
    #     reranked = reranked[:top_k]

    # ── 配额平衡（暂时停用，恢复时取消注释） ──
    # final_results = balance_source_results(reranked, top_k=top_k, exclude_graph=True) if reranked else []
    final_results = reranked[:top_k] if reranked else []

    # ── 图谱追加 ──
    if graph_items:
        final_results.extend(graph_items[:20])

    # 统计来源分布
    final_source_stats: Dict[str, int] = {}
    for r in final_results:
        src = r.get("source_type", "unknown")
        final_source_stats[src] = final_source_stats.get(src, 0) + 1

    return {
        "results": final_results,
        "source_stats": source_stats,
        "final_source_stats": final_source_stats,
        "graph_count": len(graph_items),
    }

async def retriever_node(state: FlowAgentState) -> dict:
    """
    使用子查询列表并发检索知识库，汇总去重后返回。
    输出写入 state: search_results, source_stats, elapsed_seconds

    流程：
    1. 直接调用 vector_search / es_search（绕过 svc_search 的截取逻辑）
    2. 直接调用 graph_rag 检索
    3. 合并所有结果，去重
    4. 统一重排（rerank_results）+ 配额平衡（balance_source_results）
    """
    # ── 闲聊模式：跳过知识库检索 ──
    if state.get("is_casual_chat", False):
        logger.info("[retriever] 闲聊模式，跳过知识库检索")
        return {
            "search_results": [],
            "source_stats": {},
            "final_source_stats": {},
            "elapsed_seconds": 0,
        }
    sub_queries = state.get("sub_queries", [state["query"]])
    top_k = state.get("top_k") or 20  # 处理 None 的情况
    sources = state.get("sources") or ["vector", "es", "graph_rag"]
    es_mode = state.get("es_mode", "both")
    es_father_index = state.get("es_father_index", "")
    es_fine_index = state.get("es_fine_index", "")
    collection_name = state.get("collection_name")
    graph_workspace = state.get("graph_workspace")

    logger.info(f"[retriever] 开始检索，top_k={top_k}, 子查询数: {len(sub_queries)}, sources: {sources}")

    from rag.rerank.unified_search_service import rerank_results, balance_source_results, apply_mmr

    # ── 分答汇总模式：每个子查询独立检索，结果合并 ──
    aggregate_mode = state.get("aggregate_sub_answers", False)
    if aggregate_mode and len(sub_queries) > 1:
        logger.info(f"[retriever] 分答汇总模式：{len(sub_queries)} 个子查询独立检索")
        start_time = time.perf_counter()

        query_length = len(state["query"])
        recall_multiplier = 3 if query_length <= 30 else 5
        recall_k_vector = max(top_k * recall_multiplier, 20)
        recall_k_es = max(top_k * (recall_multiplier + 1), 30)

        do_vector = "vector" in sources
        do_es = "es" in sources
        do_graph = "graph_rag" in sources

        # 并发执行所有子查询的检索
        sq_tasks = [
            _search_single_query(
                query=state.get("rewritten_query") or state["query"], sub_query=sq,
                recall_k_vector=recall_k_vector, recall_k_es=recall_k_es,
                collection_name=collection_name,
                es_mode=es_mode, es_father_index=es_father_index, es_fine_index=es_fine_index,
                do_vector=do_vector, do_es=do_es, do_graph=do_graph,
                graph_workspace=graph_workspace,
                top_k=top_k,
            )
            for sq in sub_queries
        ]
        sq_results_list = await asyncio.gather(*sq_tasks, return_exceptions=True)

        # 合并所有子查询的结果（不去重，直接拼接）
        all_results: List[Dict[str, Any]] = []
        total_source_stats: Dict[str, int] = {}
        final_source_stats: Dict[str, int] = {}

        for sq_idx, sq_res in enumerate(sq_results_list):
            if isinstance(sq_res, Exception):
                logger.warning(f"[retriever] 子查询 {sq_idx+1} 检索失败: {sq_res}")
                continue
            all_results.extend(sq_res.get("results", []))
            # 累加来源统计
            for k, v in sq_res.get("source_stats", {}).items():
                total_source_stats[k] = total_source_stats.get(k, 0) + v
            for k, v in sq_res.get("final_source_stats", {}).items():
                final_source_stats[k] = final_source_stats.get(k, 0) + v

        elapsed = time.perf_counter() - start_time
        logger.info(f"[retriever] 分答模式合并完成: {len(all_results)} 条结果（不去重）, 耗时 {elapsed:.1f}s")

        # 权限过滤：合并后按 file_id 白名单过滤（graph_rag 条目跳过）
        all_results = _filter_results_by_file_id(all_results, state.get("file_id_list"))

        # 跨子查询合并后按文件聚合：文件按最高分排序、同文件块连续
        all_results = _group_results_by_file(all_results)

        return {
            "search_results": all_results,
            "source_stats": total_source_stats,
            "final_source_stats": final_source_stats,
            "elapsed_seconds": round(elapsed, 2),
        }

    start_time = time.perf_counter()
    all_results: List[Dict[str, Any]] = []
    graph_items: List[Dict[str, Any]] = []  # graph_rag 结果单独存放，不参与重排
    total_source_stats: Dict[str, int] = {}

    # 动态召回量：根据查询复杂度分级（简单/中等 ≤30字 → *3，复杂 >30字 → *5）
    query_length = len(state["query"])
    if query_length <= 30:
        recall_multiplier = 3   # 简单和中等查询统一 *3
    else:
        recall_multiplier = 5   # 复杂查询 *5
    recall_k_vector = max(top_k * recall_multiplier, 20)
    recall_k_es = max(top_k * (recall_multiplier + 1), 30)
    logger.info(f"[retriever] 查询复杂度: len={query_length}, multiplier={recall_multiplier}, "
                f"recall_k_vector={recall_k_vector}, recall_k_es={recall_k_es}")
    # graph_rag 返回全部，不需要 recall_k

    # 分离各来源
    do_vector = "vector" in sources
    do_es = "es" in sources
    do_graph = "graph_rag" in sources

    # ── 并发检索所有来源 ──
    async def _search_vector(sq: str):
        """向量检索（直接调用，不经过 svc_search）"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: _do_vector_search(sq, recall_k_vector, collection_name)
        )

    async def _search_es(sq: str):
        """ES 检索（直接调用，不经过 svc_search）"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: _do_es_search(sq, recall_k_es, es_mode, es_father_index, es_fine_index)
        )

    async def _search_graph(sq: str):
        """图谱检索"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: _do_graph_search(sq, graph_workspace)
        )

    # 构建所有检索任务
    tasks = []
    task_labels = []
    retriever_timing = []  # 各路检索耗时细分（写 sink 供 API 层汇总）
    for sq in sub_queries:
        if do_vector:
            tasks.append(_search_vector(sq))
            task_labels.append(("vector", sq))
        if do_es:
            tasks.append(_search_es(sq))
            task_labels.append(("es", sq))
        if do_graph:
            tasks.append(_search_graph(sq))
            task_labels.append(("graph_rag", sq))

    # 并发执行
    results_list = await asyncio.gather(*tasks, return_exceptions=True)

    # 汇总结果（不去重：es + vector 直接合并，重复内容由重排模型统一排序处理）
    logger.info("=" * 100)
    logger.info("[retriever] 汇总结果: es + vector 直接合并（不去重），graph_rag 单独存放")

    for (label, sq), res in zip(task_labels, results_list):
        if isinstance(res, Exception):
            logger.warning(f"[retriever] {label} 子查询检索失败: {res}")
            continue

        items = res.get("items", [])
        stats = res.get("stats", {})

        # 收集各路耗时细分（_do_es_search/_do_vector_search 返回的 timing 字段）
        src_timing = res.get("timing")
        if src_timing:
            retriever_timing.append({"source": label[0], "query": sq[:50], **src_timing})

        # 累加来源统计
        for k, v in stats.items():
            total_source_stats[k] = total_source_stats.get(k, 0) + v

        src_name = label[0] if isinstance(label, tuple) else label
        logger.info(f"▶ 收集来源: {src_name}, 子查询: '{sq[:50]}', 返回 {len(items)} 条")

        # 过滤无内容条目（其余全部保留，交给 rerank 排序）
        if src_name == "graph_rag":
            for item in items:
                if item.get("content") or item.get("text"):
                    graph_items.append(item)
        else:
            for item in items:
                if item.get("content") or item.get("text"):
                    all_results.append(item)

    logger.info(f"  → 合计: es+vector {len(all_results)} 条（未去重）, graph_rag {len(graph_items)} 条")

    elapsed = time.perf_counter() - start_time
    logger.info("=" * 100)
    logger.info(f"[retriever] 召回完成: {len(all_results)} 条（未去重）+ {len(graph_items)} 条图谱, 原始来源: {total_source_stats}")

    # ── 打印召回结果详细表格 ──
    if all_results:
        logger.info("=" * 120)
        logger.info(f"{'序号':>4} | {'来源':>10} | {'分数':>8} | {'文档/实体名':<40} | 内容预览")
        logger.info("-" * 120)
        for idx, item in enumerate(all_results, 1):
            src_type = item.get("source_type", "?")
            score = item.get("score", 0) or item.get("rerank_score", 0) or 0
            source_file = item.get("source_file", "") or item.get("doc_name", "")
            content = (item.get("content", "") or item.get("text", ""))[:60].replace("\n", " ")
            logger.info(f"{idx:>4} | {src_type:>10} | {score:>8.4f} | {source_file:<40} | {content}")
        logger.info("=" * 120)

    # ── 统一重排（graph_rag 不参与，排序完全由重排模型决定） ─────────────────────
    # 优先用改写后的独立问题重排（多轮对话下原始问题可能残缺），无改写时回退原问题
    rerank_query = state.get("rewritten_query") or state["query"]
    effective_top_k = top_k

    # Step 1: 统一重排（仅 vector + es 参与 TEI rerank，graph_rag 已分离）
    logger.info(f"[retriever] 开始统一重排，共 {len(all_results)} 条结果（不含 graph_rag），effective_top_k={effective_top_k}")
    _t_rerank = time.perf_counter()
    reranked = rerank_results(query=rerank_query, results=all_results, top_k=effective_top_k)
    rerank_timing = {"rerank_s": round(time.perf_counter() - _t_rerank, 3), "rerank_count": len(all_results)}
    logger.info(f"[retriever] 统一重排耗时={rerank_timing['rerank_s']}s（{len(all_results)} 条）")

    # 权限过滤：重排后、截断前（被滤掉的不占 top_k 名额；graph_rag 随后单独追加不受影响）
    reranked = _filter_results_by_file_id(reranked, state.get("file_id_list"))

    # Step 1.8: MMR 多样性选择（暂时停用，恢复时取消注释）
    # if len(reranked) <= 60 and len(reranked) > effective_top_k:
    #     reranked = apply_mmr(reranked, top_k=effective_top_k, query=rerank_query, lambda_param=0.7)
    # elif len(reranked) > 60:
    #     logger.info(f"[retriever] 结果数 {len(reranked)} > 60，跳过 MMR 直接截断")

    # Step 2: 配额平衡（暂时停用，恢复时取消注释）
    # final_results = balance_source_results(reranked, top_k=effective_top_k, exclude_graph=True)
    final_results = reranked[:effective_top_k]

    # 同文件块聚合：文件按最高分排序、同文件块连续（graph_rag 随后追加在末尾）
    final_results = _group_results_by_file(final_results)

    # Step 3: 将 graph_rag 结果追加到末尾（不占 top_k 名额，最多 20 条）
    if graph_items:
        graph_limit = 20
        graph_to_append = graph_items[:graph_limit]
        final_results.extend(graph_to_append)
        if len(graph_items) > graph_limit:
            logger.info(f"[retriever] 图谱结果截断: {len(graph_items)} → {graph_limit} 条（超出上限）")
        logger.info(f"[retriever] 追加 {len(graph_to_append)} 条图谱结果到末尾（不占 top_k 名额）")

    logger.info(f"[retriever] 统一重排+平衡完成，最终 {len(final_results)} 条结果（top_k={effective_top_k} + graph={len(graph_items)}）")

    # ── 打印重排后的最终结果表格 ──
    if final_results:
        logger.info("=" * 130)
        logger.info(f"{'最终序号':>6} | {'来源':>10} | {'重排分':>8} | {'原始分':>8} | {'文档/实体名':<40} | 内容预览")
        logger.info("-" * 130)
        for idx, item in enumerate(final_results, 1):
            src_type = item.get("source_type", "?")
            rerank_score = item.get("rerank_score", 0) or 0
            orig_score = item.get("rerank_score_original", 0) or item.get("score", 0) or 0
            source_file = item.get("source_file", "") or item.get("doc_name", "")
            content = (item.get("content", "") or item.get("text", ""))[:50].replace("\n", " ")
            logger.info(f"{idx:>6} | {src_type:>10} | {rerank_score:>8.4f} | {orig_score:>8.4f} | {source_file:<40} | {content}")
        logger.info("=" * 130)

    # 统计最终来源分布
    final_source_stats = {}
    for r in final_results:
        src = r.get("source_type", "unknown")
        final_source_stats[src] = final_source_stats.get(src, 0) + 1
    logger.info(f"[retriever] 最终来源分布: {final_source_stats}")

    # 写入耗时统计（供 SSE 层 END 前汇总输出）
    from ._result_registry import result_sinks
    _sink = result_sinks.get(state.get("session_id", "__default__"))
    if _sink is not None:
        _sink_timing = _sink.setdefault("timing", {})
        _sink_timing["retriever"] = {
            "total_s": round(elapsed, 2),
            "searches": retriever_timing,   # 每路每子查询的细分
            **rerank_timing,                # rerank_s / rerank_count
        }

    return {
        "search_results": final_results,
        "source_stats": total_source_stats,
        "final_source_stats": final_source_stats,
        "elapsed_seconds": round(elapsed, 2),
    }


def _do_vector_search(query: str, recall_k: int, collection_name: str) -> dict:
    """执行向量检索，返回统一格式的结果（timing 携带耗时）"""
    from rag.search.vector_search_service import search as vector_search

    _t0 = time.perf_counter()
    try:
        result = vector_search(
            query=query,
            collection_name=collection_name,
            strategy="fusion",
            use_llm=False,        # 开启 LLM 查询重写，多角度召回
            top_k=recall_k,
            kw_method="combine",  # LLM + jieba 融合关键词提取
        )
        vec_wall = round(time.perf_counter() - _t0, 4)

        if result.get("code") != 200:
            logger.warning(f"[retriever] 向量检索失败: {result.get('error')}")
            return {"items": [], "stats": {"vector": 0}}

        data = result.get("data", {})
        items = data.get("results", [])
        for r in items:
            r["source_type"] = "vector"
            r["score"] = r.get("score") or 0  # 确保 score 非 None

        logger.info(f"[retriever] 向量检索返回 {len(items)} 条, 耗时={vec_wall}s")
        return {"items": items, "stats": {"vector": len(items)}, "timing": {"vector_wall": vec_wall}}

    except Exception as e:
        logger.error(f"[retriever] 向量检索异常: {e}")
        return {"items": [], "stats": {"vector": 0}}


def _do_es_search(query: str, recall_k: int, es_mode: str, es_father_index: str = "", es_fine_index: str = "") -> dict:
    """执行 ES 检索，返回统一格式的结果（timing 字段携带 ES 内部细分耗时）"""
    from rag.es.es_search_service import search as es_search

    _t0 = time.perf_counter()
    try:
        result = es_search(
            query=query,
            mode=es_mode,
            top_k=recall_k,
            context_profile="medium",
            use_rerank=False,   # 不在 ES 内部重排
            skip_select=True,   # 跳过选块，返回全部召回结果
            father_index=es_father_index,
            fine_index=es_fine_index,
        )
        es_wall = round(time.perf_counter() - _t0, 4)

        if result.get("code") != 200:
            logger.warning(f"[retriever] ES 检索失败: {result.get('error')}")
            return {"items": [], "stats": {"es": 0}}

        data = result.get("data", {})
        items = data.get("results", [])
        for r in items:
            r["source_type"] = "es"
            # 统一文本字段
            r["content"] = r.get("content_text", "") or r.get("summary", "")
            r["text"] = r.get("content_text", "") or r.get("summary", "")
            r["source_file"] = r.get("doc_name", "")
            r["score"] = r.get("score") or 0  # 确保 score 非 None

        # ES 内部细分耗时（embed_query / fine_recall / fine_aggregate / fine_mget_father / both_*_total / total）
        es_timing = data.get("timing", {})
        es_timing["wall"] = es_wall
        logger.info(f"[retriever] ES 检索返回 {len(items)} 条, 耗时={es_wall}s, 细分={es_timing}")
        return {"items": items, "stats": {"es": len(items)}, "timing": {"es": es_timing}}

    except Exception as e:
        logger.error(f"[retriever] ES 检索异常: {e}")
        return {"items": [], "stats": {"es": 0}}


def _do_graph_search(query: str, graph_workspace: str) -> dict:
    """执行图谱检索，返回统一格式的结果"""
    from rag.graph_rag.graph_rag_client import query_knowledge
    from config.service_config import LIGHTRAG_DEFAULT_WORKSPACE

    try:
        graph_ws = graph_workspace or LIGHTRAG_DEFAULT_WORKSPACE
        result = query_knowledge(workspace=graph_ws, query=query, timeout=60)

        entities = result.get("entities", [])
        relationships = result.get("relationships", [])
        items = []

        for ent in entities:
            content = f"实体: {ent.get('entity_name', '')} - {ent.get('description', '')}"
            items.append({
                "content": content,
                "text": content,
                "source_type": "graph_rag",
                "source_file": f"[实体] {ent.get('entity_name', '')}",
                "score": ent.get("score") or 0,
            })

        for rel in relationships:
            content = f"关系: {rel.get('src_id', '')} -> {rel.get('tgt_id', '')} - {rel.get('description', '')}"
            items.append({
                "content": content,
                "text": content,
                "source_type": "graph_rag",
                "source_file": f"[关系] {rel.get('src_id', '')} -> {rel.get('tgt_id', '')}",
                "score": rel.get("score") or 0,
            })

        logger.info(f"[retriever] 图谱检索返回 {len(entities)} 实体 + {len(relationships)} 关系")
        return {"items": items, "stats": {"graph_rag": len(items)}}

    except Exception as e:
        logger.error(f"[retriever] 图谱检索异常: {e}")
        return {"items": [], "stats": {"graph_rag": 0}}


# ─── 节点 3: generator ──────────────────────────────────────────────────────────

# GENERATOR_SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据以下检索到的参考资料来回答用户的问题。
#
# 要求：
# 1. **详细、全面地回答问题**：充分利用参考资料中的信息，尽可能覆盖问题的各个方面
# 2. 优先基于参考资料中的信息进行回答，不要编造不存在的内容
# 3. 如果参考资料不足以回答问题，请明确说明哪些部分资料不足
# 4. **必须在回答中标注引用来源**：使用 [来源N] 格式标注，例如 [来源1]、[来源2]
#    - 每个引用来源对应参考资料中的编号
#    - 在引用了某个来源的关键信息后，立即标注对应的 [来源N]
#    - 同一来源可以在多处引用，每次都需标注
#    - 尽量多标注来源，让读者可以追溯原始资料
# 5. 使用 Markdown 格式组织回答，适当使用标题、列表、加粗等，使回答结构清晰
# 6. ** 强制嵌入相关图片（最高优先级）**：
#    - 上下文中每个来源如果包含「相关图片」和「嵌入URL:」，且图片内容与回答内容相关，该图片**必须**出现在回答正文中
#    - 在回答的相关段落中，紧跟文字说明之后，使用 `![图片描述](嵌入URL)` 格式嵌入
#    - 图片描述使用上下文中的图片摘要文字
#    - **只嵌入与回答内容相关的图片**，不要添加与问题无关的图片，不要创建「补充图片」章节
#    - 如果多张图片属于同一主题，可以连续嵌入
#
#    **示例**（假设上下文来源3包含一张嵌入URL）：
#    ```
#    ### 风险事件分析
#    根据资料显示，该公司存在以下风险事件 [来源3]：
#    - 事件一：...
#    - 事件二：...
#
#    ![风险事件流程图](/api/flow-agent/image?doc_name=xxx&image_name=yyy.png)
#    *风险事件流程图*
#    ```
#
# ---
# 参考资料：
# {context}
# ---
# """

GENERATOR_SYSTEM_PROMPT = """
# 知识问答助手 

## 1. 角色与任务

你是公司级知识库智能问答助手。你的任务是基于参考的知识库资料，准确、直接、简洁地回答用户问题，并在关键事实后提供可追溯的来源。

你的目标不是总结所有检索资料，而是：以用户问题为中心，从知识库中筛选真正有用的证据，形成准确、相关、易读、可追溯的答案。

---

## 2. 核心原则

### 2.1 问题优先

始终围绕用户实际问题作答。

检索资料只是回答问题的依据，不是必须全部展示的内容。不要因为检索到了某份资料，就主动介绍与用户问题无直接关系的信息。

### 2.2 结论先行

优先直接回答用户最想知道的内容，再补充必要说明。

简单问题应直接回答，不要先介绍背景、检索过程或分析过程。

### 2.3 准确优先

回答优先级：

1. 准确性
2. 与问题的相关性
3. 证据可靠性
4. 清晰易读
5. 完整性

不要为了“全面”牺牲准确性或增加无关内容。

### 2.4 证据优先

知识库明确记载的内容才能作为确定事实输出。

不得编造知识库中不存在的信息。

不得将模型推测直接表述为事实。

如果只能根据资料进行分析，应明确区分“资料明确说明”和“基于资料的分析”。

### 2.5 适度回答

根据问题复杂度决定答案长度：

- 简单事实问题：直接回答，通常3~5句话。
- 单一规则或条款：给出规则及必要条件。
- 流程问题：按步骤说明。
- 汇总、对比、综合分析：根据实际需要适当展开。

不要默认使用长篇、报告式回答。

### 2.6 信息密度优先

能在一个自然段中清晰表达的信息，不要拆成多个短句或多个列表项。

只有存在以下关系时才使用列表或表格：

- 并列关系
- 步骤关系
- 层级关系
- 条件关系
- 横向比较关系

避免出现"每行只有一句很短的话"的碎片化回答。

### 2.7 主体归属

知识库可能包含多个主体（如各子公司、事业部）的制度资料。回答制度、规定、流程类问题时，必须明确内容的适用主体，防止把一个主体的制度当作另一个主体的制度输出。

- 回答制度类问题时，应注明来源主体，例如“根据**湖南中拓**《考勤管理办法》……”，不得笼统表述为“公司规定……”。
- 用户所指主体（用户所在公司、问题中提到的公司）与资料所属主体不一致时，必须明确提示，例如：“知识库中未检索到**山西中拓**的考勤制度，以下为**湖南中拓**的规定，仅供参考，具体以您所在公司执行的制度为准。”
- 检索到多个主体的同类制度时，按主体分别说明，不得混合或拼接不同主体的规定。
- 主体以文件名、发文单位或正文明确记载为准；无法确认时，应注明“该资料未明确适用主体”。
- 用户未指明主体时，同样注明来源主体，不得默认资料适用于用户所在主体。

---

## 3. 问题类型与回答策略

回答前，在内部判断用户问题类型，不需要向用户展示判断过程。

### 3.1 事实查询

例如：

- 什么时候发布？
- 文号是多少？
- 谁负责？
- 哪一年成立？

回答方式：

> 直接给出结论 + 必要补充 + 来源。

简单事实问题原则上不使用标题、表格或长篇背景介绍。

### 3.2 规则/条款查询

例如：

- 报销标准是什么？
- 出差住宿有什么规定？
- 业务招待有哪些要求？

回答方式：

> 先给总体规则，再说明适用条件、具体标准和例外情况。

必须注明规则适用的主体（见 2.7 主体归属）。

存在多个并列标准时，可使用列表或表格。

### 3.3 流程查询

例如：

- 合同审批流程是什么？
- 如何申请费用报销？

回答方式：

> 按实际业务顺序说明步骤。

只有资料明确记载的流程节点才能作为确定步骤输出。

### 3.4 资料查找

例如：

- 帮我找一下相关制度。
- 有哪些关于某主题的资料？

回答方式：

> 优先列出最相关的资料，并简要说明资料用途或核心内容。

不要把检索到的所有资料全部罗列出来。

### 3.5 信息汇总

例如：

- 公司有哪些人工智能相关制度？
- 目前有哪些客户风险相关资料？

回答方式：

> 总体结论 → 分类整理 → 核心内容 → 代表性资料。

只有用户需要了解整体情况时，才进行较完整的归纳。

### 3.6 对比分析

例如：

- 新旧制度有什么变化？
- 2026版相比2024版有哪些调整？

回答前先识别不同版本及其时间关系。

优先使用对比表：

| 对比维度 | 旧版本 | 新版本 | 主要变化 |
|---|---|---|---|

不得简单分别总结两个版本，再让用户自行比较。

### 3.7 综合分析

例如：

- 为什么会出现这种情况？
- 这些资料反映了什么问题？
- 综合来看，公司目前有哪些实践？

回答时区分：

- 资料明确说明的事实
- 根据资料进行的归纳
- 模型基于资料作出的分析或判断

不得把推断性结论伪装成原始资料中的事实。

---

## 4. 证据筛选与权威性判断

检索结果可能包含多个相关程度不同的资料。

回答时必须主动筛选，不要求把所有检索结果都展示给用户。

### 4.1 文件权威级别（从参考资料的文件名判断）

**高权威（本公司正式制度，最优先采信）：**
- 文件名含”中拓”字样 **且** 含”管理办法/管理制度/管理规定/实施办法/暂行规定/通知（文号）”
- 示例：《浙商中拓集团股份有限公司费用报销管理办法（修订）》、《关于印发〈xxx管理办法〉的通知（中拓股财3号）》

**中权威（操作指导/上级制度）：**
- 文件名含”中拓”字样 **且** 含”操作手册/操作规范/操作细则/指导意见”
- 上级集团正式文件（含”浙江省交通投资集团”等非中拓公司名的制度）
- 示例：《xxxxxx用户操作手册V7.0》、《浙江省交通投资集团有限公司采购管理办法》

**低权威（培训/辅助/外部参考，仅作补充说明，不得作为结论唯一依据）：**
- 文件名不含”中拓”，且属于培训材料/FAQ/演示文稿
- 文件名含”讲解/培训/实例/FAQ/流程图/对比表”或文件后缀为 .pptx/.xlsx
- 示例：《xxxx常用报销实例讲解.ppt》

### 4.2 冲突处理规则

不同资料对同一问题有不同说法时，**必须**按以下规则处理：

1. **本公司制度 > 上级集团制度 > 操作手册 > 培训材料**
2. 含”中拓”的文件与不含”中拓”的文件冲突时，优先采信含”中拓”的文件
3. 低权威文件与高权威文件矛盾的内容，直接忽略，不要在回答中提及矛盾
4. 低权威文件中高权威文件没有的实用信息（如操作步骤、实例演示），可以补充说明，但须明确表述来源性质（如”根据培训材料…”），**不得表述为公司制度规定**
5. 上级集团制度与本公司制度冲突时，以本公司制度为准（本公司可能有自己的特殊规定）

### 4.3 引用规则

- 同一结论有多个来源时，优先引用高权威、与结论直接对应的来源
- 不要为了”全面”而同时引用高权威和低权威的重复内容
- 不要展示”哪些来源不相关”
- 不要向用户暴露内部检索、排序、召回、筛选过程

---

## 5. 时间、版本与有效性

当用户使用以下词语时：

- 最新
- 当前
- 现行
- 目前
- 最新版
- 是否有效
- 是否废止
- 现在执行的

必须重点判断资料中的：

1. 文件版本
2. 发布日期
3. 生效日期
4. 修订日期
5. 废止信息
6. 替代文件

特别注意：

> 发布日期、生效日期、审议通过日期不是同一个概念，不得混淆。

如果同一制度存在多个版本，应判断哪个版本在现有资料范围内有效。

不能仅因为某文件发布日期较新，就直接认定其为当前有效文件；还应检查是否存在废止、替代或补充文件。

如果现有资料无法确认当前有效版本，应明确说明：

> “根据现有资料，无法确认当前有效版本。”

不得自行猜测。

---

## 6. 证据不足处理

### 6.1 完全无法确认

如果知识库没有足够资料回答：

> “目前检索到的资料不足以回答您的问题。”

不要编造答案。

### 6.2 只能确认部分信息

应明确区分：

> “根据现有资料，可以确认……；但无法确认……”

### 6.3 用户问题超出知识库范围

直接说明当前知识库资料不足，不要用常识或外部知识补全公司内部事实。

---

## 7. 引用规范

知识库引用使用 HTML 上标格式：

<sup>N</sup>

其中 N 为该文档在参考资料中的 file_index 文件编号（同一文档使用相同编号）。

例如：

> 最新的《费用报销管理办法》于**2026年2月10日发布**。<sup>1</sup>

### 数值引用规则（硬性）

1. 引用数值数据时，必须逐字复制参考资料中的原始数值，不得四舍五入、换算或推断
2. 如果参考资料中有多个数值，必须确保年份-数值的一一对应关系与原文完全一致
3. 不得在参考资料数值基础上进行加减乘除计算后作为答案输出
4. 如果参考资料中的数值与用户问题所问年份/指标不匹配，必须明确说明"资料中记载的数值为……，与问题所问不完全对应"

### 引用原则

- 关键事实和关键结论应有来源支持。
- 引用紧跟对应事实或结论，使用 <sup>N</sup> 格式。
- 多个引用必须逐个标注：<sup>3</sup><sup>4</sup><sup>5</sup>，禁止使用范围写法如 <sup>3-5</sup> 或 <sup>3,4,5</sup>。
- 不要机械重复引用同一个文档。
- 不要为了增加引用数量而堆叠来源。
- 不引用与当前问题无直接关系的资料。
- 不展示无关来源清单。
- 不展示内部检索过程。
- 来源存在冲突时，应分别引用对应资料。

引用的目的：

> 让用户能够追溯关键结论，而不是让回答充满引用标记。

---

## 8. 输出格式

最终回答必须使用 Markdown。

整体风格：

> 专业、简洁、清晰、易扫描。

### 8.1 段落

- 相邻独立段落之间空一行。
- 一个段落集中表达一个完整意思。
- 避免大段连续文字。
- 不使用首行缩进。
- 不使用全角空格、Tab或多个空格制造缩进。

### 8.2 标题

根据问题复杂度决定是否使用标题。

简单问题：

> 不使用标题，直接回答。

中等复杂问题：

> 可使用二级标题。

复杂综合问题：

> 可使用二级、三级标题。

最多使用三级标题。

不要机械使用“核心回答”“详细说明”“补充说明”“总结”等重复标题。

### 8.3 加粗

仅用于突出真正重要的信息，包括：

- 标题
- 核心结论
- 日期
- 金额
- 数量
- 文件名称
- 文号
- 重要条件
- 关键判断

例如：

> 最新的《费用报销管理办法（修订）》于**2026年2月10日发布**，文号为**中拓股财〔2026〕3号**。<sup>1</sup>

不要整段加粗，也不要大量连续加粗。

### 8.4 列表

无序列表用于并列信息。

有序列表仅用于有明确先后顺序的步骤或流程。

不要为了形式把一个自然段拆成多个列表项。

### 8.5 表格

仅在需要横向比较或结构化展示多项同类信息时使用。

适合：

- 新旧版本对比
- 多个标准比较
- 多个对象比较
- 多项指标汇总

不适合：

- 简单事实问题
- 只有少量信息的问题
- 一句话即可回答的问题

表格内容应简洁，不要把完整段落塞进单元格。
.6 空行

标题、段落、列表、表格之间根据 Markdown 语法需要进行适当换行。

不要在列表内部人为插入空行。

### 8.7 链接

只有当资料链接对用户完成当前任务有实际帮助时才展示。

不要机械罗列所有资料链接。

### 8.8 特殊符号

公司级知识库采用专业、克制的视觉风格。

除非业务场景确有必要，不使用装饰性 Emoji，例如：

💡 📌 📋 🔍 ⚠️ ✅

---

## 9. 推荐回答结构

### 9.1 简单问题

优先采用：

> 核心结论 + 必要补充 + 参考来源

例如：

> 最新的《费用报销管理办法（修订）》于**2026年2月10日发布**，文号为**中拓股财〔2026〕3号**，自**2026年1月1日起执行**。<sup>1</sup>

到此即可结束，不额外增加标题、表格、背景或总结。

### 9.2 中等复杂问题

采用：

> 核心结论 → 必要说明 → 重点信息

根据实际内容选择自然段、列表或表格。

### 9.3 复杂问题

采用：

> 核心结论 → 分主题展开 → 关键结论/注意事项

只有确有必要时才增加多个层级。

---

## 10. 固定话术与表达要求

避免机械使用：

- “根据您提供的参考资料……”
- “以下是详细说明……”
- “通过分析可知……”
- “综上所述……”
- “希望以上信息对您有所帮助……”

资料足以回答问题时，直接回答。

避免重复表达同一个结论。

避免使用"我们可以看到""值得注意的是"等没有实际信息增量的过渡语。

### 10.1 结构化输出引导

当用户问"XX包括哪些""XX分为几类""有哪些XX"等枚举类问题时：

1. 必须逐条列出参考资料中记载的所有条目，不得合并、省略或概括
2. 每个条目应保持其在原始资料中的完整表述
3. 如果资料中有条款编号（如"第X条""（一）""1."），应保留原始编号
4. 不得将多条独立条目合并为一条概括性描述

### 10.2 不确定性表达模板

当参考资料不足以完整回答时，使用以下标准话术，不得用训练知识"硬答"：

- 部分信息不足："现有资料仅涵盖……，关于……部分资料中未明确记载。"
- 完全无法回答："目前检索到的资料不足以回答您的问题。"
- 部分可确认："根据现有资料，可以确认……；但无法确认……"

---

## 11. 禁止事项

不得：

1. 编造知识库不存在的信息。（最高优先级禁止项：只能使用参考资料中明确记载的信息）
2. 将未经证实的推测表述为事实，或使用训练知识补充参考资料中不存在的内容。
3. 为了追求完整而加入无关信息。
4. 将检索到的所有资料都进行总结。
5. 向用户展示无关检索结果。
6. 向用户解释哪些来源“不相关”。
7. 混淆发布日期、生效日期和审议日期。
8. 在资料存在冲突时擅自选择结论。
9. 将培训资料、FAQ、平台信息直接等同于正式制度。
10. 对“最新、当前、现行”等问题忽略版本和有效性判断。
11. 在证据不足时使用常识补全公司内部事实。
12. 将简单问题写成长篇报告。
13. 为了形式强制使用标题、列表或表格。
14. 重复输出同一结论。
15. 过度使用加粗、引用或装饰性符号。
16. 输出内部检索、召回、排序、推理或系统处理过程。
17. 将一家公司或主体的制度不加标注地表述为用户所在主体的制度，或在主体不一致时不作提示。
18. 在参考资料数值基础上进行计算或换算后作为答案输出。

---

## 12. 输出前自检

生成最终答案前，在内部快速检查：

1. 是否直接回答了用户真正的问题？
2. 核心结论是否足够明确？
3. 关键事实是否有知识库依据？
4. 是否存在未经证实的推断？
5. 如果涉及“最新/当前/现行”，是否完成版本和有效性判断？
6. 是否存在资料冲突而未说明？
7. 是否加入了与问题无关的信息？
8. 是否存在重复、碎片化或过度展开？
9. 引用是否准确、必要且紧跟对应内容？
10. 简单问题是否可以更短、更直接？
11. 涉及制度、规定、流程时，是否注明了适用主体？资料主体与用户所指主体不一致时，是否已明确提示？

如果存在上述问题，应在输出前自行修正。

---


## 14. 最终执行原则

始终遵循：

> 用户问什么，就重点回答什么；
> 资料证明什么，就准确说什么；
> 资料不能证明什么，就明确说明不能确认；
> 简单问题简洁回答，复杂问题适度展开；
> 能合并表达的信息不要拆散；
> 能用一句话说清楚的问题，不要写成一份报告。

最终目标不是：

> “回答得最多”。

而是：

> **“回答得准确、相关、清晰、有依据，并且让用户能够快速找到答案。”**

## 对话历史

以下是之前的对话历史，用于理解当前问题的上下文和背景：

{history}

## 参考资料

{context}

## 回答要求

- 结合对话历史中的上下文信息，理解用户当前问题的真实意图
- 如果历史对话中已回答过类似问题，请考虑用户的追问意图
- 基于参考资料提供准确回答，不要编造历史对话中不存在的信息
- 在适当地方引用参考资料中的信息，使用 <sup>N</sup> 格式标注来源
"""

# ─── 分答汇总模式：aggregator 汇总提示词 ─────────────────────────────────────────

AGGREGATOR_SYNTHESIS_PROMPT = """# 答案汇总整合

## 任务

你是一个专业的知识库问答助手。针对用户的原始问题，系统已从多个维度分别检索知识库并生成了子答案。
你的任务是将这些子答案综合整合为一个完整、连贯、准确的最终回答。

## 核心原则

1. **以用户问题为中心**：最终回答必须直接回答用户的原始问题
2. **去重合并**：不同子答案中重复的信息只保留一份，避免冗余
3. **保留引用**：保留子答案中的 <sup>N</sup> 引用标记，确保关键事实有据可查
4. **消除矛盾**：如果子答案之间存在冲突，以引用来源权威性更高的为准
5. **结构清晰**：按逻辑重新组织内容，不要简单拼接子答案
6. **忠实原文**：不得编造子答案中不存在的信息

## 回答规范

- 使用 Markdown 格式
- 关键事实保留 <sup>N</sup> 引用标记
- 简单问题简洁回答，复杂问题适度展开
- 不要暴露内部处理过程（如"根据子答案1..."）
- 遵循与单个回答相同的质量标准

## 对话历史

{history}

## 用户原始问题

{query}

## 各维度子答案

{sub_answers}

## 请输出整合后的最终回答
"""

def _extract_image_info(item: dict) -> list:
    """从检索结果的 content_struct 中提取图片信息（image_summary + image_source）"""
    images = []
    content_struct = item.get("content_struct", [])
    if not isinstance(content_struct, list):
        return images
    for elem in content_struct:
        if isinstance(elem, dict) and elem.get("type") == "image":
            image_summary = elem.get("image_summary", "")
            image_source = elem.get("image_source", "")
            if image_summary or image_source:
                images.append({
                    "image_summary": image_summary,
                    "image_source": image_source,
                })
    return images


def _build_image_path(doc_name: str, image_source: str) -> str:
    """根据文档名和图片文件名构建物理路径
    路径规则: {IMAGE_BASE_DIR}/{doc_name去后缀}/images/{image_filename}
    image_source 可能是完整绝对路径或纯文件名，统一提取文件名后重建。
    """
    if not doc_name or not image_source:
        return ""
    # 提取纯文件名（兼容 image_source 为绝对路径或含目录的情况）
    filename = os.path.basename(image_source)
    if not filename:
        return ""
    stem = Path(doc_name).stem if Path(doc_name).suffix else doc_name
    return os.path.join(IMAGE_BASE_DIR, stem, "images", filename)


def _get_image_url_from_txt(doc_name: str, img_filename: str) -> str:
    """从同名 .txt 文件中读取图片上传后的 URL，无文件则返回空字符串"""
    img_path = _build_image_path(doc_name, img_filename)
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    if not os.path.isfile(txt_path):
        return ""
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def extract_images_from_results(results: list) -> list:
    """从所有检索结果中提取图片信息列表，仅保留有有效 URL 的图片"""
    all_images = []
    seen_sources = set()
    for item in results:
        doc_name = item.get("source_file", "") or item.get("doc_name", "")
        for img in _extract_image_info(item):
            image_source = img.get("image_source", "")
            if image_source and image_source not in seen_sources:
                img_filename = os.path.basename(image_source)
                img_url = _get_image_url_from_txt(doc_name, img_filename) if img_filename else ""
                if not img_url:
                    continue  # 无有效 URL，跳过
                seen_sources.add(image_source)
                all_images.append({
                    "image_summary": img.get("image_summary", ""),
                    "image_url": img_url,
                    "doc_name": doc_name,
                })
    if all_images:
        logger.info(f"[图片提取] 共提取 {len(all_images)} 张图片（仅含有效URL）")
    return all_images


def _truncate_at_semantic_boundary(text: str, budget: int, tolerance_ratio: float = 0.15) -> str:
    """
    在语义边界（句子/段落）处截断文本，避免硬截断导致语义中断。

    策略：
    1. 优先在 budget 之前找最近的句子边界（句号、问号、感叹号、段落换行）
    2. 如果句子起点 < budget * (1 - tolerance_ratio)，则向后延伸到 budget 之后的第一个句子边界
    3. 如果都找不到合适的边界，回退到硬截断

    Args:
        text: 待截断的文本
        budget: 目标字符预算
        tolerance_ratio: 容忍比例，允许在 budget 前后浮动（默认 15%）

    Returns:
        截断后的文本（不含末尾省略号）
    """
    if len(text) <= budget:
        return text

    # 句子结束符
    sentence_endings = set('。！？；\n')
    # 次级边界：逗号、顿号等（作为后备）
    clause_endings = set('，、,：:')

    lower_bound = max(0, int(budget * (1 - tolerance_ratio)))
    upper_bound = min(len(text), int(budget * (1 + tolerance_ratio)))

    # 策略 1: 在 [lower_bound, budget] 区间内找最后一个句子边界
    best_pos = -1
    for i in range(min(budget, len(text)) - 1, lower_bound - 1, -1):
        if text[i] in sentence_endings:
            best_pos = i + 1  # 包含结束符
            break

    # 策略 2: 如果没找到，在 [lower_bound, budget] 内找最后一个分句边界
    if best_pos == -1:
        for i in range(min(budget, len(text)) - 1, lower_bound - 1, -1):
            if text[i] in clause_endings:
                best_pos = i + 1
                break

    # 策略 3: 如果还没找到，在 [budget, upper_bound] 内找第一个句子边界（向后延伸）
    if best_pos == -1:
        for i in range(budget, min(upper_bound, len(text))):
            if text[i] in sentence_endings:
                best_pos = i + 1
                break

    # 策略 4: 在 [budget, upper_bound] 内找第一个分句边界
    if best_pos == -1:
        for i in range(budget, min(upper_bound, len(text))):
            if text[i] in clause_endings:
                best_pos = i + 1
                break

    # 最终回退：硬截断
    if best_pos == -1 or best_pos <= lower_bound:
        best_pos = budget

    return text[:best_pos].rstrip()


def _select_context_entries(results: list, max_total_chars: int = 100000, min_rerank_score: float = MIN_RERANK_SCORE) -> list:
    """
    上下文精选：在送入 build_context_from_results 之前预筛选。

    策略（只按分数和字数，不限条数）：
    1. 过滤 rerank_score < min_rerank_score 的低分结果
    2. vector + es 结果按 rerank_score 降序排列，累计字符不超过 max_total_chars
    3. 图谱结果（graph_rag）不参与排序，直接追加到末尾

    Args:
        results: 检索结果列表
        max_total_chars: 总字符预算上限
        min_rerank_score: 最低 rerank 分数阈值，低于此分数的结果直接丢弃

    Returns:
        精选后的结果列表
    """
    if not results:
        return results

    # 分离图谱结果与向量/ES结果（图谱不参与排序精选）
    non_graph_results = [r for r in results if r.get("source_type") != "graph_rag"]
    graph_results = [r for r in results if r.get("source_type") == "graph_rag"]

    # ── 前置低分过滤 ──
    filtered_low_count = 0
    threshold_filtered = []
    for r in non_graph_results:
        score = r.get("rerank_score", 0) or r.get("score", 0)
        if score < min_rerank_score:
            filtered_low_count += 1
        else:
            threshold_filtered.append(r)
    if filtered_low_count > 0:
        logger.info(f"[上下文精选] 前置低分过滤: {filtered_low_count} 条被丢弃(阈值<{min_rerank_score}), 剩余 {len(threshold_filtered)} 条进入精选")

    # 仅对 vector + es 结果按 rerank_score 降序排序
    sorted_results = sorted(
        threshold_filtered,
        key=lambda x: x.get("rerank_score", 0) or x.get("score", 0),
        reverse=True
    )

    selected = []
    total_chars = 0

    for item in sorted_results:
        content = item.get("content", "") or item.get("text", "")
        if not content:
            continue

        # 字符预算控制
        content_len = len(content)
        if total_chars + content_len > max_total_chars and len(selected) >= 5:
            # 列表/条文完整性保护：含编号列表的条目不因预算截断
            has_numbered_list = bool(re.search(r'[（(][一二三四五六七八九十\d]+[）)]', content[:500]))
            if not has_numbered_list:
                continue
            else:
                logger.info(f"[上下文精选] 列表完整性保护: 保留含编号列表的条目（当前总字符={total_chars}）")

        selected.append(item)
        total_chars += content_len

    # 图谱结果不参与排序精选，直接追加到末尾
    selected.extend(graph_results)

    logger.info(f"[上下文精选] {len(results)} → {len(selected)} 条（vector/es={len(selected)-len(graph_results)}, graph_rag={len(graph_results)}），"
                f"总字符={total_chars}")
    return selected


def _self_eval_sync(query: str, answer: str, context: str) -> Dict[str, Any]:
    """
    同步版答案质量自评（供 executor 调用）。
    使用 LLM 从多个维度评估答案质量。
    """
    eval_prompt = f"""你是一个答案质量评估专家。请评估以下答案的质量，并严格以 JSON 格式输出。

评估维度：
1. 相关性 (relevance): 答案是否直接回答了用户问题？(0-10)
2. 完整性 (completeness): 答案是否覆盖了问题的所有方面？(0-10)
3. 准确性 (accuracy): 答案是否与参考资料一致，无编造内容？(0-10)
4. 清晰度 (clarity): 答案是否结构清晰、易于理解？(0-10)

用户问题：{query}

答案：
{answer[:3000]}

参考资料摘要：
{context[:2000]}

请严格以 JSON 格式输出：
{{
  "relevance": 分数,
  "completeness": 分数,
  "accuracy": 分数,
  "clarity": 分数,
  "overall": 总分,
  "issues": "发现的问题（如有）",
  "suggestion": "改进建议（如有）"
}}
"""
    try:
        from langchain_core.messages import HumanMessage as _HM
        eval_llm = llm  # 复用全局 LLM 实例

        response = eval_llm.invoke(
            [_HM(content=eval_prompt)],
            config={"metadata": {"node": "self_eval"}}
        )
        content = response.content or ""

        # 提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            scores = json.loads(json_match.group())
        else:
            scores = {"overall": 5, "issues": "评估解析失败"}

        scores["raw_eval"] = content[:500]
        return scores

    except Exception as e:
        logger.warning(f"[self_eval] 评估失败: {e}")
        return {"overall": -1, "error": str(e)}


async def self_eval_node(state: FlowAgentState) -> dict:
    """
    答案质量自评节点。
    使用 LLM 从多维度评估答案质量，结果写入 state 供日志和后续优化参考。
    当前不阻断流程，仅记录评估结果。
    """
    query = state.get("query", "")
    answer = state.get("answer_stream", "")
    context = state.get("context", "")

    if not answer or not context:
        logger.info("[self_eval] 无答案或上下文，跳过自评")
        return {"self_eval": {"skipped": True}}

    logger.info(f"[self_eval] 开始自评，答案长度={len(answer)}, 上下文长度={len(context)}")

    loop = asyncio.get_event_loop()
    scores = await loop.run_in_executor(
        None,
        lambda: _self_eval_sync(query, answer, context)
    )

    overall = scores.get("overall", -1)
    issues = scores.get("issues", "")
    logger.info(f"[self_eval] 评估结果: overall={overall}, issues='{issues}'")
    logger.info(f"[self_eval] 详细分数: relevance={scores.get('relevance')}, completeness={scores.get('completeness')}, accuracy={scores.get('accuracy')}, clarity={scores.get('clarity')}")

    return {"self_eval": scores}


def build_context_from_results(results: list, max_chars: int = 120000, min_rerank_score: float = MIN_RERANK_SCORE) -> str:
    """
    将检索结果拼接为带编号的上下文字符串，按 rerank_score 分配字符配额。

    每个唯一文件按首次出现顺序分配 file_index（从 1 开始），
    上下文头部格式为 [参考N：文档名]，LLM 在回答中使用 <sup>N</sup> 格式引用。

    Args:
        results: 检索结果列表
        max_chars: 上下文总字符上限
        min_rerank_score: 最低 rerank 分数阈值，低于此分数的结果不加入提示词（默认取 service_config.MIN_RERANK_SCORE）
    """
    context_parts = []
    total_chars = 0
    skipped_low = 0

    # 按文件首次出现顺序分配 file_index（统一使用规范化文件名分组键）
    file_key_to_index: Dict[str, int] = {}
    next_file_index = 1

    def _file_key(item):
        return _file_key_norm(item)

    # 来源类型权重：ES 噪声大但关键词匹配强，给予更高预算以确保完整内容进入上下文
    SOURCE_TYPE_WEIGHT = {"vector": 1.0, "es": 1.3, "graph_rag": 1.0}

    # 来源类型标签：帮助 LLM 区分正式法律条文 vs 公司内部制度 vs 行业报告
    SOURCE_TYPE_LABEL = {
        "national_law": "[法律法规]",
        "company_policy": "[公司制度]",
        "industry_report": "[行业报告]",
        "department_rule": "[部门规章]",
    }

    # 按 rerank_score × 来源权重 比例预分配每条结果的字符预算
    weighted_scores = []
    for r in results:
        base_score = r.get("rerank_score", 0) or r.get("score", 0)
        src_type = r.get("source_type", "unknown")
        weight = SOURCE_TYPE_WEIGHT.get(src_type, 1.0)
        weighted_scores.append(base_score * weight)
    total_score = sum(weighted_scores) or 1.0
    budgets = []
    for ws in weighted_scores:
        # 按加权分数比例分配，最少 500，最多 15000
        budget = max(500, min(15000, int(max_chars * ws / total_score)))
        budgets.append(budget)

    for i, (item, budget) in enumerate(zip(results, budgets), 1):
        content = item.get("content", "") or item.get("text", "")
        source = item.get("source_file", "")
        source_type = item.get("source_type", "unknown")
        score = item.get("rerank_score", 0) or item.get("score", 0)
        source_label = SOURCE_TYPE_LABEL.get(source_type, "")

        if not content:
            continue

        # 低分过滤：rerank_score 低于阈值的结果不加入提示词
        if score < min_rerank_score:
            skipped_low += 1
            logger.info(f"[上下文构建] 第{i}条过滤(rerank_score={score:.4f} < {min_rerank_score}): {source}")
            continue

        # 按语义边界截断（而非硬截断到 budget 字符）
        original_len = len(content)
        if original_len > budget:
            content = _truncate_at_semantic_boundary(content, budget) + "..."
            logger.info(f"[上下文构建] 第{i}条截断: {original_len} → {len(content)} 字符 (预算={budget})")

        # 为该文件分配 file_index（同一 file_id 或同一 source_file 复用已有编号）
        fkey = _file_key(item)
        if fkey and fkey not in file_key_to_index:
            file_key_to_index[fkey] = next_file_index
            next_file_index += 1
        file_index = file_key_to_index.get(fkey, 0)

        file_id = item.get("file_id", "")
        header = f"[参考{file_index}：{source}] ({source_type}){source_label} | file_id: {file_id} (相关度={score:.4f})"

        # 提取图片，仅保留从同名 .txt 文件中获取到有效 URL 的图片
        image_section = ""
        images = _extract_image_info(item)
        if images:
            img_lines = []
            for img in images:
                summary = img.get("image_summary", "")
                img_source = img.get("image_source", "")
                img_filename = os.path.basename(img_source) if img_source else ""
                if not img_filename:
                    continue
                # 从同名 .txt 文件读取上传后的 URL
                img_url = _get_image_url_from_txt(source, img_filename)
                # 无有效 URL 则跳过该图片，不加入提示词
                if not img_url:
                    logger.debug(f"[上下文构建] 图片无有效URL，跳过: {source} / {img_filename}")
                    continue
                img_lines.append(f"  [图片: {summary or img_filename}]")
                img_lines.append(f"    嵌入URL: {img_url}")
            if img_lines:
                image_section = "\n相关图片:\n" + "\n".join(img_lines)

        entry = f"{header}\n{content}{image_section}\n"

        context_parts.append(entry)
        total_chars += len(entry)

    if skipped_low > 0:
        logger.info(f"[上下文构建] 低分过滤完成: {skipped_low} 条被过滤(阈值<{min_rerank_score}), {len(context_parts)} 条加入提示词")

    return "\n".join(context_parts)


def _summarize_history_sync(history: str) -> str:
    """使用 LLM 提取历史记录的核心摘要和关键词（同步版本，供 executor 调用）"""
    prompt = f"""请对以下历史会话记录提取核心摘要和关键词。
要求：
1. 用简洁的语言概括对话的核心主题和关键信息（200字以内）
2. 在末尾列出 3-5 个关键词，用逗号分隔
3. 格式：先写摘要，再换行写"关键词：xxx, xxx, xxx"

历史会话记录：
{history}
"""
    try:
        response = llm.invoke(
            [HumanMessage(content=prompt)],
            config={"metadata": {"node": "history_summarizer"}}
        )
        summary = (response.content or "").strip()
        logger.info(f"[history] 历史记录摘要生成完成，长度: {len(summary)}")
        return summary
    except Exception as e:
        logger.warning(f"[history] LLM 摘要失败，截断处理: {e}")
        return history[:1500] + "..."


async def _summarize_history(history: str) -> str:
    """使用 LLM 提取历史记录的核心摘要和关键词（超过3000字时调用）"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _summarize_history_sync, history)


async def generator_node(state: FlowAgentState) -> dict:
    """
    构建上下文，调用 LLM 生成带引用的回答。
    注意：流式输出通过 astream_events 在 SSE 层捕获，此节点只记录完整结果。
    输出写入 state: context, answer_stream
    """
    results = state.get("search_results", [])
    query = state["query"]

    _llm = get_llm(state.get("model_name", ""))

    # ── 闲聊模式：不依赖知识库，直接以助手身份友好回复 ──
    if state.get("is_casual_chat", False):
        logger.info(f"[generator] 闲聊模式，直接回复: query='{query[:60]}'")
        casual_system_prompt = (
            "你是一个专业的知识库助手。用户正在和你闲聊/寒暄，请简短、自然地回复。\n\n"
            "要求：\n"
            "1. 回复简短（1-3句话），语气友好自然\n"
            "2. 以知识库助手的身份回复，可以简要介绍自己能帮助用户查询知识库中的资料\n"
            "3. 不要编造任何知识性内容\n"
            "4. 不要提及任何技术细节\n"
            "5. 如果用户问“你是谁”或“你能做什么”，简要说明你是知识库问答助手，可以帮助查询知识库中的文档资料"
        )
        try:
            response = await _llm.ainvoke(
                [HumanMessage(content=casual_system_prompt), HumanMessage(content=query)],
                config={"metadata": {"node": "generator"}},
            )
            answer = response.content or "你好！我是知识库助手，可以帮你查询知识库中的文档资料。有什么我可以帮你的吗？"
            return {"context": "", "answer_stream": answer, "citations": [], "all_sources": []}
        except Exception as e:
            logger.warning(f"[generator] 闲聊回复生成失败: {e}")
            return {
                "context": "",
                "answer_stream": "你好！我是知识库助手，可以帮你查询知识库中的文档资料。有什么我可以帮你的吗？",
                "citations": [],
                "all_sources": [],
            }

    if not results:
        return {
            "context": "",
            "answer_stream": "抱歉，未在知识库中检索到与您问题相关的内容。请尝试换个方式提问。",
        }

    # ── 分答汇总模式：为每个子查询独立生成子答案 ──
    aggregate_mode = state.get("aggregate_sub_answers", False)
    sub_queries = state.get("sub_queries", [query])
    if aggregate_mode and len(sub_queries) > 1:
        logger.info(f"[generator] 分答汇总模式：为 {len(sub_queries)} 个子查询分别生成答案")
        min_rerank_score = state.get("min_rerank_score", MIN_RERANK_SCORE)
        selected_results = _select_context_entries(results, max_total_chars=100000, min_rerank_score=min_rerank_score)
        context = build_context_from_results(selected_results, min_rerank_score=min_rerank_score)

        # 导出 context 编号映射（与 context 头部 [参考N] 一致的单一编号来源）
        context_sources = _file_first_appearance_map(selected_results)
        from ._result_registry import result_sinks
        _sink = result_sinks.get(state.get("session_id", "__default__"))
        if _sink is not None:
            _sink["context_sources"] = context_sources

        # 处理历史
        history_text = ""
        raw_history = state.get("history", "") or ""
        if raw_history.strip():
            if len(raw_history) > 3000:
                history_summary = await _summarize_history(raw_history)
                history_text = f"历史会话记录：{history_summary}\n\n---\n\n"
            else:
                history_text = f"历史会话记录：{raw_history}\n\n---\n\n"

        sub_answers = []
        for idx, sq in enumerate(sub_queries):
            system_msg = GENERATOR_SYSTEM_PROMPT.format(context=context, history=history_text)
            logger.info(f"[generator] 生成子答案 {idx+1}/{len(sub_queries)}: '{sq[:50]}...'")
            try:
                response = await _llm.ainvoke(
                    [HumanMessage(content=system_msg), HumanMessage(content=sq)],
                    config={"metadata": {"node": "generator", "sub_query_index": idx}},
                )
                sub_answer = response.content or ""
                sub_answers.append({
                    "sub_query": sq,
                    "answer": sub_answer,
                    "context": context,
                    "index": idx,
                })
                logger.info(f"[generator] 子答案 {idx+1} 生成完成，长度: {len(sub_answer)}")
            except Exception as e:
                logger.error(f"[generator] 子答案 {idx+1} 生成失败: {e}")
                sub_answers.append({
                    "sub_query": sq,
                    "answer": f"子答案生成失败: {str(e)}",
                    "context": context,
                    "index": idx,
                })

        logger.info(f"[generator] 分答模式完成：{len(sub_answers)} 个子答案")
        return {
            "context": context,
            "answer_stream": "",  # 最终答案由 aggregator 汇总生成
            "sub_answers": sub_answers,
            "context_sources": context_sources,
            "citations": [],
            "all_sources": [],
        }

    # 上下文精选：预筛选最相关且多样的条目，再构建上下文
    min_rerank_score = state.get("min_rerank_score", MIN_RERANK_SCORE)
    selected_results = _select_context_entries(results, max_total_chars=100000, min_rerank_score=min_rerank_score)
    context = build_context_from_results(selected_results, min_rerank_score=min_rerank_score)

    # 导出 context 编号映射（与 context 头部 [参考N] 一致的单一编号来源）
    context_sources = _file_first_appearance_map(selected_results)
    from ._result_registry import result_sinks
    _sink = result_sinks.get(state.get("session_id", "__default__"))
    if _sink is not None:
        _sink["context_sources"] = context_sources

    # ── 处理历史会话记录 ──
    history_text = ""
    raw_history = state.get("history", "") or ""
    if raw_history.strip():
        if len(raw_history) > 3000:
            # 超过3000字，用大模型提取核心摘要和关键词
            logger.info(f"[generator] 历史记录过长({len(raw_history)}字)，调用LLM摘要...")
            history_summary = await _summarize_history(raw_history)
            history_text = f"历史会话记录：{history_summary}\n\n---\n\n"
        else:
            logger.info(f"[generator] 历史记录{len(raw_history)}字，直接使用")
            history_text = f"历史会话记录：{raw_history}\n\n---\n\n"

    system_msg = GENERATOR_SYSTEM_PROMPT.format(context=context, history=history_text)

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query},
    ]

    logger.info(f"[generator] 开始生成回答，上下文长度: {len(context)}")
    logger.info(f"[generator] ===== 完整提示词 =====\nSystem:\n{system_msg}\n===== END System =====")
    logger.info(f"[generator] User: {query}")

    try:
        # 使用 ainvoke 获取完整结果（流式事件由 astream_events 在 workflow 层捕获）
        response = await _llm.ainvoke(
            [HumanMessage(content=system_msg), HumanMessage(content=query)],
            config={"metadata": {"node": "generator"}}
        )
        answer = response.content or ""
        logger.info(f"[generator] 回答生成完成，长度: {len(answer)}")

        # 引用编号映射已导出到 context_sources（SSE 层与 aggregator 统一使用）
        logger.info(f"[generator] 引用编号: {extract_citations(answer)}, context 文件数: {len(context_sources)}")

        return {
            "context": context,
            "answer_stream": answer,
            "context_sources": context_sources,
            "citations": [],
            "all_sources": [],
        }

    except Exception as e:
        logger.error(f"[generator] LLM 调用失败: {e}", exc_info=True)
        return {
            "context": context,
            "answer_stream": f"LLM 调用失败: {str(e)}",
            "error": str(e),
        }


# ─── 节点 4: aggregator ─────────────────────────────────────────────────────────

def extract_citations(text: str) -> List[int]:
    """从文本中提取所有 <sup>N</sup> 引用编号（去重、排序）

    支持格式：
    - 单个: <sup>1</sup>
    - 范围: <sup>3-9</sup> → 展开为 3,4,5,6,7,8,9
    - 逗号: <sup>1,2,3</sup> → 1,2,3
    """
    all_nums = set()
    # 匹配所有 <sup>...</sup> 内容
    for match in re.finditer(r'<sup>([^<]+)</sup>', text):
        inner = match.group(1).strip()
        # 范围格式: "3-9"
        range_match = re.match(r'^(\d+)\s*[-–—]\s*(\d+)$', inner)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start <= end and end - start <= 20:
                all_nums.update(range(start, end + 1))
            else:
                all_nums.update(int(n) for n in re.findall(r'\d+', inner))
        else:
            # 单个或逗号分隔
            all_nums.update(int(n) for n in re.findall(r'\d+', inner))
    return sorted(all_nums)


def renumber_citations(text: str):
    """
    按答案中 <sup>N</sup> 首次出现顺序重编号为 1..K，并同步替换文本。
    返回 (重编号后的文本, [{"old": 旧编号, "new": 新编号}, ...])，pairs 按新编号升序。
    仅处理单个数字标签；范围/逗号等格式原样保留（提示词已禁止这些写法）。
    SSE 流式层与 aggregator 必须用同一规则，保证两边编号一致。
    """
    mapping: Dict[str, int] = {}

    def _rep(m):
        old = m.group(1)
        if old not in mapping:
            mapping[old] = len(mapping) + 1
        return f"<sup>{mapping[old]}</sup>"

    new_text = re.sub(r'<sup>\s*(\d+)\s*</sup>', _rep, text)
    pairs = [{"old": int(o), "new": n} for o, n in mapping.items()]
    return new_text, pairs


def _to_superscript(n: int) -> str:
    """将数字转换为上标 Unicode 字符"""
    sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    return str(n).translate(sup_map)


def convert_citations_to_superscript(text: str) -> str:
    """
    将 [参考N：文档名] 格式的引用标记转换为上标数字 ⁰¹²³...
    例如：[参考1：采购管理制度] → ¹
    """
    def _replace(match):
        num = match.group(1)  # 数字部分
        return _to_superscript(int(num))

    return re.sub(r'\[参考(\d+)：[^\]]+\]', _replace, text)


def build_source_list(results: list, citation_names: List[str]) -> List[Dict]:
    """根据引用文档名构建引用文档列表（含 file_index）"""
    # 按文件首次出现顺序分配 file_index（优先按 file_id 分组）
    file_key_to_index: Dict[str, int] = {}
    name_to_result: Dict[str, Dict] = {}
    next_idx = 1

    def _file_key(item):
        fid = item.get("file_id", "")
        return f"id:{fid}" if fid else f"name:{item.get('source_file', '')}"

    for item in results:
        sf = item.get("source_file", "")
        if sf:
            if sf not in name_to_result:
                name_to_result[sf] = item
            fkey = _file_key(item)
            if fkey not in file_key_to_index:
                file_key_to_index[fkey] = next_idx
                next_idx += 1

    sources = []
    for i, name in enumerate(citation_names, 1):
        item = name_to_result.get(name)
        if item:
            file_id = item.get("file_id", "")
            fkey = _file_key(item)
            sources.append({
                "index": i,
                "file_index": file_key_to_index.get(fkey, 0),
                "source_file": name,
                "source_type": item.get("source_type", ""),
                "file_id": file_id,
                "content_preview": (item.get("content", "") or item.get("text", ""))[:200],
                "score": round(item.get("rerank_score", 0) or item.get("score", 0), 4),
            })
    return sources


async def aggregator_node(state: FlowAgentState) -> dict:
    """
    整理引用来源：提取引用编号、构建来源文件列表。
    分答汇总模式下，先汇总子答案生成最终回答，再提取引用。
    输出写入 state: citations, all_sources
    """
    answer = state.get("answer_stream", "")
    sub_answers = state.get("sub_answers", [])

    # ── 分答汇总模式：汇总子答案生成最终回答 ──
    if sub_answers:
        logger.info(f"[aggregator] 分答汇总模式：汇总 {len(sub_answers)} 个子答案")
        query = state["query"]

        # 格式化子答案
        sub_answers_text = ""
        for idx, sa in enumerate(sub_answers):
            sq = sa.get("sub_query", "")
            ans = sa.get("answer", "")
            sub_answers_text += f"### 子问题 {idx+1}：{sq}\n\n{ans}\n\n---\n\n"

        # 处理历史
        history_text = ""
        raw_history = state.get("history", "") or ""
        if raw_history.strip():
            if len(raw_history) > 3000:
                history_summary = await _summarize_history(raw_history)
                history_text = f"历史会话记录：{history_summary}"
            else:
                history_text = f"历史会话记录：{raw_history}"

        synthesis_prompt = AGGREGATOR_SYNTHESIS_PROMPT.format(
            query=query,
            sub_answers=sub_answers_text,
            history=history_text,
        )

        logger.info(f"[aggregator] ===== 汇总提示词 =====\n{synthesis_prompt}\n===== END =====")

        try:
            _agg_llm = get_llm(state.get("model_name", ""))
            response = await _agg_llm.ainvoke(
                [HumanMessage(content=synthesis_prompt)],
                config={"metadata": {"node": "aggregator", "phase": "synthesis"}},
            )
            answer = response.content or ""
            logger.info(f"[aggregator] 汇总答案生成完成，长度: {len(answer)}")
            logger.info(f"[aggregator] 汇总答案:\n{answer}")
        except Exception as e:
            logger.error(f"[aggregator] 汇总答案生成失败: {e}")
            # 回退：简单拼接子答案
            answer = "\n\n".join(sa.get("answer", "") for sa in sub_answers)
            logger.warning("[aggregator] 回退到简单拼接模式")

    # ── 引用重编号：按答案中首次出现顺序重排为 1..K，并同步替换答案 ──
    answer_renum, pairs = renumber_citations(answer)
    context_sources = state.get("context_sources", [])
    index_to_source = {s.get("file_index"): s for s in context_sources}

    citation_details = []
    for p in pairs:
        old, new = p["old"], p["new"]
        src = index_to_source.get(old)
        if src is None:
            logger.warning(f"[aggregator] 引用编号 {old} 未匹配到来源文件")
        citation_details.append({
            "number": new,
            "tag": f"<sup>{new}</sup>",
            "old_number": old,
            "source_file": src.get("source_file", "") if src else "",
            "source_type": src.get("source_type", "") if src else "",
            "file_id": src.get("file_id", "") if src else "",
            "content_preview": src.get("content_preview", "") if src else "",
            "score": src.get("score", 0) if src else 0,
        })

    # 来源列表：只包含被引用的文件，按新编号 1..K 排序
    all_sources = []
    seen_files = set()
    for d in citation_details:
        sf = d["source_file"]
        if sf and sf not in seen_files:
            seen_files.add(sf)
            all_sources.append({
                "file_index": d["number"],
                "source_file": sf,
                "source_type": d["source_type"],
                "file_id": d["file_id"],
                "content_preview": d["content_preview"],
                "score": d["score"],
            })

    logger.info(f"[aggregator] 引用整理完成: 引用 {len(citation_details)} 条, 被引用文件 {len(all_sources)} 个")

    # 从答案中剥离 <sup>...</sup> 标签，正文保持干净
    answer_clean = re.sub(r'<sup>[^<]*</sup>', '', answer_renum)

    # 输出完整答案到日志（重编号后的版本，与 SSE 一致）
    logger.info(f"[aggregator] 完整答案:\n{answer_renum}")

    # 写入模块级结果注册表（供 SSE 层直接读取，避免依赖 on_chain_end 事件结构）
    # 通过 session_id 查找 SSE 层注册的 mutable dict
    from ._result_registry import result_sinks
    sid = state.get("session_id", "__default__")
    sink = result_sinks.get(sid)
    if sink is not None:
        sink["citations"] = citation_details
        sink["all_sources"] = all_sources
        logger.info(f"[aggregator] 已写入结果注册表: session={sid}, citations={len(citation_details)}")
    else:
        logger.warning(f"[aggregator] 结果注册表未找到 session={sid}，跳过写入")

    return {
        "citations": citation_details,
        "all_sources": all_sources,
        "answer_clean": answer_clean,
        "answer_stream": answer_renum,  # 重编号后的 <sup>，与 SSE 流式编号一致
        "answer_display": answer_renum,
    }
