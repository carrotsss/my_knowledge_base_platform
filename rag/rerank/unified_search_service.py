"""
统一检索服务层
=============
合并向量检索（Qdrant）和 ES 检索，支持多路召回 + 重排融合。

流程：
1. 根据配置调用向量检索和/或 ES 检索
2. 合并多路召回结果
3. 调用重排模型对结果进行重排
4. 返回最终结果
"""

import logging
import os
import sys
import time
from typing import List, Dict, Optional

# 确保项目根目录在 sys.path 中
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.dirname(_SCRIPT_DIR)
_PROJECT_ROOT = os.path.dirname(_RAG_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger(__name__)

# ===================== 从统一配置文件导入服务地址 =====================
from config.service_config import RERANK_SERVICE_URL, RERANK_MODEL

# 图谱默认 workspace
try:
    from config.service_config import LIGHTRAG_DEFAULT_WORKSPACE
except ImportError:
    LIGHTRAG_DEFAULT_WORKSPACE = "default"


def _get_reranker():
    """延迟导入 reranker.py 的 call_tei_rerank，避免循环依赖"""
    from rag.rerank.reranker import call_tei_rerank
    return call_tei_rerank


def rerank_results(
    query: str,
    results: List[Dict],
    top_k: int = 20,
    text_field: str = "content",
) -> List[Dict]:
    """
    对检索结果进行重排（使用 reranker.py 的 call_tei_rerank）

    Args:
        query: 查询文本
        results: 检索结果列表
        top_k: 重排后返回多少条
        text_field: 文本字段名

    Returns:
        重排后的结果列表
    """
    if not results:
        return []

    # 提取文档文本用于重排
    documents = []
    for r in results:
        text = r.get(text_field, "") or r.get("text", "") or r.get("summary", "") or r.get("content_text", "")
        if len(text) > 2048:
            text = text[:2048]
        documents.append(text if text.strip() else " ")

    # 调用 reranker.py 的重排服务（不截断，返回全部评分结果，由 balance_source_results 控制最终数量）
    call_tei_rerank = _get_reranker()
    rerank_out = call_tei_rerank(query=query, documents=documents, top_k=None)

    if not rerank_out:
        logger.warning("重排失败，返回原始结果")
        for i, r in enumerate(results[:top_k]):
            r["rerank_score"] = 0.0
            r["rerank_rank"] = i + 1
        return results[:top_k]

    # 将重排分数合并回原始结果（保留全部，不截断到 top_k）
    reranked = []
    for rank, item in enumerate(rerank_out, 1):
        orig_idx = item["index"]
        if orig_idx < len(results):
            result = results[orig_idx].copy()
            result["rerank_score"] = item["score"]
            result["rerank_rank"] = rank
            reranked.append(result)

    logger.info(f"[重排] 完成，共 {len(reranked)} 条（不截断，交由 balance_source_results 控制）")
    return reranked


def balance_source_results(
    results: List[Dict],
    top_k: int = 20,
    graph_max_ratio: float = 0.3,
    min_per_source: int = 2,
    graph_score_decay: float = 0.8,
    exclude_graph: bool = False,
) -> List[Dict]:
    """
    对重排后的结果进行来源配额平衡：
    1. 对图谱结果的重排分数做衰减（graph_score_decay）
    2. 限制图谱结果在最终 top_k 中的占比（graph_max_ratio，默认 30%）
    3. 确保每个来源至少有 min_per_source 条结果（配额保证）

    Args:
        results: 重排后的结果列表（已按 rerank_score 降序）
        top_k: 最终返回条数
        graph_max_ratio: 图谱结果最大占比（0.0-1.0）
        min_per_source: 每个来源最少保证条数
        graph_score_decay: 图谱结果分数衰减系数
        exclude_graph: 是否排除图谱结果（图谱单独追加，不占 top_k 名额）

    Returns:
        平衡后的结果列表
    """
    if not results:
        return []

    # 如果排除图谱，直接过滤掉 graph_rag 结果
    if exclude_graph:
        results = [r for r in results if r.get("source_type") != "graph_rag"]
        if not results:
            return []

    # Step 1: 对图谱结果应用分数衰减（仅在图谱参与排名时）
    if not exclude_graph:
        for r in results:
            if r.get("source_type") == "graph_rag":
                original_score = r.get("rerank_score", 0)
                r["rerank_score"] = round(original_score * graph_score_decay, 6)
                r["rerank_score_original"] = original_score

    # 按衰减后的分数重新排序
    results = sorted(results, key=lambda x: x.get("rerank_score", 0), reverse=True)

    # Step 2: 计算图谱上限
    graph_max = max(1, int(top_k * graph_max_ratio))

    # Step 3: 按来源分组（保持衰减后的分数顺序）
    by_source: Dict[str, List[Dict]] = {}
    for r in results:
        src = r.get("source_type", "unknown")
        by_source.setdefault(src, []).append(r)

    # Step 4: 按分数顺序选取，同时限制图谱占比
    selected: List[Dict] = []
    source_counts: Dict[str, int] = {}

    for r in results:
        if len(selected) >= top_k:
            break
        src = r.get("source_type", "unknown")
        count = source_counts.get(src, 0)

        # 图谱来源额外限制：不超过最大占比
        if src == "graph_rag" and count >= graph_max:
            continue

        selected.append(r)
        source_counts[src] = count + 1

    # Step 5: 配额保证 — 确保非图谱来源至少有 min_per_source 条
    non_graph_sources = [s for s in by_source.keys() if s != "graph_rag"]
    for src in non_graph_sources:
        current_count = source_counts.get(src, 0)
        if current_count < min_per_source and len(by_source.get(src, [])) > 0:
            # 还需要补充的条数
            need = min(min_per_source, len(by_source[src])) - current_count
            # 从该来源中找尚未被选中的结果（按分数顺序）
            already_ids = {
                id(item) for item in selected if item.get("source_type") == src
            }
            for r in by_source[src]:
                if need <= 0:
                    break
                if id(r) not in already_ids:
                    # 替换掉 selected 中最后一条（分数最低的）
                    if len(selected) >= top_k:
                        selected.pop()
                    selected.append(r)
                    source_counts[src] = source_counts.get(src, 0) + 1
                    need -= 1

    # Step 6: 补位 — 如果还有空位，用剩余最高分结果填充（不受来源限制）
    if len(selected) < top_k:
        selected_ids = {id(item) for item in selected}
        for r in results:
            if len(selected) >= top_k:
                break
            if id(r) not in selected_ids:
                selected.append(r)
                selected_ids.add(id(r))
        # 按分数重新排序
        selected = sorted(selected, key=lambda x: x.get("rerank_score", 0), reverse=True)

    return selected


# ===================== MMR 多样性选择 =====================
def apply_mmr(results: List[Dict], top_k: int, query: str, lambda_param: float = 0.7, text_field: str = "content") -> List[Dict]:
    """
    MMR（Maximal Marginal Relevance）多样性选择。
    在保证相关性的同时，减少结果之间的内容冗余。

    使用 bigram Jaccard 相似度衡量内容重叠，无需 embedding 开销。

    Args:
        results: 重排后的结果列表（已按 rerank_score 降序）
        top_k: 最终选取数量
        query: 原始查询（用于相关性参考）
        lambda_param: 相关性 vs 多样性权衡（0.7 = 70% 相关性 + 30% 多样性惩罚）
        text_field: 文本字段名

    Returns:
        MMR 选取后的结果列表（保持 rerank_score 不变）
    """
    if not results or len(results) <= top_k:
        return results

    # 提取文本并计算 bigram 集合
    texts = []
    bigrams_list = []
    for r in results:
        text = r.get(text_field, "") or r.get("text", "") or ""
        text = text[:1000]  # 限制长度避免计算开销
        texts.append(text)
        chars = list(text)
        bg = set()
        for i in range(len(chars) - 1):
            bg.add(chars[i] + chars[i+1])
        bigrams_list.append(bg)

    # MMR 贪心选取
    selected_indices = []
    remaining = set(range(len(results)))

    # 第一条：直接取 rerank_score 最高的
    first = max(remaining, key=lambda i: results[i].get("rerank_score", 0))
    selected_indices.append(first)
    remaining.remove(first)

    while len(selected_indices) < top_k and remaining:
        best_mmr = -float('inf')
        best_idx = None

        for i in remaining:
            # 相关性分
            rel = results[i].get("rerank_score", 0)
            # 与已选结果的最大相似度（bigram Jaccard）
            max_sim = 0.0
            for j in selected_indices:
                intersection = len(bigrams_list[i] & bigrams_list[j])
                union = len(bigrams_list[i] | bigrams_list[j])
                sim = intersection / union if union > 0 else 0.0
                if sim > max_sim:
                    max_sim = sim
            # MMR 分数
            mmr = lambda_param * rel - (1 - lambda_param) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = i

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining.remove(best_idx)
        else:
            break

    # 保持原始 rerank 排序顺序（而非 MMR 选取顺序）
    selected_indices.sort()
    mmr_results = [results[i] for i in selected_indices]
    logger.info(f"[MMR] 多样性选择: {len(results)} → {len(mmr_results)} 条 (λ={lambda_param})")
    return mmr_results


# ===================== 时间加权后处理 =====================
def _apply_time_boost(results: List[Dict], time_range: Dict, boost_factor: float = 1.3, penalty_factor: float = 0.8):
    """
    对检索结果应用时间加权（回退模式使用）。
    - 有 extracted_time 且在时间范围内 → 分数 × boost_factor
    - 有 extracted_time 但不在时间范围内 → 分数 × penalty_factor
    - 没有 extracted_time → 分数不变
    """
    if not results or not time_range:
        return

    start = time_range.get("start", "")
    end = time_range.get("end", "")

    for r in results:
        et = r.get("extracted_time", "")
        score = r.get("score", 0) or r.get("rerank_score", 0) or 0
        if et and start and end:
            # 简单字符串比较（YYYY-MM-DD 格式可正确排序）
            if start <= et <= end:
                r["score"] = round(score * boost_factor, 6)
                r["time_boosted"] = True
                logger.debug(f"[时间加权] 提分: {et} 在范围内, score {score} → {r['score']}")
            else:
                r["score"] = round(score * penalty_factor, 6)
                r["time_penalized"] = True
                logger.debug(f"[时间加权] 降分: {et} 不在范围内, score {score} → {r['score']}")
        # 没有 extracted_time 的不处理

    # 重新按分数排序
    results.sort(key=lambda x: x.get("score", 0), reverse=True)


# ===================== 统一检索主入口 =====================
def search(
    query: str,
    sources: List[str] = None,
    top_k: int = 20,
    use_rerank: bool = True,
    # 向量检索参数
    collection_name: str = None,
    strategy: str = "fusion",
    use_llm: bool = False,
    kw_method: str = "jieba",
    method_filter: str = None,
    role_filter: str = None,
    source_filter: str = None,
    file_directory: str = None,
    extracted_time: str = None,
    # ES 检索参数
    es_mode: str = "both",
    context_profile: str = "medium",
    use_query_rewrite: bool = False,
    rerank_min_score: float = None,
    father_index: str = "",
    fine_index: str = "",
    file_name: str = "",
) -> Dict:
    """
    统一检索主入口

    Args:
        query: 查询文本
        sources: 检索来源列表 ["vector", "es"]，默认全部
        top_k: 返回结果数
        use_rerank: 是否启用重排
        # 向量检索参数
        collection_name: Qdrant collection 名称
        strategy: 检索策略
        use_llm: 是否 LLM 查询重写
        kw_method: 关键词提取方法
        method_filter: 分块方法过滤
        role_filter: 角色过滤
        source_filter: 来源过滤
        file_directory: 文件目录过滤（精确匹配 Qdrant payload 中的 file_directory）
        extracted_time: 文档时间过滤（精确匹配 Qdrant payload 中的 extracted_time）
        # ES 检索参数
        es_mode: ES 检索模式 (both/father/fine)，默认 both 同时检索父块和子块
        context_profile: 上下文档位
        use_query_rewrite: 是否查询改写
        rerank_min_score: 重排最低分数阈值
        father_index: 自定义父块索引名（不传则使用默认配置）
        fine_index: 自定义子块索引名（不传则使用默认配置）
        file_name: 按文档名过滤（不传则不过滤）

    Returns:
        {
            "code": 200,
            "data": {
                "query": 原始查询,
                "sources": 使用的检索来源,
                "results": [...],
                "total": 结果数,
                "elapsed_seconds": 耗时
            }
        }
    """
    t0 = time.time()

    # 默认使用全部来源
    if sources is None:
        sources = ["vector", "es"]

    # ── 自动解析查询时间意图 ──
    time_range = None
    time_keyword_detected = False
    try:
        from tools.query_time_parser import parse_time_intent
        time_intent = parse_time_intent(query)
        if time_intent:
            time_range = time_intent
            time_keyword_detected = True
            logger.info(f"[统一检索] 检测到时间意图: keyword='{time_intent.get('keyword')}', "
                        f"range={time_intent.get('start')} ~ {time_intent.get('end')}")
    except Exception as e:
        logger.warning(f"[统一检索] 时间意图解析失败: {e}")

    logger.info(f"[统一检索] 开始 query='{query[:100]}', sources={sources}, top_k={top_k}, use_rerank={use_rerank}, "
                f"file_directory={file_directory}, extracted_time={extracted_time}, time_range={time_range}")

    all_results = []
    source_stats = {}

    # 1. 向量检索（Qdrant）
    if "vector" in sources:
        try:
            from rag.search.vector_search_service import search as vector_search

            # 清洗过滤参数
            _INVALID_FILTERS = {"string", "null", "undefined", "none", ""}
            if method_filter and method_filter.lower() in _INVALID_FILTERS:
                method_filter = None
            if role_filter and role_filter.lower() in _INVALID_FILTERS:
                role_filter = None
            if source_filter and source_filter.lower() in _INVALID_FILTERS:
                source_filter = None
            if file_directory and file_directory.lower() in _INVALID_FILTERS:
                file_directory = None
            if extracted_time and extracted_time.lower() in _INVALID_FILTERS:
                extracted_time = None

            vector_result = vector_search(
                query=query,
                collection_name=collection_name,
                strategy=strategy,
                use_llm=use_llm,
                top_k=top_k * 2 if use_rerank else top_k,  # 多召回用于重排
                kw_method=kw_method,
                method_filter=method_filter,
                role_filter=role_filter,
                source_filter=source_filter,
                file_directory=file_directory,
                extracted_time=extracted_time,
                time_range=time_range,
            )

            if vector_result.get("code") == 200:
                vector_data = vector_result.get("data", {})
                vector_results = vector_data.get("results", [])
                # 标记来源
                for r in vector_results:
                    r["source_type"] = "vector"
                    r["source_collection"] = vector_data.get("collection", "")
                all_results.extend(vector_results)
                source_stats["vector"] = len(vector_results)
                logger.info(f"[统一检索] 向量检索返回 {len(vector_results)} 条")
            else:
                logger.warning(f"[统一检索] 向量检索失败: {vector_result.get('error')}")
                source_stats["vector"] = 0

        except Exception as e:
            logger.error(f"[统一检索] 向量检索异常: {e}")
            source_stats["vector"] = 0

    # 2. ES 检索
    if "es" in sources:
        try:
            from rag.es.es_search_service import search as es_search

            es_result = es_search(
                query=query,
                mode=es_mode,
                top_k=top_k * 2 if use_rerank else top_k,
                context_profile=context_profile,
                use_rerank=False,  # 关闭 ES 内部重排，统一在最后重排
                use_query_rewrite=use_query_rewrite,
                rerank_min_score=rerank_min_score,
                skip_select=True,  # 跳过选块，返回全部召回结果由上层统一筛选
                father_index=father_index,
                fine_index=fine_index,
                file_name=file_name,
                file_directory=file_directory or "",
                extracted_time=extracted_time or "",
                time_range=time_range,
            )

            if es_result.get("code") == 200:
                es_data = es_result.get("data", {})
                es_results = es_data.get("results", [])
                # 标记来源并统一字段
                for r in es_results:
                    r["source_type"] = "es"
                    r["source_collection"] = es_data.get("mode", "")
                    # 统一文本字段
                    r["content"] = r.get("content_text", "") or r.get("summary", "")
                    r["text"] = r.get("content_text", "") or r.get("summary", "")
                    r["source_file"] = r.get("doc_name", "")
                    r["title"] = r.get("summary", "")[:100] if r.get("summary") else ""
                all_results.extend(es_results)
                source_stats["es"] = len(es_results)
                logger.info(f"[统一检索] ES 检索返回 {len(es_results)} 条")
            else:
                logger.warning(f"[统一检索] ES 检索失败: {es_result.get('error')}")
                source_stats["es"] = 0

        except Exception as e:
            logger.error(f"[统一检索] ES 检索异常: {e}")
            source_stats["es"] = 0

    # 3. 图谱检索
    if "graph_rag" in sources:
        try:
            from rag.graph_rag.graph_rag_client import query_knowledge

            # 使用配置中的默认工作区进行图谱检索
            workspace = collection_name or LIGHTRAG_DEFAULT_WORKSPACE
            graph_result = query_knowledge(
                workspace=workspace,
                query=query,
                timeout=60
            )

            if graph_result and isinstance(graph_result, dict):
                # 处理图谱检索结果
                entities = graph_result.get("entities", [])
                relationships = graph_result.get("relationships", [])
                
                # 将实体和关系转换为统一格式
                graph_results = []
                
                # 添加实体结果
                for entity in entities:
                    graph_results.append({
                        "content": f"实体: {entity.get('entity_name', '')} - {entity.get('description', '')}",
                        "text": f"实体: {entity.get('entity_name', '')} - {entity.get('description', '')}",
                        "source_file": "knowledge_graph",
                        "source_type": "graph_rag",
                        "score": entity.get('score', 0.0),
                        "entity_type": entity.get('entity_type', ''),
                        "entity_name": entity.get('entity_name', ''),
                    })
                
                # 添加关系结果
                for relation in relationships:
                    graph_results.append({
                        "content": f"关系: {relation.get('src_id', '')} -> {relation.get('tgt_id', '')} - {relation.get('description', '')}",
                        "text": f"关系: {relation.get('src_id', '')} -> {relation.get('tgt_id', '')} - {relation.get('description', '')}",
                        "source_file": "knowledge_graph",
                        "source_type": "graph_rag",
                        "score": relation.get('score', 0.0),
                        "relationship": f"{relation.get('src_id', '')} -> {relation.get('tgt_id', '')}",
                    })

                all_results.extend(graph_results)
                source_stats["graph_rag"] = len(graph_results)
                logger.info(f"[统一检索] 图谱检索返回 {len(graph_results)} 条")
            else:
                logger.warning(f"[统一检索] 图谱检索失败或返回格式错误")
                source_stats["graph_rag"] = 0

        except Exception as e:
            logger.error(f"[统一检索] 图谱检索异常: {e}")
            source_stats["graph_rag"] = 0

    # 3.5 时间过滤回退逻辑
    # 如果检测到时间关键词但结果太少（<3条），回退到无过滤 + 时间加权
    if time_keyword_detected and len(all_results) < 3:
        logger.info(f"[统一检索] 时间过滤后结果不足 ({len(all_results)} 条 < 3)，回退到无时间过滤模式")
        # 重新检索（不带时间过滤）
        all_results = []
        source_stats = {}

        if "vector" in sources:
            try:
                from rag.search.vector_search_service import search as vector_search
                vector_result = vector_search(
                    query=query,
                    collection_name=collection_name,
                    strategy=strategy,
                    use_llm=use_llm,
                    top_k=top_k * 2 if use_rerank else top_k,
                    kw_method=kw_method,
                    method_filter=method_filter,
                    role_filter=role_filter,
                    source_filter=source_filter,
                    file_directory=file_directory,
                    extracted_time=extracted_time,
                    # 不传 time_range，回退到无时间过滤
                )
                if vector_result.get("code") == 200:
                    vector_data = vector_result.get("data", {})
                    vector_results = vector_data.get("results", [])
                    for r in vector_results:
                        r["source_type"] = "vector"
                        r["source_collection"] = vector_data.get("collection", "")
                    all_results.extend(vector_results)
                    source_stats["vector"] = len(vector_results)
                    logger.info(f"[统一检索] 回退向量检索返回 {len(vector_results)} 条")
            except Exception as e:
                logger.error(f"[统一检索] 回退向量检索异常: {e}")

        if "es" in sources:
            try:
                from rag.es.es_search_service import search as es_search
                es_result = es_search(
                    query=query,
                    mode=es_mode,
                    top_k=top_k * 2 if use_rerank else top_k,
                    context_profile=context_profile,
                    use_rerank=False,
                    use_query_rewrite=use_query_rewrite,
                    rerank_min_score=rerank_min_score,
                    skip_select=True,
                    father_index=father_index,
                    fine_index=fine_index,
                    file_name=file_name,
                    file_directory=file_directory or "",
                    extracted_time=extracted_time or "",
                    # 不传 time_range
                )
                if es_result.get("code") == 200:
                    es_data = es_result.get("data", {})
                    es_results = es_data.get("results", [])
                    for r in es_results:
                        r["source_type"] = "es"
                        r["source_collection"] = es_data.get("mode", "")
                        r["content"] = r.get("content_text", "") or r.get("summary", "")
                        r["text"] = r.get("content_text", "") or r.get("summary", "")
                        r["source_file"] = r.get("doc_name", "")
                        r["title"] = r.get("summary", "")[:100] if r.get("summary") else ""
                    all_results.extend(es_results)
                    source_stats["es"] = len(es_results)
                    logger.info(f"[统一检索] 回退 ES 检索返回 {len(es_results)} 条")
            except Exception as e:
                logger.error(f"[统一检索] 回退 ES 检索异常: {e}")

        # 对回退结果应用时间加权
        _apply_time_boost(all_results, time_range)
        logger.info(f"[统一检索] 时间加权完成，共 {len(all_results)} 条结果")

    # 4. 重排
    if use_rerank and all_results:
        logger.info(f"[统一检索] 开始重排 (共 {len(all_results)} 条)")
        final_results = rerank_results(
            query=query,
            results=all_results,
            top_k=top_k,
        )
        # rerank_results 返回全部评分结果，这里截取到 top_k
        final_results = final_results[:top_k]
    else:
        # 不重排，直接截取
        final_results = all_results[:top_k]
        for i, r in enumerate(final_results):
            r["rerank_rank"] = i + 1
            r["rerank_score"] = r.get("score", 0)

    # 5. 重新编号
    for i, r in enumerate(final_results, 1):
        r["rank"] = i

    elapsed = round(time.time() - t0, 2)
    logger.info(f"[统一检索] 完成, 耗时={elapsed}s, 返回 {len(final_results)} 条")

    return {
        "code": 200,
        "data": {
            "query": query,
            "sources": sources,
            "source_stats": source_stats,
            "results": final_results,
            "total": len(final_results),
            "elapsed_seconds": elapsed,
        }
    }


# ===================== 获取可用数据源 =====================
def list_sources() -> Dict:
    """获取所有可用的检索数据源"""
    sources = {}

    # 向量检索数据源
    try:
        from rag.search.vector_search_service import list_collections
        collections = list_collections()
        sources["vector"] = {
            "status": "available",
            "collections": collections,
            "total_collections": len(collections),
        }
    except Exception as e:
        sources["vector"] = {"status": "error", "error": str(e)}

    # ES 数据源
    try:
        from rag.es.es_search_service import list_indices
        indices = list_indices()
        sources["es"] = {
            "status": "available",
            "indices": indices,
            "total_indices": len(indices),
        }
    except Exception as e:
        sources["es"] = {"status": "error", "error": str(e)}
        
    # 图谱检索数据源
    try:
        from rag.graph_rag.graph_rag_client import is_available
        graph_available = is_available()
        sources["graph_rag"] = {
            "status": "available" if graph_available else "unavailable",
            "service": "LightRAG",
        }
    except Exception as e:
        sources["graph_rag"] = {"status": "error", "error": str(e)}

    return sources


# ===================== 获取检索参数说明 =====================
def get_search_params() -> Dict:
    """返回统一检索支持的参数说明"""
    return {
        "sources": {
            "vector": "Qdrant 向量检索（语义匹配）",
            "es": "Elasticsearch 检索（BM25 + 向量混合）",
            "graph_rag": "LightRAG 知识图谱检索",
        },
        "vector_params": {
            "collection_name": "指定 collection 名称（不传则自动选择）",
            "strategy": "检索策略: single / multi / fusion / hybrid",
            "use_llm": "是否启用 LLM 查询重写",
            "kw_method": "关键词提取: jieba / llm / combine",
            "method_filter": "过滤分块方法: design / hierarchy / semantic",
            "role_filter": "过滤块角色: parent / child / search / chunk",
            "source_filter": "过滤来源文件",
        },
        "es_params": {
            "es_mode": "检索模式: both(父块+子块并发,默认) / father(父块直查) / fine(子块→父块聚合)",
            "context_profile": "上下文档位: small / medium / large / xlarge",
            "use_query_rewrite": "是否启用 LLM 查询改写",
        },
        "graph_params": {
            "collection_name": "指定图谱工作区名称（不传则使用默认）",
        },
        "common_params": {
            "sources": "检索来源列表: ['vector', 'es', 'graph_rag'] 或其中任意组合",
            "top_k": "返回结果数 (1-50)",
            "use_rerank": "是否启用重排模型",
        },
        "rerank_model": RERANK_MODEL,
        "rerank_service": RERANK_SERVICE_URL,
    }