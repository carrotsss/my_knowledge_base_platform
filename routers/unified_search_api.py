"""
知识中台 - 统一检索服务路由
合并向量检索（Qdrant）、ES 检索和知识图谱，支持多路并行召回 + 重排融合
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config.service_config import LIGHTRAG_DEFAULT_WORKSPACE

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag/unified_search", tags=["统一检索服务"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class UnifiedSearchRequest(BaseModel):
    """统一检索请求体"""
    query: str = Field(..., description="检索查询文本", min_length=1, max_length=2000)
    sources: Optional[List[str]] = Field(
        None,
        description="检索来源列表: ['vector', 'es', 'graph_rag']，不传则默认三路全开"
    )
    top_k: Optional[int] = Field(10, description="返回结果数量 (1-50)", ge=1, le=50)
    use_rerank: Optional[bool] = Field(True, description="是否启用重排模型")

    # 向量检索参数
    collection_name: Optional[str] = Field(None, description="指定 Qdrant collection 名称")
    strategy: Optional[str] = Field("fusion", description="向量检索策略: single / multi / fusion / hybrid")
    use_llm: Optional[bool] = Field(False, description="是否启用 LLM 查询重写（向量检索）")
    kw_method: Optional[str] = Field("jieba", description="关键词提取: jieba / llm / combine")
    method_filter: Optional[str] = Field(None, description="过滤分块方法: design / hierarchy / semantic")
    role_filter: Optional[str] = Field(None, description="过滤块角色: parent / child / search / chunk")
    source_filter: Optional[str] = Field(None, description="过滤来源文件")

    # ES 检索参数
    es_mode: Optional[str] = Field("both", description="ES 检索模式: both / father / fine")
    context_profile: Optional[str] = Field("medium", description="上下文档位: small / medium / large / xlarge")
    use_query_rewrite: Optional[bool] = Field(False, description="是否启用 LLM 查询改写（ES 检索）")
    rerank_min_score: Optional[float] = Field(None, description="重排最低分数阈值")
    es_father_index: Optional[str] = Field("", description="自定义 ES 父块索引名（不传则使用默认配置）")
    es_fine_index: Optional[str] = Field("", description="自定义 ES 子块索引名（不传则使用默认配置）")
    file_name: Optional[str] = Field("", description="按文档名过滤检索结果（不传则不过滤，只返回指定文档的块）")

    # LightRAG 知识图谱参数
    graph_rag_workspace: Optional[str] = Field(None, description="LightRAG 工作区名称，不传则使用默认 workspace")


# ─── 接口 ──────────────────────────────────────────────────────────────────────

@router.get("/sources", summary="获取可用数据源列表")
async def list_sources_api():
    """
    获取所有可用的检索数据源，包括向量库 Collection 和 ES 索引。
    """
    try:
        from rag.rerank.unified_search_service import list_sources as svc_list_sources
        sources = svc_list_sources()
        return {
            "code": 200,
            "data": sources,
        }
    except Exception as e:
        logger.error(f"获取数据源列表失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取数据源列表失败: {str(e)}")


@router.get("/params", summary="获取检索参数说明")
async def list_search_params():
    """返回统一检索支持的所有参数说明"""
    try:
        from rag.rerank.unified_search_service import get_search_params as svc_get_params
        params = svc_get_params()
        return {
            "code": 200,
            "data": params,
        }
    except Exception as e:
        logger.error(f"获取检索参数失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取检索参数失败: {str(e)}")


@router.post("/search", summary="统一检索（向量 + ES + 知识图谱 + 重排）")
async def unified_search_api(req: UnifiedSearchRequest):
    """
    统一检索接口，支持多路召回 + 重排融合：

    **检索来源（sources）：**
    - `vector`: Qdrant 向量检索（语义匹配）
    - `es`: Elasticsearch 检索（BM25 + 向量混合）
    - `graph_rag`: LightRAG 知识图谱查询（实体/关系）
    - 不传则默认三路全开 ['vector', 'es', 'graph_rag']

    **重排：**
    - 多路召回结果合并后，调用 BGE Reranker 重排模型统一重排
    - 可通过 `use_rerank=false` 关闭重排

    **向量检索参数：**
    - `collection_name`: 指定 collection
    - `strategy`: single / multi / fusion / hybrid
    - `use_llm`: LLM 查询重写
    - `method_filter` / `role_filter` / `source_filter`: 过滤条件

    **ES 检索参数：**
    - `es_mode`: father(父块直查) / fine(子块→父块聚合)
    - `context_profile`: small / medium / large / xlarge
    - `use_query_rewrite`: LLM 查询改写

    **知识图谱参数：**
    - `graph_rag_workspace`: LightRAG 工作区名称，不传则使用默认 workspace
    """
    _api_t0 = time.time()
    logger.info(f"[统一检索服务] ====== 开始 ====== query='{req.query[:100]}', "
                f"sources={req.sources}, top_k={req.top_k}, use_rerank={req.use_rerank}")

    try:
        # ── 解析 sources ──
        # 不传则默认三路全开
        enabled_sources = req.sources if req.sources else ["vector", "es", "graph_rag"]
        valid_sources = {"vector", "es", "graph_rag"}
        enabled_sources = [s for s in enabled_sources if s in valid_sources]
        if not enabled_sources:
            enabled_sources = ["vector", "es", "graph_rag"]

        use_graph_rag = "graph_rag" in enabled_sources
        # graph_rag 没有指定 workspace 时，使用默认 workspace
        graph_workspace = req.graph_rag_workspace
        if use_graph_rag and not graph_workspace:
            graph_workspace = LIGHTRAG_DEFAULT_WORKSPACE
            logger.info(f"[统一检索服务] graph_rag 未指定 workspace，使用默认: {graph_workspace}")
        svc_sources = [s for s in enabled_sources if s != "graph_rag"]

        # 多路召回时，每路多召回一些，留给最终统一重排
        recall_k = req.top_k * 3 if req.use_rerank else req.top_k

        all_results: List[Dict] = []
        source_stats: Dict[str, int] = {s: 0 for s in enabled_sources}
        graph_rag_data = None

        # ── 1. 向量 + ES 检索（多召回，不截断到 top_k） ──
        if svc_sources:
            try:
                from rag.rerank.unified_search_service import search as svc_search

                result = svc_search(
                    query=req.query,
                    sources=svc_sources,
                    top_k=recall_k,  # 多召回，不提前截断
                    use_rerank=False,  # 不在这里重排，留到最后统一重排
                    # 向量检索参数
                    collection_name=req.collection_name,
                    strategy=req.strategy,
                    use_llm=req.use_llm,
                    kw_method=req.kw_method,
                    method_filter=req.method_filter,
                    role_filter=req.role_filter,
                    source_filter=req.source_filter,
                    # ES 检索参数
                    es_mode=req.es_mode,
                    context_profile=req.context_profile,
                    use_query_rewrite=req.use_query_rewrite,
                    rerank_min_score=req.rerank_min_score,
                    father_index=req.es_father_index,
                    fine_index=req.es_fine_index,
                    file_name=req.file_name,
                )

                if result.get("code") == 200:
                    data = result.get("data", {})
                    items = data.get("results", [])
                    all_results.extend(items)
                    for s in svc_sources:
                        source_stats[s] = sum(1 for r in items if r.get("source_type") == s)
                    logger.info(f"[统一检索服务] 向量+ES 召回 {len(items)} 条")
                else:
                    logger.warning(f"[统一检索服务] 向量+ES 检索失败: {result.get('error')}")

            except Exception as e:
                logger.error(f"[统一检索服务] 向量+ES 检索异常: {e}", exc_info=True)

        # ── 2. 知识图谱查询 ──
        if use_graph_rag and graph_workspace:
            try:
                from rag.graph_rag.graph_rag_client import query_knowledge
                logger.info(f"[统一检索服务] 调用知识图谱: workspace={graph_workspace}")

                graph_result = query_knowledge(
                    workspace=graph_workspace,
                    query=req.query
                )

                entities = graph_result.get("entities", [])
                relationships = graph_result.get("relationships", [])
                graph_timings = graph_result.get("timings", {})

                # 将实体转换为统一结果格式
                for ent in entities:
                    all_results.append({
                        "content": ent.get("description", ""),
                        "source_type": "graph_rag",
                        "source_file": f"[实体] {ent.get('entity_name', '')}",
                        "entity_name": ent.get("entity_name", ""),
                        "entity_type": ent.get("entity_type", ""),
                        "score": ent.get("score", 0),
                        "graph_type": "entity",
                    })

                # 将关系转换为统一结果格式
                for rel in relationships:
                    all_results.append({
                        "content": rel.get("description", ""),
                        "source_type": "graph_rag",
                        "source_file": f"[关系] {rel.get('src_id', '')} → {rel.get('tgt_id', '')}",
                        "src_id": rel.get("src_id", ""),
                        "tgt_id": rel.get("tgt_id", ""),
                        "score": rel.get("score", 0),
                        "graph_type": "relationship",
                    })

                source_stats["graph_rag"] = len(entities) + len(relationships)
                graph_rag_data = {
                    "entities_count": len(entities),
                    "relationships_count": len(relationships),
                    "timings": graph_timings,
                }

                logger.info(f"[统一检索服务] 知识图谱返回: entities={len(entities)}, "
                            f"relationships={len(relationships)}")

            except Exception as e:
                logger.warning(f"[统一检索服务] 知识图谱查询失败（不影响其他结果）: {e}")
                graph_rag_data = {"error": str(e)}

        # ── 3. 统一重排（所有来源的结果一起参与） ──
        if req.use_rerank and len(all_results) > 1:
            try:
                from rag.rerank.unified_search_service import rerank_results, balance_source_results
                all_results = rerank_results(
                    query=req.query,
                    results=all_results,
                    top_k=req.top_k,
                    text_field="content"
                )
                # 来源配额平衡：图谱分数衰减 + 占比限制 + 最低配额
                all_results = balance_source_results(
                    results=all_results,
                    top_k=req.top_k,
                )
                logger.info(f"[统一检索服务] 统一重排+配额平衡完成，返回 {len(all_results)} 条")
            except Exception as e:
                logger.warning(f"[统一检索服务] 重排失败，截取前 top_k 条: {e}")
                all_results = all_results[:req.top_k]
        else:
            all_results = all_results[:req.top_k]

        # 重新编号
        for i, _r in enumerate(all_results):
            _r["rank"] = i + 1

        _total_elapsed = time.time() - _api_t0

        logger.info(f"[统一检索服务] ====== 完成 ====== 总耗时: {_total_elapsed:.2f}s, "
                    f"sources={source_stats}, 返回 {len(all_results)} 条")

        # 日志打印每条检索结果
        for _r in all_results:
            logger.info(f"[统一检索服务]   Top{_r.get('rank', '?'):2d} | "
                        f"rerank_score={_r.get('rerank_score', 0):.6f} | "
                        f"source_type={_r.get('source_type', '?')} | "
                        f"source={(_r.get('source_file', ''))[:50]} | "
                        f"content={(_r.get('content', '') or _r.get('text', ''))[:100]}")

        if not all_results:
            logger.warning(f"[统一检索服务] 检索结果为空! query='{req.query[:100]}'")

        # 统计最终结果中各来源的数量
        final_source_stats: Dict[str, int] = {}
        for _r in all_results:
            st = _r.get("source_type", "unknown")
            final_source_stats[st] = final_source_stats.get(st, 0) + 1
        logger.info(f"[统一检索服务] 最终来源分布: {final_source_stats}")

        return {
            "code": 200,
            "data": {
                "query": req.query,
                "sources": enabled_sources,
                "source_stats": source_stats,
                "final_source_stats": final_source_stats,
                "results": all_results,
                "total": len(all_results),
                "graph_rag": graph_rag_data,
                "elapsed_seconds": round(_total_elapsed, 2),
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        _total_elapsed = time.time() - _api_t0
        logger.error(f"[统一检索服务] 失败, 耗时: {_total_elapsed:.2f}s, 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"统一检索失败: {str(e)}")


# ─── 聚合检索请求模型 ────────────────────────────────────────────────────────────

class AggregateSearchRequest(BaseModel):
    """聚合检索请求体：多路并行 + 统一重排"""
    query: str = Field(..., description="检索查询文本", min_length=1, max_length=2000)
    sources: Optional[List[str]] = Field(
        None,
        description="检索来源列表: ['vector', 'es', 'graph_rag']，不传则默认三路全开"
    )
    top_k: Optional[int] = Field(10, description="最终返回结果数量 (1-50)", ge=1, le=50)
    use_rerank: Optional[bool] = Field(True, description="是否启用重排模型")

    # 向量检索参数
    collection_name: Optional[str] = Field(None, description="指定 Qdrant collection 名称")
    strategy: Optional[str] = Field("fusion", description="向量检索策略: single / multi / fusion / hybrid")
    use_llm: Optional[bool] = Field(False, description="是否启用 LLM 查询重写（向量检索）")
    kw_method: Optional[str] = Field("jieba", description="关键词提取: jieba / llm / combine")
    method_filter: Optional[str] = Field(None, description="过滤分块方法")
    role_filter: Optional[str] = Field(None, description="过滤块角色")
    source_filter: Optional[str] = Field(None, description="过滤来源文件")

    # ES 检索参数
    es_mode: Optional[str] = Field("both", description="ES 检索模式: both / father / fine")
    context_profile: Optional[str] = Field("medium", description="上下文档位")
    use_query_rewrite: Optional[bool] = Field(False, description="是否启用 LLM 查询改写（ES 检索）")
    es_father_index: Optional[str] = Field("", description="自定义 ES 父块索引名（不传则使用默认配置）")
    es_fine_index: Optional[str] = Field("", description="自定义 ES 子块索引名（不传则使用默认配置）")
    file_name: Optional[str] = Field("", description="按文档名过滤检索结果（不传则不过滤，只返回指定文档的块）")

    # LightRAG 知识图谱参数
    graph_rag_workspace: Optional[str] = Field(None, description="LightRAG 工作区名称，不传则使用默认 workspace")


# ─── 聚合检索接口 ────────────────────────────────────────────────────────────────

def _do_vector_search(req: AggregateSearchRequest, recall_k: int) -> Dict[str, Any]:
    """执行向量检索（在线程池中运行）"""
    from rag.search.vector_search_service import search as vector_search

    _INVALID_FILTERS = {"string", "null", "undefined", "none", ""}
    method_filter = req.method_filter
    role_filter = req.role_filter
    source_filter = req.source_filter
    if method_filter and method_filter.lower() in _INVALID_FILTERS:
        method_filter = None
    if role_filter and role_filter.lower() in _INVALID_FILTERS:
        role_filter = None
    if source_filter and source_filter.lower() in _INVALID_FILTERS:
        source_filter = None

    result = vector_search(
        query=req.query,
        collection_name=req.collection_name,
        strategy=req.strategy,
        use_llm=req.use_llm,
        top_k=recall_k,
        kw_method=req.kw_method,
        method_filter=method_filter,
        role_filter=role_filter,
        source_filter=source_filter,
    )
    if result.get("code") != 200:
        logger.warning(f"[聚合检索] 向量检索失败: {result.get('error')}")
        return {"results": [], "stats": {"vector": 0}}

    items = result.get("data", {}).get("results", [])
    for r in items:
        r["source_type"] = "vector"
    return {"results": items, "stats": {"vector": len(items)}}


def _do_es_search(req: AggregateSearchRequest, recall_k: int) -> Dict[str, Any]:
    """执行 ES 检索（在线程池中运行）"""
    from rag.es.es_search_service import search as es_search

    result = es_search(
        query=req.query,
        top_k=recall_k,
        mode=req.es_mode,
        context_profile=req.context_profile,
        use_rerank=False,  # 聚合接口统一重排，不在 ES 内部重排
        use_query_rewrite=req.use_query_rewrite,
        skip_select=True,  # 跳过选块，返回全部召回结果由上层统一筛选
        father_index=req.es_father_index,
        fine_index=req.es_fine_index,
        file_name=req.file_name,
    )
    if result.get("code") != 200:
        logger.warning(f"[聚合检索] ES 检索失败: {result.get('error')}")
        return {"results": [], "stats": {"es": 0}}

    items = result.get("data", {}).get("results", [])
    for r in items:
        r["source_type"] = "es"
    return {"results": items, "stats": {"es": len(items)}}


def _do_graph_rag_search(req: AggregateSearchRequest, workspace: str = None) -> Dict[str, Any]:
    """执行知识图谱查询（在线程池中运行）"""
    graph_workspace = workspace or req.graph_rag_workspace or LIGHTRAG_DEFAULT_WORKSPACE

    from rag.graph_rag.graph_rag_client import query_knowledge

    graph_result = query_knowledge(
        workspace=graph_workspace,
        query=req.query
    )

    entities = graph_result.get("entities", [])
    relationships = graph_result.get("relationships", [])
    graph_timings = graph_result.get("timings", {})

    items = []
    for ent in entities:
        items.append({
            "content": ent.get("description", ""),
            "source_type": "graph_rag",
            "source_file": f"[实体] {ent.get('entity_name', '')}",
            "entity_name": ent.get("entity_name", ""),
            "entity_type": ent.get("entity_type", ""),
            "score": ent.get("score", 0),
            "graph_type": "entity",
        })
    for rel in relationships:
        items.append({
            "content": rel.get("description", ""),
            "source_type": "graph_rag",
            "source_file": f"[关系] {rel.get('src_id', '')} → {rel.get('tgt_id', '')}",
            "src_id": rel.get("src_id", ""),
            "tgt_id": rel.get("tgt_id", ""),
            "score": rel.get("score", 0),
            "graph_type": "relationship",
        })

    meta = {
        "entities_count": len(entities),
        "relationships_count": len(relationships),
        "timings": graph_timings,
    }
    return {"results": items, "stats": {"graph_rag": len(items)}, "meta": meta}


@router.post("/aggregate", summary="聚合检索（多路并行 + 统一重排）")
async def aggregate_search_api(req: AggregateSearchRequest):
    """
    聚合检索接口：多路并行召回 + 统一重排 + 聚合输出

    **流程：**
    1. **并行召回**：根据 sources 参数选择数据源，并行执行检索
    2. **结果合并**：多路结果统一为标准格式
    3. **统一重排**：调用 BGE Reranker 对所有结果统一打分排序
    4. **聚合输出**：返回最终排序结果 + 各来源统计

    **sources 参数说明：**
    - `['vector']`: 仅向量检索
    - `['es']`: 仅 ES 检索
    - `['graph_rag']`: 仅知识图谱（需配合 graph_rag_workspace）
    - `['vector', 'es']`: 向量 + ES
    - `['vector', 'es', 'graph_rag']`: 三路全开
    - 不传则默认三路全开 ['vector', 'es', 'graph_rag']

    **请求示例：**
    ```json
    {
      "query": "合规风控会议内容",
      "sources": ["vector", "es", "graph_rag"],
      "top_k": 10,
      "graph_rag_workspace": "policies"
    }
    ```
    """
    _api_t0 = time.time()
    recall_k = req.top_k * 2 if req.use_rerank else req.top_k

    # 解析 sources：不传则默认三路全开
    enabled_sources = req.sources if req.sources else ["vector", "es", "graph_rag"]
    # 去重并校验
    valid_sources = {"vector", "es", "graph_rag"}
    enabled_sources = [s for s in enabled_sources if s in valid_sources]
    if not enabled_sources:
        enabled_sources = ["vector", "es", "graph_rag"]

    # graph_rag 没有指定 workspace 时，使用默认 workspace
    graph_workspace = req.graph_rag_workspace
    if "graph_rag" in enabled_sources and not graph_workspace:
        graph_workspace = LIGHTRAG_DEFAULT_WORKSPACE
        logger.info(f"[聚合检索] graph_rag 未指定 workspace，使用默认: {graph_workspace}")

    logger.info(f"[聚合检索] ====== 开始 ====== query='{req.query[:100]}', "
                f"sources={enabled_sources}, top_k={req.top_k}, recall_k={recall_k}, "
                f"use_rerank={req.use_rerank}, graph_workspace={graph_workspace}")

    # ── 1. 多路并行召回 ────────────────────────────────────────────────────────
    all_results: List[Dict] = []
    source_stats: Dict[str, int] = {s: 0 for s in enabled_sources}
    graph_meta = None
    errors: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=len(enabled_sources)) as executor:
        futures = {}

        if "vector" in enabled_sources:
            futures[executor.submit(_do_vector_search, req, recall_k)] = "vector"

        if "es" in enabled_sources:
            futures[executor.submit(_do_es_search, req, recall_k)] = "es"

        if "graph_rag" in enabled_sources:
            futures[executor.submit(_do_graph_rag_search, req, graph_workspace)] = "graph_rag"

        for future in as_completed(futures):
            source_name = futures[future]
            try:
                result = future.result()
                items = result.get("results", [])
                stats = result.get("stats", {})
                all_results.extend(items)
                source_stats.update(stats)

                if source_name == "graph_rag":
                    graph_meta = result.get("meta")

                logger.info(f"[聚合检索] {source_name} 返回 {len(items)} 条")

            except Exception as e:
                errors[source_name] = str(e)
                logger.warning(f"[聚合检索] {source_name} 查询失败: {e}")

    _recall_elapsed = time.time() - _api_t0
    logger.info(f"[聚合检索] 多路召回完成, 共 {len(all_results)} 条, 耗时 {_recall_elapsed:.2f}s")

    # ── 2. 统一重排 ──────────────────────────────────────────────────────────
    if req.use_rerank and len(all_results) > 1:
        try:
            from rag.rerank.unified_search_service import rerank_results, balance_source_results
            all_results = rerank_results(
                query=req.query,
                results=all_results,
                top_k=req.top_k,
                text_field="content"
            )
            # 来源配额平衡：图谱分数衰减 + 占比限制 + 最低配额
            all_results = balance_source_results(
                results=all_results,
                top_k=req.top_k,
            )
            logger.info(f"[聚合检索] 重排+配额平衡完成，返回 {len(all_results)} 条")
        except Exception as e:
            logger.warning(f"[聚合检索] 重排失败，截取前 top_k 条: {e}")
            all_results = all_results[:req.top_k]
    else:
        all_results = all_results[:req.top_k]

    # 重新编号
    for i, _r in enumerate(all_results):
        _r["rank"] = i + 1

    _total_elapsed = time.time() - _api_t0

    logger.info(f"[聚合检索] ====== 完成 ====== 总耗时: {_total_elapsed:.2f}s, "
                f"sources={source_stats}, 返回 {len(all_results)} 条")

    # 日志打印每条结果
    for _r in all_results:
        logger.info(f"[聚合检索]   Top{_r.get('rank', '?'):2d} | "
                    f"rerank={_r.get('rerank_score', 0):.4f} | "
                    f"src={_r.get('source_type', '?'):8s} | "
                    f"{_r.get('source_file', '')[:40]} | "
                    f"{(_r.get('content', ''))[:80]}")

    if not all_results:
        logger.warning(f"[聚合检索] 检索结果为空! query='{req.query[:100]}'")

    # 统计最终结果中各来源的数量
    final_source_stats: Dict[str, int] = {}
    for _r in all_results:
        st = _r.get("source_type", "unknown")
        final_source_stats[st] = final_source_stats.get(st, 0) + 1
    logger.info(f"[聚合检索] 最终来源分布: {final_source_stats}")

    return {
        "code": 200,
        "data": {
            "query": req.query,
            "sources": enabled_sources,
            "results": all_results,
            "total": len(all_results),
            "source_stats": source_stats,
            "final_source_stats": final_source_stats,
            "graph_rag": graph_meta,
            "errors": errors if errors else None,
            "timings": {
                "recall_seconds": round(_recall_elapsed, 2),
                "total_seconds": round(_total_elapsed, 2),
            },
        }
    }
