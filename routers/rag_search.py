"""
知识中台 - RAG 向量检索路由
封装 vector_search.py 核心能力，对外提供 REST API
"""
import asyncio
import io
import contextlib
import logging
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag/rag_searcher", tags=["RAG向量检索"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class VectorSearchRequest(BaseModel):
    """向量检索请求体"""
    query: str = Field(..., description="检索查询文本", min_length=1, max_length=2000)
    collection_name: Optional[str] = Field(None, description="指定 collection 名称，不传则自动选择第一个")
    strategy: Optional[str] = Field("fusion", description="检索策略: single / multi / fusion / hybrid")
    use_llm: Optional[bool] = Field(True, description="是否启用 LLM 查询重写")
    top_k: Optional[int] = Field(10, description="返回结果数量 (1-50)", ge=1, le=50)
    kw_method: Optional[str] = Field("jieba", description="关键词提取方法: jieba / llm / combine")
    method_filter: Optional[str] = Field(None, description="过滤分块方法: design / hierarchy / semantic")
    role_filter: Optional[str] = Field(None, description="过滤块角色: parent / child / search / chunk")
    source_filter: Optional[str] = Field(None, description="过滤来源文件 (精确匹配)")


class CollectionInfo(BaseModel):
    """Collection 信息"""
    name: str
    qdrant_path: str
    client_type: str
    dimension: int
    points_count: int
    named_vectors: List[str]


class SearchResultItem(BaseModel):
    """检索结果条目"""
    rank: int
    score: float
    strategy: str
    source_file: str
    title: str
    summary: str
    content: str
    text_preview: str
    page: int
    page_range: List[Any]
    chunk_role: str
    chunk_method: str
    chunk_index: int
    matched_keywords: Optional[List[str]] = None
    keyword_score: Optional[float] = None
    hybrid_score: Optional[float] = None
    vector_scores: Optional[Dict[str, float]] = None
    avg_vector_score: Optional[float] = None
    rrf_score: Optional[float] = None


# ─── 辅助函数 ──────────────────────────────────────────────────────────────────

def _run_sync(fn, *args, **kwargs):
    """在线程池中运行阻塞的同步函数，同时抑制 stdout 打印输出"""
    loop = asyncio.get_event_loop()

    def wrapper():
        # 捕获 vector_search 内部的 print 输出，避免污染 API 响应
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = fn(*args, **kwargs)
        return result

    return loop.run_in_executor(None, wrapper)


def _get_vs_module():
    """延迟导入 vector_search 模块（避免启动时加载模型）"""
    import importlib.util
    import os

    vs_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "rag", "search", "vector_search.py"
    )
    spec = importlib.util.spec_from_file_location("vector_search", vs_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ─── 接口 ──────────────────────────────────────────────────────────────────────

@router.get("/collections", summary="获取可用 Collection 列表")
async def list_collections():
    """
    扫描所有 Qdrant（本地 + 服务端），返回可用的 Collection 列表。
    包含每个 Collection 的名称、数据量、维度、命名向量等信息。
    """
    try:
        vs = _get_vs_module()
        collections = await _run_sync(vs.discover_collections)
        return {
            "code": 200,
            "data": collections,
            "total": len(collections),
        }
    except Exception as e:
        logger.error(f"获取 Collection 列表失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取 Collection 列表失败: {str(e)}")


@router.get("/strategies", summary="获取检索策略与关键词方法说明")
async def list_strategies():
    """返回支持的检索策略和关键词提取方法"""
    vs = _get_vs_module()
    return {
        "code": 200,
        "strategies": vs.STRATEGIES,
        "kw_methods": vs.KW_METHODS,
    }


@router.post("/search", summary="向量检索")
async def vector_search(req: VectorSearchRequest):
    """
    执行向量检索，支持多种策略：
    - **single**: 单向量检索 (text_vec)
    - **multi**: 多向量分别检索
    - **fusion**: 多策略融合检索 (RRF)
    - **hybrid**: 关键词+向量混合检索

    可选功能：
    - LLM 查询重写（扩展语义检索）
    - 关键词提取（jieba / LLM / 融合）
    - 按分块方法/角色/来源文件过滤
    """
    try:
        vs = _get_vs_module()

        # 1. 发现 collections
        collections = await _run_sync(vs.discover_collections)
        if not collections:
            raise HTTPException(status_code=404, detail="未找到任何 Collection，请先构建索引")

        # 2. 选择目标 collection
        if req.collection_name:
            matched = [c for c in collections if c["name"] == req.collection_name]
            if not matched:
                available = [c["name"] for c in collections]
                raise HTTPException(
                    status_code=400,
                    detail=f"Collection '{req.collection_name}' 不存在，可用: {available}"
                )
            coll_info = matched[0]
        else:
            coll_info = collections[0]

        # 3. 获取客户端
        client = await _run_sync(vs.get_client_for_collection, coll_info)

        try:
            # 4. 临时修改 CFG（线程安全：仅在 executor 线程内生效）
            original_cfg = vs.CFG.copy()
            vs.CFG["top_k"] = req.top_k
            vs.CFG["strategy"] = req.strategy
            vs.CFG["use_llm"] = req.use_llm
            vs.CFG["kw_method"] = req.kw_method

            # 5. 预热模型（首次调用时）
            await _run_sync(vs.prewarm)

            # 6. 执行检索
            results = await _run_sync(
                vs.execute_query,
                client, coll_info, req.query,
                strategy=req.strategy,
                use_llm=req.use_llm,
                method=req.method_filter,
                role=req.role_filter,
                source=req.source_filter,
            )

            # 恢复 CFG
            vs.CFG.update(original_cfg)

            # 7. 构建响应
            return {
                "code": 200,
                "data": {
                    "query": req.query,
                    "collection": coll_info["name"],
                    "strategy": req.strategy,
                    "total": len(results),
                    "results": results,
                }
            }
        finally:
            await _run_sync(client.close)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"向量检索失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"向量检索失败: {str(e)}")
