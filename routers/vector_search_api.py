"""
知识中台 - 向量检索服务路由
调用 rag/search/vector_search_service.py 提供的服务层接口
"""
import logging
import time
from typing import Optional, List, Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag/vector_search", tags=["向量检索服务"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class VectorSearchRequest(BaseModel):
    """向量检索请求体"""
    query: str = Field(..., description="检索查询文本", min_length=1, max_length=2000)
    collection_name: Optional[str] = Field(None, description="指定 collection 名称，不传则自动选择第一个")
    strategy: Optional[str] = Field("fusion", description="检索策略: single / multi / fusion / hybrid")
    use_llm: Optional[bool] = Field(False, description="是否启用 LLM 查询重写")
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


# ─── 接口 ──────────────────────────────────────────────────────────────────────

@router.get("/collections", summary="获取可用 Collection 列表")
async def list_collections():
    """
    扫描所有 Qdrant（本地 + 服务端），返回可用的 Collection 列表。
    包含每个 Collection 的名称、数据量、维度、命名向量等信息。
    """
    try:
        from rag.search.vector_search_service import list_collections as svc_list_collections
        collections = svc_list_collections()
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
    try:
        from rag.search.vector_search_service import get_strategies as svc_get_strategies
        strategies = svc_get_strategies()
        return {
            "code": 200,
            **strategies,
        }
    except Exception as e:
        logger.error(f"获取检索策略失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取检索策略失败: {str(e)}")


@router.post("/search", summary="向量检索")
async def vector_search_api(req: VectorSearchRequest):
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

    注意：首次调用会加载模型（约 10-20s），后续调用复用缓存的模型。
    """
    _api_t0 = time.time()
    logger.info(f"[向量检索服务] ====== 开始 ====== query='{req.query[:100]}', "
                f"collection={req.collection_name}, strategy={req.strategy}, "
                f"use_llm={req.use_llm}, top_k={req.top_k}")

    try:
        from rag.search.vector_search_service import search as svc_search

        result = svc_search(
            query=req.query,
            collection_name=req.collection_name,
            strategy=req.strategy,
            use_llm=req.use_llm,
            top_k=req.top_k,
            kw_method=req.kw_method,
            method_filter=req.method_filter,
            role_filter=req.role_filter,
            source_filter=req.source_filter,
        )

        _total_elapsed = time.time() - _api_t0

        if result.get("code") != 200:
            error_msg = result.get("error", "未知错误")
            logger.error(f"[向量检索服务] 检索失败: {error_msg}")
            raise HTTPException(status_code=500, detail=error_msg)

        data = result.get("data", {})
        _results = data.get("results", [])

        _total_elapsed = time.time() - _api_t0
        logger.info(f"[向量检索服务] ====== 完成 ====== 总耗时: {_total_elapsed:.2f}s, "
                    f"collection={data.get('collection')}, strategy={data.get('strategy')}, "
                    f"返回 {len(_results)} 条")

        # 打印每条检索结果详情
        for _r in _results:
            logger.info(f"[向量检索服务]   Top{_r.get('rank', '?'):2d} | score={_r.get('score', 0):.6f} | "
                        f"source={(_r.get('source_file', ''))[:50]} | "
                        f"title={(_r.get('title', ''))[:50]} | "
                        f"content={(_r.get('content', '') or _r.get('text', ''))[:100]}")

        if not _results:
            logger.warning(f"[向量检索服务] 检索结果为空! collection={data.get('collection')}, "
                           f"strategy={data.get('strategy')}, query='{req.query[:100]}'")

        return {
            "code": 200,
            "data": {
                **data,
                "elapsed_seconds": round(_total_elapsed, 2),
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        _total_elapsed = time.time() - _api_t0
        logger.error(f"[向量检索服务] 失败, 耗时: {_total_elapsed:.2f}s, 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"向量检索失败: {str(e)}")
