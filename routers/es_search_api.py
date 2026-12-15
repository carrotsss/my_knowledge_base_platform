"""
知识中台 - ES 检索服务路由
调用 rag/es/es_search_service.py 提供的服务层接口
"""
import logging
import time
from typing import Optional, List, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag/es_search", tags=["ES检索服务"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class ESSearchRequest(BaseModel):
    """ES 检索请求体"""
    query: str = Field(..., description="检索查询文本", min_length=1, max_length=2000)
    mode: Optional[str] = Field("father", description="检索模式: father(父块直查) / fine(子块→父块聚合)")
    top_k: Optional[int] = Field(10, description="返回结果数量 (1-50)", ge=1, le=50)
    context_profile: Optional[str] = Field("medium", description="上下文档位: small / medium / large / xlarge")
    use_rerank: Optional[bool] = Field(True, description="是否启用重排模型")
    use_query_rewrite: Optional[bool] = Field(False, description="是否启用 LLM 查询改写")
    rerank_min_score: Optional[float] = Field(None, description="重排最低分数阈值（不传则用档位默认值）")
    es_father_index: Optional[str] = Field("", description="自定义父块索引名（不传则使用默认配置）")
    es_fine_index: Optional[str] = Field("", description="自定义子块索引名（不传则使用默认配置）")
    file_name: Optional[str] = Field("", description="按文档名过滤检索结果（不传则不过滤，只返回指定文档的块）")


class ESIndexInfo(BaseModel):
    """ES 索引信息"""
    name: str
    docs_count: int
    status: str


# ─── 接口 ──────────────────────────────────────────────────────────────────────

@router.get("/indices", summary="获取可用 ES 索引列表")
async def list_indices():
    """
    获取 ES 中可用的索引列表，包含索引名称、文档数量、状态等信息。
    """
    try:
        from rag.es.es_search_service import list_indices as svc_list_indices
        indices = svc_list_indices()
        return {
            "code": 200,
            "data": indices,
            "total": len(indices),
        }
    except Exception as e:
        logger.error(f"获取 ES 索引列表失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取 ES 索引列表失败: {str(e)}")


@router.get("/params", summary="获取检索参数说明")
async def list_search_params():
    """
    返回支持的检索模式、上下文档位等参数说明。
    """
    try:
        from rag.es.es_search_service import get_search_params as svc_get_params
        params = svc_get_params()
        return {
            "code": 200,
            "data": params,
        }
    except Exception as e:
        logger.error(f"获取检索参数失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取检索参数失败: {str(e)}")


@router.post("/search", summary="ES 检索")
async def es_search_api(req: ESSearchRequest):
    """
    执行 ES 检索，支持两种模式：

    **father 模式（父块直查）：**
    - BM25 + 向量混合召回
    - RRF 融合排序
    - Reranker 重排
    - 动态 Token 预算选块

    **fine 模式（子块→父块聚合）：**
    - 子块 BM25 + 向量混合召回
    - RRF 融合排序
    - Reranker 重排 + 分数过滤
    - 聚合为父块
    - 回查父块完整内容
    - 动态 Token 预算选块

    可选功能：
    - LLM 查询改写（扩展语义检索）
    - 多种上下文档位（small/medium/large/xlarge）
    """
    _api_t0 = time.time()
    logger.info(f"[ES检索服务] ====== 开始 ====== query='{req.query[:100]}', "
                f"mode={req.mode}, profile={req.context_profile}, top_k={req.top_k}")

    try:
        from rag.es.es_search_service import search as svc_search

        result = svc_search(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            context_profile=req.context_profile,
            use_rerank=req.use_rerank,
            use_query_rewrite=req.use_query_rewrite,
            rerank_min_score=req.rerank_min_score,
            father_index=req.es_father_index,
            fine_index=req.es_fine_index,
            file_name=req.file_name,
        )

        _total_elapsed = time.time() - _api_t0

        if result.get("code") != 200:
            error_msg = result.get("error", "未知错误")
            logger.error(f"[ES检索服务] 检索失败: {error_msg}")
            raise HTTPException(status_code=500, detail=error_msg)

        data = result.get("data", {})
        _results = data.get("results", [])

        logger.info(f"[ES检索服务] ====== 完成 ====== 总耗时: {_total_elapsed:.2f}s, "
                    f"mode={data.get('mode')}, 返回 {len(_results)} 条")

        # 打印每条检索结果详情
        for _r in _results:
            logger.info(f"[ES检索服务]   Top{_r.get('rank', '?'):2d} | score={_r.get('score', 0):.6f} | "
                        f"doc={(_r.get('doc_name', ''))[:40]} | "
                        f"summary={(_r.get('summary', '') or _r.get('content_text', ''))[:100]}")

        if not _results:
            logger.warning(f"[ES检索服务] 检索结果为空! mode={data.get('mode')}, query='{req.query[:100]}'")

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
        logger.error(f"[ES检索服务] 失败, 耗时: {_total_elapsed:.2f}s, 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"ES检索失败: {str(e)}")
