"""
知识中台 - LightRAG 知识图谱服务路由

封装 LightRAG KG Server 的 API，提供：
  1. POST /api/graph_rag/index   - 索引文本（实体/关系抽取）
  2. POST /api/graph_rag/query   - 查询知识图谱
  3. POST /api/graph_rag/delete  - 删除文档
  4. GET  /api/graph_rag/workspaces - 列出工作区
  5. GET  /api/graph_rag/health  - 健康检查

服务地址: 10.20.2.11:8080
"""

import logging
import time
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/graph_rag", tags=["LightRAG 知识图谱服务"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class IndexRequest(BaseModel):
    """索引文本请求体"""
    workspace: str = Field(..., description="工作区名称（首次使用会自动创建）", min_length=1, max_length=100)
    text: str = Field(..., description="要索引的文本内容", min_length=1)
    file_path: Optional[str] = Field("", description="文本来源路径（用于溯源）", max_length=500)
    sync: Optional[bool] = Field(True, description="是否同步等待处理完成")


class QueryRequest(BaseModel):
    """查询知识图谱请求体"""
    workspace: str = Field(..., description="工作区名称", min_length=1, max_length=100)
    query: str = Field(..., description="查询语句", min_length=1, max_length=2000)


class DeleteRequest(BaseModel):
    """删除文档请求体"""
    workspace: str = Field(..., description="工作区名称", min_length=1, max_length=100)
    file_path: str = Field(..., description="文件路径（需与索引时一致）", min_length=1, max_length=500)
    delete_llm_cache: Optional[bool] = Field(False, description="是否同时删除 LLM 缓存")


# ─── 接口 ──────────────────────────────────────────────────────────────────────

@router.post("/index", summary="索引文本到知识图谱")
async def index_text_api(req: IndexRequest):
    """
    索引文本到 LightRAG 知识图谱

    **功能说明：**
    - 将文本发送到指定 workspace
    - LightRAG 自动按 chunk_token_size=1024 切块
    - 调用 LLM 抽取实体和关系
    - 写入 Neo4j（图数据库）+ Qdrant（向量库）

    **性能参考：**
    - 200 字文本: 5-15 秒
    - 5000 字文本: 30-90 秒

    **去重机制：**
    - 相同内容（按 MD5）不会重复抽取
    - 但会创建 dup-xxx 记录
    """
    _t0 = time.time()
    logger.info(f"[GraphRAG] ====== 索引文本 ====== workspace={req.workspace}, "
                f"file_path={req.file_path}, text_len={len(req.text)}")

    try:
        from rag.graph_rag.graph_rag_client import index_text

        result = index_text(
            workspace=req.workspace,
            text=req.text,
            file_path=req.file_path,
            sync=req.sync
        )

        elapsed = time.time() - _t0
        status = result.get("status", "unknown")

        if status == "ok":
            logger.info(f"[GraphRAG] 索引成功: elapsed={elapsed:.2f}s, "
                        f"text_len={result.get('text_len', 0)}")
            return {
                "code": 200,
                "data": result,
                "elapsed_seconds": round(elapsed, 2)
            }
        else:
            error_msg = result.get("message", "未知错误")
            logger.error(f"[GraphRAG] 索引失败: {error_msg}")
            raise HTTPException(status_code=500, detail=f"索引失败: {error_msg}")

    except HTTPException:
        raise
    except Exception as e:
        elapsed = time.time() - _t0
        logger.error(f"[GraphRAG] 索引异常: {e}, 耗时: {elapsed:.2f}s", exc_info=True)
        raise HTTPException(status_code=500, detail=f"索引失败: {str(e)}")


@router.post("/query", summary="查询知识图谱")
async def query_knowledge_api(req: QueryRequest):
    """
    查询 LightRAG 知识图谱

    **返回内容：**
    - entities: 匹配的实体列表（含名称、类型、描述、分数）
    - relationships: 匹配的关系列表（含源/目标实体、描述、权重、分数）
    - keywords: 提取的关键词（hl=高层抽象，ll=低层具体）
    - timings: 各阶段耗时

    **性能参考：**
    - local + bge rerank: 1-2 秒
    - hybrid + llm rerank: 3-5 秒
    - 关闭 rerank: 0.5-1 秒
    """
    _t0 = time.time()
    logger.info(f"[GraphRAG] ====== 查询知识 ====== workspace={req.workspace}, "
                f"query={req.query[:100]}")

    try:
        from rag.graph_rag.graph_rag_client import query_knowledge

        result = query_knowledge(
            workspace=req.workspace,
            query=req.query
        )

        elapsed = time.time() - _t0

        # 提取关键信息用于日志
        entities = result.get("entities", [])
        relationships = result.get("relationships", [])
        timings = result.get("timings", {})
        total_time = timings.get("total", 0)

        logger.info(f"[GraphRAG] 查询完成: entities={len(entities)}, "
                    f"relationships={len(relationships)}, total_time={total_time:.2f}s, "
                    f"api_elapsed={elapsed:.2f}s")

        # 日志打印关键结果
        for i, ent in enumerate(entities[:5]):
            logger.info(f"[GraphRAG]   实体 {i+1}: {ent.get('entity_name', '?')} "
                        f"({ent.get('entity_type', '?')}) score={ent.get('score', 0):.4f}")

        for i, rel in enumerate(relationships[:5]):
            logger.info(f"[GraphRAG]   关系 {i+1}: {rel.get('src_id', '?')} → "
                        f"{rel.get('tgt_id', '?')} score={rel.get('score', 0):.4f}")

        return {
            "code": 200,
            "data": result,
            "elapsed_seconds": round(elapsed, 2)
        }

    except Exception as e:
        elapsed = time.time() - _t0
        logger.error(f"[GraphRAG] 查询异常: {e}, 耗时: {elapsed:.2f}s", exc_info=True)
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")


@router.post("/delete", summary="删除知识图谱中的文档")
async def delete_document_api(req: DeleteRequest):
    """
    删除 LightRAG 中的文档

    **级联清理：**
    1. 删除 Qdrant 中的 chunk 向量
    2. 删除仅被该文档引用的孤立实体
    3. 重建被多个文档共享的实体（去重描述）
    4. 删除文档元数据

    **状态说明：**
    - success (200): 全部删除成功
    - partial (207): 部分成功
    - not_found (404): 未找到匹配的 file_path
    - fail (500): 全部失败
    """
    _t0 = time.time()
    logger.info(f"[GraphRAG] ====== 删除文档 ====== workspace={req.workspace}, "
                f"file_path={req.file_path}, delete_llm_cache={req.delete_llm_cache}")

    try:
        from rag.graph_rag.graph_rag_client import delete_document

        result = delete_document(
            workspace=req.workspace,
            file_path=req.file_path,
            delete_llm_cache=req.delete_llm_cache
        )

        elapsed = time.time() - _t0
        status = result.get("status", "unknown")
        deleted_count = result.get("deleted_count", 0)

        logger.info(f"[GraphRAG] 删除完成: status={status}, deleted_count={deleted_count}, "
                    f"elapsed={elapsed:.2f}s")

        # 根据状态返回不同的 HTTP 状态码
        status_code_map = {
            "success": 200,
            "partial": 207,
            "not_found": 404,
            "fail": 500
        }
        http_status = status_code_map.get(status, 200)

        if status == "fail":
            raise HTTPException(status_code=500, detail=result.get("message", "删除失败"))

        return {
            "code": http_status,
            "data": result,
            "elapsed_seconds": round(elapsed, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        elapsed = time.time() - _t0
        logger.error(f"[GraphRAG] 删除异常: {e}, 耗时: {elapsed:.2f}s", exc_info=True)
        raise HTTPException(status_code=500, detail=f"删除失败: {str(e)}")


@router.get("/workspaces", summary="列出所有工作区")
async def list_workspaces_api():
    """
    列出所有已注册的 workspace

    **返回字段：**
    - known: 所有曾经注册过的 workspace（持久化）
    - active: 当前在内存池里的 workspace（直接可用）
    - max_active: 池容量
    """
    _t0 = time.time()
    logger.info("[GraphRAG] ====== 获取工作区列表 ======")

    try:
        from rag.graph_rag.graph_rag_client import list_workspaces

        result = list_workspaces()

        elapsed = time.time() - _t0
        known = result.get("known", [])
        active = result.get("active", [])

        logger.info(f"[GraphRAG] 工作区: known={len(known)}, active={len(active)}, "
                    f"elapsed={elapsed:.2f}s")

        return {
            "code": 200,
            "data": result,
            "elapsed_seconds": round(elapsed, 2)
        }

    except Exception as e:
        elapsed = time.time() - _t0
        logger.error(f"[GraphRAG] 获取工作区异常: {e}, 耗时: {elapsed:.2f}s", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取工作区失败: {str(e)}")


@router.get("/health", summary="健康检查")
async def health_check_api():
    """
    检查 LightRAG 服务健康状态

    **返回字段：**
    - status: "ok" 表示服务正常
    - pool_initialized: 池是否已初始化
    - max_active_workspaces: 池容量
    - active_workspaces: 当前活跃工作区
    - known_workspaces: 所有已知工作区
    """
    _t0 = time.time()
    logger.info("[GraphRAG] ====== 健康检查 ======")

    try:
        from rag.graph_rag.graph_rag_client import health_check

        result = health_check()

        elapsed = time.time() - _t0
        status = result.get("status", "unknown")

        logger.info(f"[GraphRAG] 健康状态: {status}, elapsed={elapsed:.2f}s")

        return {
            "code": 200,
            "data": result,
            "elapsed_seconds": round(elapsed, 2)
        }

    except Exception as e:
        elapsed = time.time() - _t0
        logger.error(f"[GraphRAG] 健康检查异常: {e}, 耗时: {elapsed:.2f}s", exc_info=True)
        raise HTTPException(status_code=503, detail=f"服务不可用: {str(e)}")


@router.get("/available", summary="检查服务是否可用")
async def check_available_api():
    """
    快速检查 LightRAG 服务是否可用

    **返回：**
    - available: true/false
    """
    try:
        from rag.graph_rag.graph_rag_client import is_available

        available = is_available()

        return {
            "code": 200,
            "data": {
                "available": available,
                "service": "LightRAG KG Server"
            }
        }
    except Exception:
        return {
            "code": 200,
            "data": {
                "available": False,
                "service": "LightRAG KG Server"
            }
        }
