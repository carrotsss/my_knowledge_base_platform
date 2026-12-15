"""
vlm_api.py - VLM 多模态文档索引与检索 API 接口

接口：
  POST /api/vlm/index          上传文件 → VLM 解析 + 摘要 → bge-m3 向量化 → Qdrant 存储
  POST /api/vlm/search         用户问题 → bge-m3 向量化 → Qdrant 召回相关文档
  POST /api/vlm/chat           用户问题 → 召回文档 → LLM 基于上下文回答（RAG）
  GET  /api/vlm/collections    列出所有 Qdrant collection
  DELETE /api/vlm/collections/{name}  删除指定 collection
  DELETE /api/vlm/files/{file_id}     从 collection 中删除指定文件
"""

import logging
import os
import tempfile

from fastapi import APIRouter, UploadFile, File, Form, Query
from pydantic import BaseModel, Field
from typing import Optional, List

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/vlm", tags=["VLM 文档索引与检索"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    """检索请求"""
    query: str = Field(..., description="用户问题/查询文本", min_length=1, max_length=5000)
    collection_name: str = Field(..., description="Qdrant collection 名称")
    top_k: int = Field(5, description="返回条数", ge=1, le=50)
    file_id: Optional[str] = Field(None, description="限定文件 ID 过滤")
    min_score: float = Field(0.0, description="最低相似度阈值", ge=0.0, le=1.0)


class RagChatRequest(BaseModel):
    """RAG 问答请求"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    collection_name: str = Field(..., description="Qdrant collection 名称")
    top_k: int = Field(5, description="召回文档条数", ge=1, le=20)
    file_id: Optional[str] = Field(None, description="限定文件 ID 过滤")
    min_score: float = Field(0.0, description="最低相似度阈值", ge=0.0, le=1.0)
    max_context_chars: int = Field(15000, description="最大上下文字符数", ge=1000, le=100000)


# ─── 文档索引 ──────────────────────────────────────────────────────────────────

@router.post("/index", summary="上传文件并索引到向量库")
async def index_file(
    file: UploadFile = File(..., description="上传的文件（支持全格式）"),
    collection_name: str = Form(..., description="目标 Qdrant collection 名称"),
    file_id: str = Form("", description="文件 ID（可选，不填则自动生成）"),
    chunk_size: int = Form(500, description="分块大小（字符数）"),
    chunk_overlap: int = Form(50, description="分块重叠（字符数）"),
    dpi: int = Form(150, description="VLM 渲染 DPI"),
    max_pages: int = Form(30, description="VLM 最大页数"),
):
    """
    **上传文件 → VLM 多模态解析 → 生成原文+摘要 → bge-m3 向量化 → 存入 Qdrant**

    完整流程：
    1. 使用 VLM（Qwen3.6-27B-FP8）解析文件，提取原文纯文本
    2. 使用 LLM 生成文档摘要和关键词
    3. 对原文进行智能分块
    4. 使用 bge-m3 对每个分块（摘要+关键词+内容）生成向量
    5. 将向量和元数据存储到指定 Qdrant collection

    **支持格式：** PDF / 图片 / Office 文档 / 文本文件（全格式）

    **请求示例（multipart/form-data）：**
    - `file`: 上传的文件
    - `collection_name`: "my_docs"
    - `chunk_size`: 500（可选）
    - `chunk_overlap`: 50（可选）
    """
    temp_dir = tempfile.mkdtemp(prefix="vlm_index_")

    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return {"code": 400, "message": "文件内容为空", "data": None}

        file_name = file.filename or "未命名文件"
        temp_file_path = os.path.join(temp_dir, file_name)
        with open(temp_file_path, "wb") as f:
            f.write(raw_bytes)

        logger.info(f"[vlm_api] 文件上传: {file_name} ({len(raw_bytes)} bytes), "
                    f"collection={collection_name}")

        from rag.category_chunk.vlm.vlm_service import index_file as svc_index
        result = svc_index(
            file_path=temp_file_path,
            collection_name=collection_name,
            file_id=file_id if file_id else "",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            dpi=dpi,
            max_pages=max_pages,
        )

        return {
            "code": 200,
            "message": "索引成功",
            "data": result,
        }

    except Exception as e:
        logger.error(f"[vlm_api] 索引失败: {e}", exc_info=True)
        return {"code": 500, "message": f"索引失败: {str(e)}", "data": None}


# ─── 向量检索 ──────────────────────────────────────────────────────────────────

@router.post("/search", summary="向量检索召回相关文档")
async def search_documents(req: SearchRequest):
    """
    **向量检索 - 根据用户问题召回相关文档分块**

    流程：
    1. 使用 bge-m3 对用户问题进行向量化
    2. 在 Qdrant 中进行相似度检索
    3. 返回最相关的文档分块及元数据

    **请求示例：**
    ```json
    {
      "query": "公司的营收增长情况",
      "collection_name": "my_docs",
      "top_k": 5,
      "min_score": 0.5
    }
    ```
    """
    try:
        from rag.category_chunk.vlm.vlm_service import search_chunks, list_collections
        results = search_chunks(
            query=req.query,
            collection_name=req.collection_name,
            top_k=req.top_k,
            file_id=req.file_id if req.file_id else None,
            min_score=req.min_score,
        )

        resp_data = {
            "query": req.query,
            "collection_name": req.collection_name,
            "results": results,
            "total": len(results),
        }

        # 结果为空时，附带可用 collection 列表帮助排查
        if not results:
            try:
                collections = list_collections()
                available = [{"name": c["name"], "points": c["points_count"]} for c in collections]
                resp_data["hint"] = "检索结果为空，请检查 collection_name 是否正确"
                resp_data["available_collections"] = available
            except Exception:
                pass

        return {
            "code": 200,
            "message": "ok" if results else "未检索到结果",
            "data": resp_data,
        }

    except Exception as e:
        logger.error(f"[vlm_api] 检索失败: {e}", exc_info=True)
        return {"code": 500, "message": f"检索失败: {str(e)}", "data": None}


# ─── RAG 问答 ──────────────────────────────────────────────────────────────────

@router.post("/chat", summary="RAG 问答（召回文档 + LLM 回答）")
async def rag_chat(req: RagChatRequest):
    """
    **RAG 问答 - 基于知识库的文档问答**

    流程：
    1. 使用 bge-m3 对用户问题向量化
    2. 在 Qdrant 中召回相关文档分块
    3. 将召回的文档片段拼接为上下文
    4. 使用 LLM 基于上下文回答用户问题

    **请求示例：**
    ```json
    {
      "query": "公司的营收增长情况如何？",
      "collection_name": "my_docs",
      "top_k": 5,
      "min_score": 0.3
    }
    ```
    """
    try:
        from rag.category_chunk.vlm.vlm_service import rag_chat as svc_rag_chat
        result = svc_rag_chat(
            query=req.query,
            collection_name=req.collection_name,
            top_k=req.top_k,
            file_id=req.file_id if req.file_id else None,
            min_score=req.min_score,
            max_context_chars=req.max_context_chars,
        )

        return {
            "code": 200,
            "message": "ok",
            "data": result,
        }

    except Exception as e:
        logger.error(f"[vlm_api] RAG 问答失败: {e}", exc_info=True)
        return {"code": 500, "message": f"RAG 问答失败: {str(e)}", "data": None}


# ─── Collection 管理 ───────────────────────────────────────────────────────────

@router.get("/collections", summary="列出所有 Qdrant collection")
async def list_collections():
    """列出所有 Qdrant collection 及其文档数量"""
    try:
        from rag.category_chunk.vlm.vlm_service import list_collections as svc_list
        collections = svc_list()
        return {
            "code": 200,
            "message": "ok",
            "data": collections,
        }
    except Exception as e:
        logger.error(f"[vlm_api] 列出 collection 失败: {e}", exc_info=True)
        return {"code": 500, "message": f"查询失败: {str(e)}", "data": None}


@router.delete("/collections/{collection_name}", summary="删除指定 collection")
async def delete_collection(collection_name: str):
    """删除指定 Qdrant collection（会清除所有数据）"""
    try:
        from rag.category_chunk.vlm.vlm_service import delete_collection as svc_delete
        success = svc_delete(collection_name)
        if success:
            return {"code": 200, "message": f"collection '{collection_name}' 已删除"}
        else:
            return {"code": 404, "message": f"collection '{collection_name}' 不存在"}
    except Exception as e:
        logger.error(f"[vlm_api] 删除 collection 失败: {e}", exc_info=True)
        return {"code": 500, "message": f"删除失败: {str(e)}"}


@router.delete("/files/{file_id}", summary="从 collection 中删除指定文件")
async def delete_file(
    file_id: str,
    collection_name: str = Query(..., description="Qdrant collection 名称"),
):
    """从指定 collection 中删除某个文件的所有分块"""
    try:
        from rag.category_chunk.vlm.vlm_service import delete_file_from_collection
        deleted_count = delete_file_from_collection(collection_name, file_id)
        if deleted_count > 0:
            return {
                "code": 200,
                "message": f"已删除 {deleted_count} 个分块",
                "data": {"file_id": file_id, "deleted_count": deleted_count},
            }
        else:
            return {"code": 404, "message": f"未找到 file_id={file_id} 的数据"}
    except Exception as e:
        logger.error(f"[vlm_api] 删除文件失败: {e}", exc_info=True)
        return {"code": 500, "message": f"删除失败: {str(e)}"}
