"""
vlm_service.py - VLM 多模态文档索引与检索服务

功能：
  1. 使用 VLM（多模态模型）解析文件，生成原文和摘要
  2. 使用 bge-m3 向量化模型对文本分块生成向量
  3. 将向量及文档元数据存储到 Qdrant 指定 collection
  4. 根据用户问题召回相关文档分块
  5. 基于召回文档 + 用户问题，使用多模态模型回答

流程：
  索引: 文件 → VLM 解析(原文+摘要) → 文本分块 → bge-m3 向量化 → Qdrant 存储
  检索: 用户问题 → bge-m3 向量化 → Qdrant 召回 → 拼接上下文 → VLM/LLM 回答
"""

import hashlib
import logging
import os
import sys
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import openai
from config.service_config import (
    # Qdrant
    QDRANT_HOST, QDRANT_PORT,
    # bge-m3 embedding
    BGE_M3_API_URL, BGE_M3_MODEL,
    # VLM
    VLM_MODEL_NAME,
    # LLM
    LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY,
)
from rag.llm_client import parse_file_with_vlm, call_llm

logger = logging.getLogger(__name__)

# ===================== 【bge-m3 Embedding 客户端】 =====================

_bge_m3_client = openai.OpenAI(base_url=BGE_M3_API_URL, api_key="EMPTY")
BGE_M3_DIM = 1024  # bge-m3 默认输出维度


def bge_m3_embed(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """
    使用 bge-m3 模型生成文本向量。

    Args:
        texts: 文本列表
        batch_size: 每批处理数量

    Returns:
        向量列表，与输入 texts 一一对应
    """
    if not texts:
        return []

    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # 过滤空文本
        clean_batch = [t if t.strip() else " " for t in batch]
        try:
            resp = _bge_m3_client.embeddings.create(
                model=BGE_M3_MODEL,
                input=clean_batch,
            )
            sorted_data = sorted(resp.data, key=lambda x: x.index)
            all_vecs.extend([item.embedding for item in sorted_data])
        except Exception as e:
            logger.error(f"[vlm_service] bge-m3 embedding 批次 {i // batch_size} 失败: {e}")
            all_vecs.extend([[0.0] * BGE_M3_DIM] * len(batch))

    return all_vecs


def bge_m3_embed_single(text: str) -> List[float]:
    """获取单条文本的 bge-m3 向量"""
    result = bge_m3_embed([text])
    return result[0] if result else []


# ===================== 【Qdrant 客户端】 =====================

def get_qdrant_client():
    """获取 Qdrant 客户端实例"""
    from qdrant_client import QdrantClient
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)


def ensure_collection(collection_name: str, vec_dim: int = BGE_M3_DIM):
    """
    确保 Qdrant collection 存在，不存在则创建。

    Args:
        collection_name: collection 名称
        vec_dim: 向量维度（bge-m3 默认 1024）
    """
    from qdrant_client.models import Distance, VectorParams

    client = get_qdrant_client()
    try:
        names = [c.name for c in client.get_collections().collections]
        if collection_name not in names:
            logger.info(f"[vlm_service] 创建 collection: {collection_name} "
                        f"(dim={vec_dim}, distance=Cosine)")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vec_dim, distance=Distance.COSINE),
            )
        else:
            logger.info(f"[vlm_service] collection 已存在: {collection_name}")
    finally:
        client.close()


# ===================== 【文本分块】 =====================

def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Dict[str, Any]]:
    """
    将文本按字符数分块，支持重叠。

    Args:
        text: 待分块文本
        chunk_size: 每块最大字符数
        chunk_overlap: 相邻块重叠字符数

    Returns:
        [{"index": 0, "content": "...", "char_count": 500}, ...]
    """
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    idx = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # 尝试在自然断句处切分
        if end < text_len:
            for sep in ["\n\n", "\n", "。", ".", "；", ";", "！", "!", "？", "?", " "]:
                last_sep = text[start:end].rfind(sep)
                if last_sep > chunk_size * 0.5:
                    end = start + last_sep + len(sep)
                    break

        chunk_content = text[start:end].strip()
        if chunk_content:
            chunks.append({
                "index": idx,
                "content": chunk_content,
                "char_count": len(chunk_content),
            })
            idx += 1

        # 下一块起点：当前终点回退 overlap
        start = end - chunk_overlap if end < text_len else text_len

    return chunks


# ===================== 【VLM 解析 + 摘要生成】 =====================

_SUMMARY_PROMPT = """请为以下文档内容生成一个简洁的摘要（200字以内），并提取 3-5 个关键词。

要求：
1. 摘要要准确概括文档的核心内容和主要观点
2. 关键词要能代表文档的主题领域
3. 直接输出 JSON 格式，不要包含其他文本

输出格式：
{{
  "summary": "文档摘要...",
  "keywords": ["关键词1", "关键词2", "关键词3"]
}}

文档内容：
{content}
"""


def parse_and_summarize(
    file_path: str,
    dpi: int = 150,
    max_pages: int = 30,
) -> Dict[str, Any]:
    """
    使用 VLM 解析文件，生成原文 + 摘要 + 关键词。

    流程：
      1. parse_file_with_vlm → 原文纯文本
      2. call_llm → 摘要 + 关键词

    Args:
        file_path: 文件路径
        dpi: VLM 渲染 DPI
        max_pages: 最大页数

    Returns:
        {
            "file_name": "文件名",
            "plain_text": "原文纯文本",
            "summary": "摘要",
            "keywords": ["关键词1", ...],
            "elements": [...],
            "page_count": 页数,
            "parse_time_ms": 解析耗时,
        }
    """
    file_name = os.path.basename(file_path)
    logger.info(f"[vlm_service] 开始解析文件: {file_name}")

    # Step 1: VLM 解析文件 → 结构化结果
    vlm_result = parse_file_with_vlm(file_path, dpi=dpi, max_pages=max_pages)
    plain_text = vlm_result.get("plain_text", "")
    elements = vlm_result.get("elements", [])
    page_count = vlm_result.get("page_images_count", 0)
    parse_time_ms = vlm_result.get("parse_time_ms", 0)

    if not plain_text.strip():
        raise RuntimeError(f"VLM 解析后文件内容为空: {file_name}")

    logger.info(f"[vlm_service] VLM 解析完成: {file_name}, "
                f"text_len={len(plain_text)}, pages={page_count}, "
                f"elements={len(elements)}, 耗时={parse_time_ms}ms")

    # Step 2: LLM 生成摘要 + 关键词
    # 截取前 8000 字符用于摘要生成（避免超出上下文）
    summary_input = plain_text[:8000]
    if len(plain_text) > 8000:
        summary_input += "\n\n... [文档内容过长，已截取前 8000 字符]"

    prompt = _SUMMARY_PROMPT.format(content=summary_input)
    llm_response = call_llm(
        prompt=prompt,
        max_tokens=1024,
        temperature=0.1,
        system_prompt="你是一个专业的文档分析助手，擅长提取文档摘要和关键词。",
    )

    # 解析摘要和关键词
    summary = ""
    keywords = []
    try:
        import json
        import re
        text = llm_response.strip()
        # 尝试提取 JSON
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(1).strip())
        else:
            brace_match = re.search(r"\{.*\}", text, re.DOTALL)
            if brace_match:
                parsed = json.loads(brace_match.group(0))
            else:
                parsed = json.loads(text)
        summary = parsed.get("summary", "")
        keywords = parsed.get("keywords", [])
    except Exception as e:
        logger.warning(f"[vlm_service] 摘要解析失败 ({e})，使用原始返回作为摘要")
        summary = llm_response[:500] if llm_response else ""

    logger.info(f"[vlm_service] 摘要生成完成: {file_name}, "
                f"summary_len={len(summary)}, keywords={keywords}")

    return {
        "file_name": file_name,
        "plain_text": plain_text,
        "summary": summary,
        "keywords": keywords,
        "elements": elements,
        "page_count": page_count,
        "parse_time_ms": parse_time_ms,
    }


# ===================== 【文档索引】 =====================

def index_file(
    file_path: str,
    collection_name: str,
    file_id: str = "",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    dpi: int = 150,
    max_pages: int = 30,
) -> Dict[str, Any]:
    """
    将文件索引到 Qdrant 向量库。

    完整流程：
      1. VLM 解析文件 → 原文 + 摘要 + 关键词
      2. 对原文进行文本分块
      3. 使用 bge-m3 对每个分块生成向量
      4. 存储到 Qdrant 指定 collection

    Args:
        file_path: 文件路径
        collection_name: 目标 Qdrant collection
        file_id: 文件 ID（可选，用于关联）
        chunk_size: 分块大小（字符数）
        chunk_overlap: 分块重叠（字符数）
        dpi: VLM 渲染 DPI
        max_pages: VLM 最大页数

    Returns:
        {
            "file_name": "文件名",
            "file_id": "文件ID",
            "collection_name": "collection名称",
            "chunk_count": 分块数,
            "summary": "摘要",
            "keywords": ["关键词", ...],
            "page_count": 页数,
            "index_time_ms": 索引总耗时,
        }
    """
    from qdrant_client.models import PointStruct

    t0 = time.time()
    file_name = os.path.basename(file_path)

    if not file_id:
        file_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_name}:{time.time()}"))

    # Step 1: VLM 解析 + 摘要
    parse_result = parse_and_summarize(file_path, dpi=dpi, max_pages=max_pages)
    plain_text = parse_result["plain_text"]
    summary = parse_result["summary"]
    keywords = parse_result["keywords"]
    page_count = parse_result["page_count"]

    # Step 2: 文本分块
    chunks = chunk_text(plain_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise RuntimeError(f"文件分块后无内容: {file_name}")

    logger.info(f"[vlm_service] 文本分块完成: {file_name}, "
                f"{len(plain_text)} chars → {len(chunks)} chunks")

    # Step 3: 确保 collection 存在
    ensure_collection(collection_name)

    # Step 4: bge-m3 向量化
    # 为每个 chunk 构建索引文本：摘要 + 关键词 + 分块内容
    index_texts = []
    for chunk in chunks:
        # 拼接摘要和关键词作为索引上下文，提升检索精度
        idx_text = f"{summary}\n{' '.join(keywords)}\n{chunk['content']}"
        index_texts.append(idx_text)

    logger.info(f"[vlm_service] 开始 bge-m3 向量化: {len(index_texts)} 条")
    t1 = time.time()
    vectors = bge_m3_embed(index_texts)
    embed_time = time.time() - t1
    logger.info(f"[vlm_service] 向量化完成: 耗时 {embed_time:.1f}s, "
                f"dim={len(vectors[0]) if vectors else 0}")

    # Step 5: 构建 Qdrant Points 并写入
    client = get_qdrant_client()
    try:
        points = []
        for i, chunk in enumerate(chunks):
            # 确定性 UUID（基于 file_id + chunk_index）
            dedup_key = f"{file_id}|{chunk['index']}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, dedup_key))

            payload = {
                "file_id": file_id,
                "file_name": file_name,
                "file_path": file_path,
                "summary": summary,
                "keywords": keywords,
                "chunk_index": chunk["index"],
                "chunk_content": chunk["content"],
                "chunk_char_count": chunk["char_count"],
                "page_count": page_count,
                "total_chunks": len(chunks),
            }

            points.append(PointStruct(
                id=point_id,
                vector=vectors[i],
                payload=payload,
            ))

        # 批量写入（小批量避免 nginx 限制）
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(collection_name=collection_name, points=batch)

        total_time = time.time() - t0
        logger.info(f"[vlm_service] 索引完成: {file_name}, "
                    f"chunks={len(chunks)}, collection={collection_name}, "
                    f"总耗时={total_time:.1f}s")

        return {
            "file_name": file_name,
            "file_id": file_id,
            "collection_name": collection_name,
            "chunk_count": len(chunks),
            "summary": summary,
            "keywords": keywords,
            "page_count": page_count,
            "index_time_ms": round(total_time * 1000, 1),
        }
    finally:
        client.close()


# ===================== 【向量检索】 =====================

def search_chunks(
    query: str,
    collection_name: str,
    top_k: int = 5,
    file_id: Optional[str] = None,
    min_score: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    根据用户问题在 Qdrant 中召回相关文档分块。

    Args:
        query: 用户问题
        collection_name: Qdrant collection 名称
        top_k: 返回条数
        file_id: 可选，限定文件 ID 过滤
        min_score: 最低相似度阈值

    Returns:
        [
            {
                "score": 0.85,
                "file_id": "...",
                "file_name": "...",
                "chunk_index": 0,
                "chunk_content": "分块内容",
                "summary": "文档摘要",
                "keywords": [...],
            },
            ...
        ]
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    # 0. 检查 collection 是否存在
    client = get_qdrant_client()
    try:
        existing = [c.name for c in client.get_collections().collections]
        if collection_name not in existing:
            logger.warning(f"[vlm_service] collection 不存在: {collection_name}, "
                           f"可用: {existing}")
            return []

        # 检查 collection 中的数据量
        info = client.get_collection(collection_name)
        point_count = info.points_count
        if point_count == 0:
            logger.warning(f"[vlm_service] collection 为空: {collection_name}")
            return []

        logger.info(f"[vlm_service] 检索准备: collection={collection_name}, "
                    f"points={point_count}, query='{query[:60]}...'")
    finally:
        client.close()

    # 1. query 向量化
    query_vec = bge_m3_embed_single(query)
    if not query_vec:
        raise RuntimeError("查询向量化失败")

    # 2. 构建过滤条件
    query_filter = None
    if file_id:
        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )

    # 3. Qdrant 检索
    client = get_qdrant_client()
    try:
        t0 = time.time()
        resp = client.query_points(
            collection_name=collection_name,
            query=query_vec,
            query_filter=query_filter,
            limit=top_k,
        )
        search_time = time.time() - t0

        results = []
        for pt in resp.points:
            score = pt.score
            if score < min_score:
                continue
            payload = pt.payload or {}
            results.append({
                "score": round(score, 4),
                "file_id": payload.get("file_id", ""),
                "file_name": payload.get("file_name", ""),
                "chunk_index": payload.get("chunk_index", 0),
                "chunk_content": payload.get("chunk_content", ""),
                "summary": payload.get("summary", ""),
                "keywords": payload.get("keywords", []),
                "page_count": payload.get("page_count", 0),
                "total_chunks": payload.get("total_chunks", 0),
            })

        logger.info(f"[vlm_service] 检索完成: query='{query[:60]}...', "
                    f"collection={collection_name}, top_k={top_k}, "
                    f"命中={len(results)}, 耗时={search_time * 1000:.0f}ms")
        return results
    finally:
        client.close()


# ===================== 【VLM RAG 问答】 =====================

_RAG_CONTEXT_PROMPT = """你是一个专业的文档问答助手。基于以下从知识库中召回的相关文档片段，回答用户的问题。

要求：
1. 严格基于提供的文档片段回答，不要编造不存在的信息
2. 如果片段内容不足以回答问题，请明确说明
3. 回答时引用关键信息，标注来源片段编号
4. 使用 Markdown 格式组织回答

---
召回的相关文档片段：
{context}
---
"""


def rag_chat(
    query: str,
    collection_name: str,
    top_k: int = 5,
    file_id: Optional[str] = None,
    min_score: float = 0.0,
    max_context_chars: int = 15000,
) -> Dict[str, Any]:
    """
    基于召回的文档分块 + 用户问题，使用 LLM 生成回答。

    流程：
      1. search_chunks → 召回相关分块
      2. 拼接上下文 → LLM 回答

    Args:
        query: 用户问题
        collection_name: Qdrant collection
        top_k: 召回条数
        file_id: 限定文件 ID
        min_score: 最低相似度
        max_context_chars: 最大上下文字符数

    Returns:
        {
            "answer": "回答内容",
            "query": "用户问题",
            "collection_name": "collection",
            "recalled_chunks": [...],
            "recalled_count": 召回数,
        }
    """
    # Step 1: 检索相关分块
    chunks = search_chunks(
        query=query,
        collection_name=collection_name,
        top_k=top_k,
        file_id=file_id,
        min_score=min_score,
    )

    if not chunks:
        return {
            "answer": "未在知识库中找到与您问题相关的内容。请尝试换一种表述或检查文档是否已索引。",
            "query": query,
            "collection_name": collection_name,
            "recalled_chunks": [],
            "recalled_count": 0,
        }

    # Step 2: 拼接上下文
    context_parts = []
    total_chars = 0
    used_chunks = []
    for i, chunk in enumerate(chunks):
        content = chunk["chunk_content"]
        header = f"[片段 {i + 1}] 来源: {chunk['file_name']} (相关度: {chunk['score']})"
        block = f"{header}\n{content}"

        if total_chars + len(block) > max_context_chars:
            break
        context_parts.append(block)
        total_chars += len(block)
        used_chunks.append(chunk)

    context = "\n\n---\n\n".join(context_parts)

    # Step 3: LLM 回答
    prompt = f"用户问题：{query}"
    system_msg = _RAG_CONTEXT_PROMPT.format(context=context)

    logger.info(f"[vlm_service] RAG 问答: query='{query[:60]}...', "
                f"chunks={len(used_chunks)}, context_len={len(context)}")

    answer = call_llm(
        prompt=prompt,
        max_tokens=4096,
        temperature=0.3,
        system_prompt=system_msg,
    )

    return {
        "answer": answer,
        "query": query,
        "collection_name": collection_name,
        "recalled_chunks": used_chunks,
        "recalled_count": len(used_chunks),
    }


# ===================== 【集合管理】 =====================

def list_collections() -> List[Dict[str, Any]]:
    """列出所有 Qdrant collection 信息"""
    client = get_qdrant_client()
    try:
        collections = client.get_collections().collections
        result = []
        for c in collections:
            try:
                info = client.get_collection(c.name)
                result.append({
                    "name": c.name,
                    "points_count": info.points_count,
                    "vector_count": len(info.config.params.vectors) if info.config.params.vectors else 1,
                })
            except Exception:
                result.append({"name": c.name, "points_count": 0, "vector_count": 0})
        return result
    finally:
        client.close()


def delete_collection(collection_name: str) -> bool:
    """删除指定 collection"""
    client = get_qdrant_client()
    try:
        names = [c.name for c in client.get_collections().collections]
        if collection_name in names:
            client.delete_collection(collection_name)
            logger.info(f"[vlm_service] collection 已删除: {collection_name}")
            return True
        return False
    finally:
        client.close()


def delete_file_from_collection(collection_name: str, file_id: str) -> int:
    """从 collection 中删除指定文件的所有分块"""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_qdrant_client()
    try:
        # 先查找该文件的所有 points
        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )
        # 使用 scroll 获取所有匹配的 points
        points, _ = client.scroll(
            collection_name=collection_name,
            query_filter=query_filter,
            limit=10000,
            with_payload=["file_name"],
        )
        if not points:
            return 0

        point_ids = [pt.id for pt in points]
        client.delete(
            collection_name=collection_name,
            points_selector=point_ids,
        )
        logger.info(f"[vlm_service] 已删除文件: file_id={file_id}, "
                    f"chunks={len(point_ids)}, collection={collection_name}")
        return len(point_ids)
    finally:
        client.close()

