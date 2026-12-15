"""
storage.py - 多模态 RAG 存储层
===============================
负责将 VLM 解析结果存储到 Qdrant（向量检索）和 ES（关键词检索），
并提供检索接口。

存储结构：
  - Qdrant: 每个 chunk 一个 point，payload 包含文本、元数据、图片信息
  - ES: 每个 chunk 一个 document，支持全文检索
  - 图片信息: 存储在 chunk payload 的 content_struct 字段中
"""

import json
import logging
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path

import openai

from . import config

logger = logging.getLogger(__name__)


# ===================== 客户端初始化 =====================

_emb_client = openai.OpenAI(base_url=config.EMB_BASE_URL, api_key=config.API_KEY)
_rerank_client = openai.OpenAI(base_url=config.RERANK_BASE_URL, api_key=config.API_KEY)


def _get_qdrant_client():
    from qdrant_client import QdrantClient
    return QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT, timeout=30)


def _get_es_client():
    from elasticsearch import Elasticsearch
    return Elasticsearch([config.ES_HOST], request_timeout=30)


# ===================== 文本切块 =====================

def chunk_elements(
    elements: List[Dict],
    max_chunk_chars: int = 800,
    overlap_chars: int = 100,
) -> List[Dict[str, Any]]:
    """
    将 VLM 解析的 elements 切分为检索 chunk。

    切块策略：
      - 按元素顺序拼接，每个 chunk 不超过 max_chunk_chars
      - 相邻 chunk 保留 overlap_chars 重叠
      - 表格/图片元素单独成块（不截断）

    Args:
        elements: VLM 解析的 elements 列表
        max_chunk_chars: 每块最大字符数
        overlap_chars: 块间重叠字符数

    Returns:
        chunk 列表，每个 chunk 包含:
        {
            "chunk_id": "唯一ID",
            "text": "文本内容",
            "page": 页码,
            "element_types": ["paragraph", "table", ...],
            "content_struct": [...],  # 结构化内容（含图片信息）
            "doc_name": "文件名",
            "file_id": "文件ID",
        }
    """
    chunks = []
    current_text = ""
    current_elements = []
    current_pages = set()
    current_struct = []

    def _flush_chunk():
        nonlocal current_text, current_elements, current_pages, current_struct
        if not current_text.strip():
            return
        chunk_id = hashlib.md5(current_text[:200].encode()).hexdigest()[:12]
        chunks.append({
            "chunk_id": chunk_id,
            "text": current_text.strip(),
            "page": min(current_pages) if current_pages else 1,
            "element_types": list(set(current_elements)),
            "content_struct": current_struct.copy(),
        })
        # 保留尾部重叠
        if overlap_chars > 0 and len(current_text) > overlap_chars:
            overlap_text = current_text[-overlap_chars:]
            current_text = overlap_text
            # 保留重叠部分的元素类型
            current_elements = []
            current_pages = set()
            current_struct = []
        else:
            current_text = ""
            current_elements = []
            current_pages = set()
            current_struct = []

    for elem in elements:
        elem_type = elem.get("type", "paragraph")
        content = elem.get("content", "")
        page = elem.get("page", 1)

        if not content.strip():
            continue

        # 表格和图片单独成块
        if elem_type in ("table", "image"):
            _flush_chunk()
            chunk_id = hashlib.md5(f"{elem_type}_{content[:100]}".encode()).hexdigest()[:12]
            struct_entry = {"type": elem_type, "content": content, "page": page}
            if elem_type == "image":
                struct_entry["image_summary"] = content
            chunks.append({
                "chunk_id": chunk_id,
                "text": content,
                "page": page,
                "element_types": [elem_type],
                "content_struct": [struct_entry],
            })
            continue

        # 普通文本元素：累加到当前块
        if len(current_text) + len(content) > max_chunk_chars and current_text.strip():
            _flush_chunk()

        if current_text:
            current_text += "\n" + content
        else:
            current_text = content
        current_elements.append(elem_type)
        current_pages.add(page)
        current_struct.append({"type": elem_type, "content": content, "page": page})

    # 刷新最后一块
    _flush_chunk()

    logger.info(f"[storage] 切块完成: {len(elements)} elements → {len(chunks)} chunks")
    return chunks


# ===================== 向量化 =====================

def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    批量获取文本向量。

    Args:
        texts: 文本列表
        batch_size: 每批处理数量

    Returns:
        向量列表
    """
    if not texts:
        return []

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        clean_batch = [t if t.strip() else " " for t in batch]
        try:
            response = _emb_client.embeddings.create(
                model=config.EMB_MODEL_NAME,
                input=clean_batch,
            )
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([item.embedding for item in sorted_data])
            logger.info(f"[storage] Embedding 批次 {i // batch_size + 1}: "
                        f"{len(batch)} texts → {len(sorted_data)} vectors")
        except Exception as e:
            logger.error(f"[storage] Embedding 批次 {i // batch_size + 1} 失败: {e}")
            dim = config.EMB_DIM
            all_embeddings.extend([[0.0] * dim] * len(batch))

    return all_embeddings


# ===================== Qdrant 存储 =====================

def init_qdrant_collection():
    """初始化 Qdrant collection（如不存在则创建）"""
    client = _get_qdrant_client()
    try:
        collections = client.get_collections().collections
        exists = any(c.name == config.QDRANT_COLLECTION for c in collections)
        if not exists:
            from qdrant_client.models import VectorParams, Distance
            client.create_collection(
                collection_name=config.QDRANT_COLLECTION,
                vectors_config=VectorParams(size=config.EMB_DIM, distance=Distance.COSINE),
            )
            logger.info(f"[storage] 创建 Qdrant collection: {config.QDRANT_COLLECTION} "
                        f"(dim={config.EMB_DIM})")
        else:
            logger.info(f"[storage] Qdrant collection 已存在: {config.QDRANT_COLLECTION}")
    finally:
        client.close()


def store_to_qdrant(chunks: List[Dict], doc_name: str, file_id: str):
    """
    将 chunks 存储到 Qdrant。

    Args:
        chunks: 切块结果列表
        doc_name: 文件名
        file_id: 文件 ID
    """
    client = _get_qdrant_client()
    try:
        texts = [c["text"] for c in chunks]
        vectors = embed_texts(texts)

        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = {
                "chunk_id": chunk["chunk_id"],
                "content": chunk["text"],
                "page": chunk["page"],
                "element_types": chunk["element_types"],
                "content_struct": json.dumps(chunk.get("content_struct", []), ensure_ascii=False),
                "doc_name": doc_name,
                "file_id": file_id,
                "chunk_index": i,
            }
            from qdrant_client.models import PointStruct
            point_id = int(hashlib.md5(f"{file_id}_{chunk['chunk_id']}".encode()).hexdigest()[:12], 16) % (10 ** 10)
            points.append(PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            ))

        if points:
            client.upsert(collection_name=config.QDRANT_COLLECTION, points=points)
            logger.info(f"[storage] Qdrant 存储完成: {len(points)} chunks (doc={doc_name})")
    finally:
        client.close()


# ===================== ES 存储 =====================

def init_es_index():
    """初始化 ES 索引（如不存在则创建）"""
    es = _get_es_client()
    try:
        if not es.indices.exists(index=config.ES_INDEX):
            mapping = {
                "mappings": {
                    "properties": {
                        "chunk_id": {"type": "keyword"},
                        "content": {"type": "text", "analyzer": "ik_max_word",
                                    "search_analyzer": "ik_smart"},
                        "content_text": {"type": "text", "analyzer": "ik_max_word",
                                         "search_analyzer": "ik_smart"},
                        "page": {"type": "integer"},
                        "element_types": {"type": "keyword"},
                        "content_struct": {"type": "text", "index": False},
                        "doc_name": {"type": "keyword"},
                        "file_id": {"type": "keyword"},
                        "chunk_index": {"type": "integer"},
                    }
                }
            }
            es.indices.create(index=config.ES_INDEX, body=mapping)
            logger.info(f"[storage] 创建 ES 索引: {config.ES_INDEX}")
        else:
            logger.info(f"[storage] ES 索引已存在: {config.ES_INDEX}")
    finally:
        es.close()


def store_to_es(chunks: List[Dict], doc_name: str, file_id: str):
    """
    将 chunks 存储到 ES。

    Args:
        chunks: 切块结果列表
        doc_name: 文件名
        file_id: 文件 ID
    """
    es = _get_es_client()
    try:
        for i, chunk in enumerate(chunks):
            doc = {
                "chunk_id": chunk["chunk_id"],
                "content": chunk["text"],
                "content_text": chunk["text"],
                "page": chunk["page"],
                "element_types": chunk["element_types"],
                "content_struct": json.dumps(chunk.get("content_struct", []), ensure_ascii=False),
                "doc_name": doc_name,
                "file_id": file_id,
                "chunk_index": i,
            }
            es.index(index=config.ES_INDEX, id=f"{file_id}_{chunk['chunk_id']}", body=doc)
        logger.info(f"[storage] ES 存储完成: {len(chunks)} chunks (doc={doc_name})")
    finally:
        es.close()


# ===================== 检索 =====================

def search_vector(query: str, top_k: int = None, file_id: str = None) -> List[Dict]:
    """
    向量检索（Qdrant）。

    Args:
        query: 查询文本
        top_k: 召回数量
        file_id: 限定文件 ID（可选）

    Returns:
        检索结果列表
    """
    top_k = top_k or config.VECTOR_TOP_K
    client = _get_qdrant_client()
    try:
        query_vec = embed_texts([query])[0]

        from qdrant_client.models import Filter, FieldCondition, MatchValue
        query_filter = None
        if file_id:
            query_filter = Filter(
                must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
            )

        resp = client.query_points(
            collection_name=config.QDRANT_COLLECTION,
            query=query_vec,
            limit=top_k,
            query_filter=query_filter,
        )

        hits = []
        for pt in resp.points:
            payload = pt.payload or {}
            hits.append({
                "chunk_id": payload.get("chunk_id", ""),
                "text": payload.get("content", ""),
                "page": payload.get("page", 1),
                "doc_name": payload.get("doc_name", ""),
                "file_id": payload.get("file_id", ""),
                "score": pt.score,
                "source": "vector",
                "content_struct": _safe_json_loads(payload.get("content_struct", "[]")),
            })
        logger.info(f"[storage] 向量检索: query='{query[:30]}...', hits={len(hits)}")
        return hits
    finally:
        client.close()


def search_es(query: str, top_k: int = None, file_id: str = None) -> List[Dict]:
    """
    ES 关键词检索。

    Args:
        query: 查询文本
        top_k: 召回数量
        file_id: 限定文件 ID（可选）

    Returns:
        检索结果列表
    """
    top_k = top_k or config.ES_TOP_K
    es = _get_es_client()
    try:
        must_clauses = [
            {"multi_match": {
                "query": query,
                "fields": ["content^2", "content_text"],
                "type": "best_fields",
            }}
        ]
        if file_id:
            must_clauses.append({"term": {"file_id": file_id}})

        es_query = {
            "query": {"bool": {"must": must_clauses}},
            "size": top_k,
            "_source": ["chunk_id", "content", "content_text", "page",
                        "doc_name", "file_id", "content_struct", "element_types"],
        }

        resp = es.search(index=config.ES_INDEX, body=es_query)
        hits = []
        for hit in resp.get("hits", {}).get("hits", []):
            src = hit["_source"]
            score = hit.get("_score", 0)
            hits.append({
                "chunk_id": src.get("chunk_id", ""),
                "text": src.get("content", "") or src.get("content_text", ""),
                "page": src.get("page", 1),
                "doc_name": src.get("doc_name", ""),
                "file_id": src.get("file_id", ""),
                "score": score,
                "source": "es",
                "content_struct": _safe_json_loads(src.get("content_struct", "[]")),
            })
        logger.info(f"[storage] ES 检索: query='{query[:30]}...', hits={len(hits)}")
        return hits
    finally:
        es.close()


def _safe_json_loads(s: str) -> list:
    """安全解析 JSON 字符串"""
    try:
        return json.loads(s) if s else []
    except (json.JSONDecodeError, TypeError):
        return []


# ===================== RRF 融合 =====================

def rrf_merge(
    vector_hits: List[Dict],
    es_hits: List[Dict],
    top_k: int = None,
) -> List[Dict]:
    """
    RRF（Reciprocal Rank Fusion）融合多路检索结果。

    Args:
        vector_hits: 向量检索结果
        es_hits: ES 检索结果
        top_k: 融合后保留数量

    Returns:
        融合后的结果列表（按 RRF 分数降序）
    """
    top_k = top_k or config.RRF_TOP_K
    k = config.RRF_K

    # 收集所有 chunk_id
    chunk_map = {}
    for rank, hit in enumerate(vector_hits):
        cid = hit["chunk_id"]
        if cid not in chunk_map:
            chunk_map[cid] = hit.copy()
            chunk_map[cid]["rrf_score"] = 0
        chunk_map[cid]["rrf_score"] += 1.0 / (k + rank + 1)

    for rank, hit in enumerate(es_hits):
        cid = hit["chunk_id"]
        if cid not in chunk_map:
            chunk_map[cid] = hit.copy()
            chunk_map[cid]["rrf_score"] = 0
        chunk_map[cid]["rrf_score"] += 1.0 / (k + rank + 1)

    # 按 RRF 分数降序排序
    merged = sorted(chunk_map.values(), key=lambda x: x["rrf_score"], reverse=True)
    return merged[:top_k]


# ===================== Rerank =====================

def rerank(query: str, hits: List[Dict], top_k: int = None) -> List[Dict]:
    """
    使用 Reranker 模型对检索结果重排。

    Args:
        query: 查询文本
        hits: 检索结果列表
        top_k: 重排后保留数量

    Returns:
        重排后的结果列表
    """
    top_k = top_k or config.RERANK_TOP_K
    if not hits:
        return []

    texts = [h["text"] for h in hits]
    try:
        response = _rerank_client.chat.completions.create(
            model=config.RERANK_MODEL_NAME,
            messages=[{"role": "user", "content": query}],
            extra_body={
                "documents": texts,
            },
        )
        # vLLM reranker 返回格式
        scores = []
        if hasattr(response, "choices") and response.choices:
            for choice in response.choices:
                if hasattr(choice, "logprobs") and choice.logprobs:
                    scores.append(choice.logprobs)
                else:
                    scores.append(0.0)
        else:
            # 备用：从 response 中提取分数
            scores = [0.0] * len(texts)

        # 将分数附加到结果
        for i, hit in enumerate(hits):
            hit["rerank_score"] = scores[i] if i < len(scores) else 0.0

        # 过滤低分 + 排序
        filtered = [h for h in hits if h.get("rerank_score", 0) >= config.MIN_RERANK_SCORE]
        filtered.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        result = filtered[:top_k]

        logger.info(f"[storage] Rerank: {len(hits)} → {len(result)} hits "
                    f"(query='{query[:30]}...')")
        return result
    except Exception as e:
        logger.warning(f"[storage] Rerank 失败，使用原始排序: {e}")
        # Rerank 失败时按 RRF 分数排序
        hits.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
        return hits[:top_k]


# ===================== 图片信息提取 =====================

def extract_image_info(hits: List[Dict]) -> List[Dict]:
    """
    从检索结果中提取图片信息。

    Args:
        hits: 检索结果列表

    Returns:
        图片信息列表: [{"doc_name": ..., "image_name": ..., "image_summary": ...}]
    """
    images = []
    for hit in hits:
        struct_list = hit.get("content_struct", [])
        if isinstance(struct_list, str):
            struct_list = _safe_json_loads(struct_list)
        for item in struct_list:
            if isinstance(item, dict) and item.get("type") == "image":
                images.append({
                    "doc_name": hit.get("doc_name", ""),
                    "image_name": f"page_{hit.get('page', 1)}_image",
                    "image_summary": item.get("image_summary", item.get("content", "")),
                    "page": hit.get("page", 1),
                })
    return images
