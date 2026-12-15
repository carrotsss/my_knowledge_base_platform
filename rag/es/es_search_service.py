"""
ES 检索服务层
=============
提供 ES 检索的 API 服务接口，支持两种模式：
- father: 父块直查（BM25 + 向量 + RRF 混合召回 → 重排 → 选块）
- fine:   子块召回 → 重排 → 聚合父块 → 回查详情 → 选块

共用配置、工具函数在 rag_common.py。
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional

import requests

from rag.es.rag_common import (
    es,
    EMBED_MODEL, RERANKER_MODEL, RERANKER_URL,
    TOKEN_PER_IMAGE, CHARS_PER_TOKEN, SYSTEM_PROMPT_TOKENS,
    RRF_K, MIN_SHOULD_MATCH, ENABLE_QUERY_REWRITE,
    get_embedding, count_image_elements, extract_titles,
    rewrite_query,
)

# 从统一配置文件导入 ES 索引名
from config.service_config import ES_FATHER_INDEX, ES_FINE_INDEX

logger = logging.getLogger(__name__)

# ===================== 索引配置（从统一配置导入） =====================
FINE_INDEX = ES_FINE_INDEX
FATHER_INDEX = ES_FATHER_INDEX

# ===================== 默认参数 =====================
DEFAULT_MODE = "both"  # both / father / fine
DEFAULT_TOP_K = 10
DEFAULT_RERANK_MIN_SCORE = 0.03
DEFAULT_CONTEXT_PROFILE = "medium"

# 各档位参数表（父块）
FATHER_PRESETS = {
    'small':  {'recall_top_k': 30,  'rerank_top_k': 15, 'min_chunk_count': 1, 'rerank_min_score': 0.05, 'max_total_tokens': 6000},
    'medium': {'recall_top_k': 50,  'rerank_top_k': 20, 'min_chunk_count': 2, 'rerank_min_score': 0.03, 'max_total_tokens': 20000},
    'large':  {'recall_top_k': 100, 'rerank_top_k': 30, 'min_chunk_count': 2, 'rerank_min_score': 0.02, 'max_total_tokens': 80000},
    'xlarge': {'recall_top_k': 150, 'rerank_top_k': 50, 'min_chunk_count': 3, 'rerank_min_score': 0.02, 'max_total_tokens': 140000},
}

# 各档位参数表（子块）
FINE_PRESETS = {
    'small':  {'fine_recall_top_k': 50,  'fine_rerank_top_k': 20,  'rerank_min_score': 0.05, 'min_chunk_count': 1, 'max_total_tokens': 6000},
    'medium': {'fine_recall_top_k': 200, 'fine_rerank_top_k': 100, 'rerank_min_score': 0.03, 'min_chunk_count': 2, 'max_total_tokens': 24000},
    'large':  {'fine_recall_top_k': 400, 'fine_rerank_top_k': 200, 'rerank_min_score': 0.02, 'min_chunk_count': 2, 'max_total_tokens': 90000},
    'xlarge': {'fine_recall_top_k': 600, 'fine_rerank_top_k': 300, 'rerank_min_score': 0.02, 'min_chunk_count': 3, 'max_total_tokens': 150000},
}


# ===================== 工具函数 =====================

def _estimate_father_tokens(src: Dict) -> int:
    """估算一个父块的 token 数"""
    text_chars = len(src.get("summary", "")) + len(src.get("content_text", ""))
    text_tokens = int(text_chars / CHARS_PER_TOKEN)
    struct = src.get("content_struct", [])
    img_tokens = count_image_elements(struct) * TOKEN_PER_IMAGE
    return text_tokens + img_tokens + 200


def _get_profile_params(mode: str, context_profile: str):
    """获取档位参数"""
    if mode == "fine":
        return FINE_PRESETS.get(context_profile, FINE_PRESETS['medium'])
    else:
        return FATHER_PRESETS.get(context_profile, FATHER_PRESETS['medium'])


# ===================== 父块 BM25 检索 =====================
def _father_search_bm25(query: str, size: int, father_index: str = "", file_name: str = "",
                        file_directory: str = "", extracted_time: str = "",
                        time_range: dict = None) -> Dict[str, Dict]:
    _idx = father_index or FATHER_INDEX
    must_clauses = [
        {
            "multi_match": {
                "query": query,
                "fields": ["doc_name.text^3", "summary^2", "content_text"],
                "type": "best_fields",
                "tie_breaker": 0.3,
                "minimum_should_match": MIN_SHOULD_MATCH
            }
        },
        {
            # 短语匹配：对完整短语命中给予更高权重，提升专业术语精确匹配
            "multi_match": {
                "query": query,
                "fields": ["doc_name.text^5", "summary^3", "content_text^2"],
                "type": "phrase",
                "slop": 2,
                "boost": 2.0
            }
        }
    ]
    filter_clauses = []
    if file_name:
        filter_clauses.append({"term": {"doc_name": file_name}})
    if file_directory:
        filter_clauses.append({"term": {"file_directory": file_directory}})
    if extracted_time:
        filter_clauses.append({"term": {"extracted_time": extracted_time}})
    if time_range and time_range.get("start") and time_range.get("end"):
        filter_clauses.append({"range": {"extracted_time": {"gte": time_range["start"], "lte": time_range["end"]}}})
    body = {
        "query": {
            "bool": {
                "must": must_clauses,
                "filter": filter_clauses
            }
        },
        "size": size,
        "_source": ["chunk_id", "doc_name", "file_id", "summary", "content_text",
                    "content_struct", "merge_type", "total_token_count"],
        "highlight": {
            "fields": {
                "doc_name.text": {"number_of_fragments": 0},
                "summary":      {"number_of_fragments": 1, "fragment_size": 150},
                "content_text": {"number_of_fragments": 2, "fragment_size": 120}
            },
            "pre_tags": ["【"], "post_tags": ["】"]
        }
    }
    try:
        resp = es.search(index=_idx, body=body)
    except Exception as e:
        logger.error(f"[ES检索] 父块BM25检索异常: {e}")
        return {}
    results = {}
    for hit in resp["hits"]["hits"]:
        src = hit["_source"]
        chunk_id = src.get("chunk_id", hit.get("_id", "unknown"))
        cid = f"{src.get('doc_name', 'unknown')}_{chunk_id}"
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": src,
            "highlight": hit.get("highlight", {})
        }
    return results


# ===================== 父块向量检索 =====================
def _father_search_vector(query_vector: List[float], size: int, father_index: str = "", file_name: str = "",
                          file_directory: str = "", extracted_time: str = "",
                          time_range: dict = None) -> Dict[str, Dict]:
    _idx = father_index or FATHER_INDEX
    knn_body = {
        "field": "content_vector",
        "query_vector": query_vector,
        "k": size,
        "num_candidates": size * 5,
    }
    # 构建过滤条件（支持多条件组合）
    filter_conditions = []
    if file_name:
        filter_conditions.append({"term": {"doc_name": file_name}})
    if file_directory:
        filter_conditions.append({"term": {"file_directory": file_directory}})
    if extracted_time:
        filter_conditions.append({"term": {"extracted_time": extracted_time}})
    if time_range and time_range.get("start") and time_range.get("end"):
        filter_conditions.append({"range": {"extracted_time": {"gte": time_range["start"], "lte": time_range["end"]}}})
    if len(filter_conditions) == 1:
        knn_body["filter"] = filter_conditions[0]
    elif len(filter_conditions) > 1:
        knn_body["filter"] = {"bool": {"filter": filter_conditions}}
    body = {
        "knn": knn_body,
        "size": size,
        "_source": ["chunk_id", "doc_name", "file_id", "summary", "content_text",
                    "content_struct", "merge_type", "total_token_count"]
    }
    try:
        resp = es.search(index=_idx, body=body)
    except Exception as e:
        logger.error(f"[ES检索] 父块向量检索异常: {e}")
        return {}
    results = {}
    for hit in resp["hits"]["hits"]:
        src = hit["_source"]
        chunk_id = src.get("chunk_id", hit.get("_id", "unknown"))
        cid = f"{src.get('doc_name', 'unknown')}_{chunk_id}"
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": src
        }
    return results


# ===================== 子块 BM25 检索 =====================
def _fine_search_bm25(query: str, size: int, fine_index: str = "", file_name: str = "",
                      file_directory: str = "", extracted_time: str = "",
                      time_range: dict = None) -> Dict[str, Dict]:
    _idx = fine_index or FINE_INDEX
    must_clauses = [{
        "multi_match": {
            "query": query,
            "fields": ["doc_name.text^2", "content"],
            "type": "best_fields",
            "minimum_should_match": MIN_SHOULD_MATCH
        }
    }]
    filter_clauses = []
    if file_name:
        filter_clauses.append({"term": {"doc_name": file_name}})
    if file_directory:
        filter_clauses.append({"term": {"file_directory": file_directory}})
    if extracted_time:
        filter_clauses.append({"term": {"extracted_time": extracted_time}})
    if time_range and time_range.get("start") and time_range.get("end"):
        filter_clauses.append({"range": {"extracted_time": {"gte": time_range["start"], "lte": time_range["end"]}}})
    body = {
        "query": {
            "bool": {
                "must": must_clauses,
                "filter": filter_clauses
            }
        },
        "size": size,
        "_source": ["fine_chunk_id", "doc_name", "file_id", "father_chunk_id",
                    "fine_local_index", "content"],
        "highlight": {
            "fields": {"content": {"number_of_fragments": 1, "fragment_size": 100}},
            "pre_tags": ["【"], "post_tags": ["】"]
        }
    }
    try:
        resp = es.search(index=_idx, body=body)
    except Exception as e:
        logger.error(f"[ES检索] 子块BM25检索异常: {e}")
        return {}
    results = {}
    for hit in resp["hits"]["hits"]:
        cid = hit["_id"]
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"],
            "highlight": hit.get("highlight", {})
        }
    return results


# ===================== 子块向量检索 =====================
def _fine_search_vector(query_vector: List[float], size: int, fine_index: str = "", file_name: str = "",
                        file_directory: str = "", extracted_time: str = "",
                        time_range: dict = None) -> Dict[str, Dict]:
    _idx = fine_index or FINE_INDEX
    knn_body = {
        "field": "content_vector",
        "query_vector": query_vector,
        "k": size,
        "num_candidates": size * 5,
    }
    # 构建过滤条件（支持多条件组合）
    filter_conditions = []
    if file_name:
        filter_conditions.append({"term": {"doc_name": file_name}})
    if file_directory:
        filter_conditions.append({"term": {"file_directory": file_directory}})
    if extracted_time:
        filter_conditions.append({"term": {"extracted_time": extracted_time}})
    if time_range and time_range.get("start") and time_range.get("end"):
        filter_conditions.append({"range": {"extracted_time": {"gte": time_range["start"], "lte": time_range["end"]}}})
    if len(filter_conditions) == 1:
        knn_body["filter"] = filter_conditions[0]
    elif len(filter_conditions) > 1:
        knn_body["filter"] = {"bool": {"filter": filter_conditions}}
    body = {
        "knn": knn_body,
        "size": size,
        "_source": ["fine_chunk_id", "doc_name", "file_id", "father_chunk_id",
                    "fine_local_index", "content"]
    }
    try:
        resp = es.search(index=_idx, body=body)
    except Exception as e:
        logger.error(f"[ES检索] 子块向量检索异常: {e}")
        return {}
    results = {}
    for hit in resp["hits"]["hits"]:
        cid = hit["_id"]
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"]
        }
    return results


# ===================== RRF 混合召回（父块） =====================
def _father_hybrid_recall(query: str, query_vector: List[float], size: int, father_index: str = "", file_name: str = "",
                          file_directory: str = "", extracted_time: str = "",
                          time_range: dict = None) -> List[Dict]:
    bm25_results = _father_search_bm25(query, size=int(size * 1.5), father_index=father_index, file_name=file_name,
                                       file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)
    vec_results = _father_search_vector(query_vector, size=int(size * 1.5), father_index=father_index, file_name=file_name,
                                        file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)

    bm25_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(bm25_results.keys(), key=lambda x: bm25_results[x]["score"], reverse=True))}
    vec_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(vec_results.keys(), key=lambda x: vec_results[x]["score"], reverse=True))}

    all_ids = set(bm25_ranks) | set(vec_ranks)
    scored = []
    for cid in all_ids:
        ranks = []
        if cid in bm25_ranks: ranks.append(bm25_ranks[cid])
        if cid in vec_ranks: ranks.append(vec_ranks[cid])
        rrf = sum(1.0 / (RRF_K + r) for r in ranks)
        scored.append((cid, rrf))

    scored.sort(key=lambda x: x[1], reverse=True)
    score_map = dict(scored)

    results = []
    for cid, _ in scored[:size]:
        src = bm25_results.get(cid, vec_results.get(cid))["source"]
        results.append({
            "chunk_id": src.get("chunk_id", cid),
            "doc_name": src["doc_name"],
            "source": src,
            "bm25_score": bm25_results[cid]["score"] if cid in bm25_results else None,
            "vector_score": vec_results[cid]["score"] if cid in vec_results else None,
            "rrf_score": round(score_map[cid], 6),
            "highlight": bm25_results[cid].get("highlight", {}) if cid in bm25_results else {}
        })
    return results


# ===================== RRF 混合召回（子块） =====================
def _fine_hybrid_recall(query: str, query_vector: List[float], size: int, fine_index: str = "", file_name: str = "",
                        file_directory: str = "", extracted_time: str = "",
                        time_range: dict = None) -> List[Dict]:
    bm25 = _fine_search_bm25(query, size=int(size * 1.5), fine_index=fine_index, file_name=file_name,
                             file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)
    vec = _fine_search_vector(query_vector, size=int(size * 1.5), fine_index=fine_index, file_name=file_name,
                              file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)

    bm25_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(bm25.keys(), key=lambda x: bm25[x]["score"], reverse=True))}
    vec_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(vec.keys(), key=lambda x: vec[x]["score"], reverse=True))}

    all_ids = set(bm25_ranks) | set(vec_ranks)
    scored = []
    for cid in all_ids:
        ranks = []
        if cid in bm25_ranks: ranks.append(bm25_ranks[cid])
        if cid in vec_ranks: ranks.append(vec_ranks[cid])
        scored.append((cid, sum(1.0 / (RRF_K + r) for r in ranks)))

    scored.sort(key=lambda x: x[1], reverse=True)
    score_map = dict(scored)

    results = []
    for cid, _ in scored[:size]:
        src = bm25.get(cid, vec.get(cid))["source"]
        results.append({
            "fine_id": cid,
            "doc_name": src["doc_name"],
            "father_chunk_id": src["father_chunk_id"],
            "source": src,
            "bm25_score": bm25[cid]["score"] if cid in bm25 else None,
            "vector_score": vec[cid]["score"] if cid in vec else None,
            "rrf_score": round(score_map[cid], 6),
            "highlight": bm25[cid].get("highlight", {}) if cid in bm25 else {}
        })
    return results


# ===================== 重排（通用） =====================
def _rerank_chunks(query: str, chunks: List[Dict], max_chars: int = 1500) -> List[Dict]:
    """对 chunks 进行重排，返回带 rerank_score 的列表"""
    if not chunks:
        return []

    documents = []
    for c in chunks:
        src = c["source"]
        if "content_text" in src:
            # 父块格式
            text = f"文档名：{src['doc_name']}\n"
            text += f"摘要：{src.get('summary', '')}\n"
            text += f"正文：{src.get('content_text', '')[:max_chars]}"
        else:
            # 子块格式
            text = f"文档名：{src['doc_name']}\n"
            text += f"内容：{src.get('content', '')[:max_chars]}"
        documents.append(text)

    data = {
        "model": RERANKER_MODEL,
        "query": query,
        "documents": documents,
        "normalize": True
    }
    resp = requests.post(RERANKER_URL, json=data, timeout=60)
    resp.raise_for_status()
    result = resp.json()

    for item in result["results"]:
        chunks[item["index"]]["rerank_score"] = round(item["relevance_score"], 6)

    ranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    return ranked


# ===================== 子块聚合为父块 =====================
def _aggregate_to_father(fine_chunks: List[Dict]) -> List[Dict]:
    agg = {}
    for fc in fine_chunks:
        key = f"{fc['doc_name']}_{fc['father_chunk_id']}"
        score = fc.get("rerank_score") or fc.get("rrf_score", 0)
        if key not in agg:
            agg[key] = {
                "doc_name": fc["doc_name"],
                "father_chunk_id": fc["father_chunk_id"],
                "total_score": 0.0,
                "hit_count": 0,
                "highlights": [],
            }
        agg[key]["total_score"] += score
        agg[key]["hit_count"] += 1
        if fc.get("highlight", {}).get("content"):
            agg[key]["highlights"].extend(fc["highlight"]["content"][:1])

    ranked = sorted(agg.values(), key=lambda x: x["total_score"], reverse=True)
    return ranked


# ===================== 批量回查父块详情 =====================
def _fetch_father_chunks(agg_list: List[Dict], father_index: str = "") -> List[Dict]:
    if not agg_list:
        return []

    _idx = father_index or FATHER_INDEX
    BATCH_SIZE = 50
    ids = [f"{item['doc_name']}_{item['father_chunk_id']}" for item in agg_list]
    agg_map = {f"{item['doc_name']}_{item['father_chunk_id']}": item for item in agg_list}

    all_docs = []
    for batch_start in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[batch_start:batch_start + BATCH_SIZE]
        try:
            resp = es.mget(index=_idx, ids=batch_ids, _source=True)
            all_docs.extend(resp["docs"])
        except Exception as e:
            logger.error(f"[ES检索] 批量回查父块详情异常: {e}")
            continue

    results = []
    for doc in all_docs:
        if not doc.get("found"):
            continue
        src = doc["_source"]
        key = doc["_id"]
        agg_info = agg_map.get(key, {})
        results.append({
            "chunk_id": src.get("chunk_id", doc.get("_id", "unknown")),
            "doc_name": src["doc_name"],
            "source": src,
            "agg_score": round(agg_info.get("total_score", 0), 6),
            "hit_count": agg_info.get("hit_count", 0),
            "highlights": agg_info.get("highlights", []),
        })

    results.sort(key=lambda x: x["agg_score"], reverse=True)
    return results


# ===================== 动态选块（父块模式） =====================
def _select_chunks_father(reranked: List[Dict], params: Dict) -> List[Dict]:
    min_count = params['min_chunk_count']
    min_score = params['rerank_min_score']
    max_tokens = params['max_total_tokens']

    selected = []
    total_tokens = SYSTEM_PROMPT_TOKENS

    for i, chunk in enumerate(reranked):
        tok = _estimate_father_tokens(chunk["source"])
        if i < min_count:
            selected.append(chunk)
            total_tokens += tok
            continue
        if chunk.get("rerank_score", 0) < min_score:
            continue
        if total_tokens + tok > max_tokens:
            continue
        selected.append(chunk)
        total_tokens += tok

    return selected


# ===================== 动态选块（子块模式） =====================
def _select_chunks_fine(father_chunks: List[Dict], params: Dict) -> List[Dict]:
    min_count = params['min_chunk_count']
    max_tokens = params['max_total_tokens']

    selected = []
    total_tokens = SYSTEM_PROMPT_TOKENS

    for i, chunk in enumerate(father_chunks):
        tok = _estimate_father_tokens(chunk["source"])
        if i < min_count:
            selected.append(chunk)
            total_tokens += tok
            continue
        if total_tokens + tok <= max_tokens:
            selected.append(chunk)
            total_tokens += tok

    return selected


# ===================== 格式化返回结果 =====================
def _format_father_result(chunks: List[Dict]) -> List[Dict]:
    """格式化父块结果为 API 返回格式"""
    results = []
    for i, c in enumerate(chunks, 1):
        src = c["source"]
        results.append({
            "rank": i,
            "chunk_id": src.get("chunk_id", ""),
            "doc_name": src.get("doc_name", ""),
            "file_id": src.get("file_id", ""),
            "summary": src.get("summary", ""),
            "content_text": src.get("content_text", ""),
            "content_struct": src.get("content_struct", []),
            "score": c.get("rerank_score") or c.get("rrf_score", 0),
            "bm25_score": c.get("bm25_score"),
            "vector_score": c.get("vector_score"),
            "rrf_score": c.get("rrf_score"),
            "rerank_score": c.get("rerank_score"),
            "highlight": c.get("highlight", {}),
        })
    return results


def _format_fine_result(father_chunks: List[Dict]) -> List[Dict]:
    """格式化子块聚合后的父块结果为 API 返回格式"""
    results = []
    for i, c in enumerate(father_chunks, 1):
        src = c["source"]
        results.append({
            "rank": i,
            "chunk_id": src.get("chunk_id", ""),
            "doc_name": src.get("doc_name", ""),
            "file_id": src.get("file_id", ""),
            "summary": src.get("summary", ""),
            "content_text": src.get("content_text", ""),
            "content_struct": src.get("content_struct", []),
            "score": c.get("agg_score", 0),
            "hit_count": c.get("hit_count", 0),
            "highlights": c.get("highlights", []),
        })
    return results


# ===================== 父块/子块检索辅助函数（供 both 模式并发调用） =====================

def _run_father_search(search_query, q_vec, params, father_index, file_name, file_directory, extracted_time, time_range, use_rerank):
    """执行父块检索流程，返回重排后的父块列表"""
    recall_size = params['recall_top_k']
    recalled = _father_hybrid_recall(search_query, q_vec, size=recall_size, father_index=father_index,
                                     file_name=file_name, file_directory=file_directory,
                                     extracted_time=extracted_time, time_range=time_range)
    if not recalled:
        return []
    if use_rerank:
        recalled = _rerank_chunks(search_query, recalled, max_chars=1500)
    return recalled


def _run_fine_search(search_query, q_vec, params, father_index, fine_index, file_name, file_directory, extracted_time, time_range, use_rerank):
    """执行子块检索流程，返回聚合后的父块列表（含 source 字段）"""
    recall_size = params['fine_recall_top_k']
    recalled = _fine_hybrid_recall(search_query, q_vec, size=recall_size, fine_index=fine_index,
                                   file_name=file_name, file_directory=file_directory,
                                   extracted_time=extracted_time, time_range=time_range)
    if not recalled:
        return []
    if use_rerank:
        recalled = _rerank_chunks(search_query, recalled, max_chars=800)
        min_score = params['rerank_min_score']
        recalled = [c for c in recalled if c.get("rerank_score", 0) >= min_score]
        rerank_top_k = params['fine_rerank_top_k']
        recalled = recalled[:rerank_top_k]
    if not recalled:
        return []
    # 聚合为父块
    agg_result = _aggregate_to_father(recalled)
    # 回查父块详情
    father_chunks = _fetch_father_chunks(agg_result, father_index=father_index)
    return father_chunks


# ===================== 主检索入口 =====================
def search(
        query: str,
        mode: str = DEFAULT_MODE,
        top_k: int = DEFAULT_TOP_K,
        context_profile: str = DEFAULT_CONTEXT_PROFILE,
        use_rerank: bool = True,
        use_query_rewrite: bool = False,
        rerank_min_score: Optional[float] = None,
        skip_select: bool = False,
        father_index: str = "",
        fine_index: str = "",
        file_name: str = "",
        file_directory: str = "",
        extracted_time: str = "",
        time_range: dict = None,
) -> Dict:
    """
    ES 检索主入口

    参数：
        query: 查询文本
        mode: "father"（父块直查）或 "fine"（子块→父块聚合）
        top_k: 返回结果数
        context_profile: 上下文档位 (small/medium/large/xlarge)
        use_rerank: 是否使用重排
        use_query_rewrite: 是否使用查询改写
        rerank_min_score: 重排最低分数阈值（None 则用档位默认值）
        skip_select: 跳过选块（供聚合接口使用，返回全部重排结果由上层统一筛选）
        father_index: 自定义父块索引名（不传则使用默认配置）
        fine_index: 自定义子块索引名（不传则使用默认配置）
        file_name: 按文档名过滤（不传则不过滤，只返回指定文档的块）

    返回：
        {
            "code": 200,
            "data": {
                "mode": "father"/"fine",
                "query": 原始查询,
                "search_query": 实际检索查询,
                "context_profile": 档位,
                "results": [...],
                "total": 结果数,
                "elapsed_seconds": 耗时
            }
        }
    """
    t0 = time.time()
    timing = {"total": 0.0}  # 各环节耗时（秒），随 data 返回供上层统计
    logger.info(f"[ES检索服务] 开始 query='{query[:100]}', mode={mode}, "
                f"profile={context_profile}, top_k={top_k}, file_directory={file_directory}, extracted_time={extracted_time}, time_range={time_range}")

    try:
        # 获取档位参数
        params = _get_profile_params(mode, context_profile)
        if rerank_min_score is not None:
            params['rerank_min_score'] = rerank_min_score

        # Step 0: 查询改写
        search_query = query
        if use_query_rewrite or ENABLE_QUERY_REWRITE:
            try:
                search_query = rewrite_query(query)
                logger.info(f"[ES检索服务] 查询改写: '{query}' → '{search_query}'")
            except Exception as e:
                logger.warning(f"[ES检索服务] 查询改写失败，使用原查询: {e}")

        # Step 1: 生成查询向量
        _t = time.perf_counter()
        q_vec = get_embedding(search_query)
        timing["embed_query"] = round(time.perf_counter() - _t, 4)

        # Step 2: 混合召回
        if mode == "father":
            recall_size = params['recall_top_k']
            _t = time.perf_counter()
            recalled = _father_hybrid_recall(search_query, q_vec, size=recall_size, father_index=father_index, file_name=file_name,
                                             file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)
            timing["father_recall"] = round(time.perf_counter() - _t, 4)
            logger.info(f"[ES检索服务] 父块混合召回 {len(recalled)} 条")

            if not recalled:
                return {
                    "code": 200,
                    "data": {
                        "mode": mode, "query": query, "search_query": search_query,
                        "context_profile": context_profile, "results": [], "total": 0,
                        "elapsed_seconds": round(time.time() - t0, 2),
                        "message": "未检索到相关结果"
                    }
                }

            # Step 3: 重排
            if use_rerank:
                recalled = _rerank_chunks(search_query, recalled, max_chars=1500)
                logger.info(f"[ES检索服务] 重排完成")

            # Step 4: 选块
            if skip_select:
                top_chunks = recalled
                logger.info(f"[ES检索服务] 跳过选块，保留全部 {len(top_chunks)} 条重排结果")
            else:
                top_chunks = _select_chunks_father(recalled, params)

        elif mode == "fine":
            recall_size = params['fine_recall_top_k']
            _t = time.perf_counter()
            recalled = _fine_hybrid_recall(search_query, q_vec, size=recall_size, fine_index=fine_index, file_name=file_name,
                                           file_directory=file_directory, extracted_time=extracted_time, time_range=time_range)
            timing["fine_recall"] = round(time.perf_counter() - _t, 4)
            logger.info(f"[ES检索服务] 子块混合召回 {len(recalled)} 条, 耗时={timing['fine_recall']}s")

            if not recalled:
                return {
                    "code": 200,
                    "data": {
                        "mode": mode, "query": query, "search_query": search_query,
                        "context_profile": context_profile, "results": [], "total": 0,
                        "elapsed_seconds": round(time.time() - t0, 2),
                        "message": "未检索到相关结果"
                    }
                }

            # Step 3: 子块重排
            if use_rerank:
                recalled = _rerank_chunks(search_query, recalled, max_chars=800)
                # 分数过滤
                min_score = params['rerank_min_score']
                recalled = [c for c in recalled if c.get("rerank_score", 0) >= min_score]
                rerank_top_k = params['fine_rerank_top_k']
                recalled = recalled[:rerank_top_k]
                logger.info(f"[ES检索服务] 子块重排+过滤后 {len(recalled)} 条")

            if not recalled:
                return {
                    "code": 200,
                    "data": {
                        "mode": mode, "query": query, "search_query": search_query,
                        "context_profile": context_profile, "results": [], "total": 0,
                        "elapsed_seconds": round(time.time() - t0, 2),
                        "message": "子块重排后无结果（分数均低于阈值）"
                    }
                }

            # Step 4: 聚合父块
            _t = time.perf_counter()
            agg_result = _aggregate_to_father(recalled)
            timing["fine_aggregate"] = round(time.perf_counter() - _t, 4)

            # Step 5: 回查父块详情
            _t = time.perf_counter()
            father_chunks = _fetch_father_chunks(agg_result, father_index=father_index)
            timing["fine_mget_father"] = round(time.perf_counter() - _t, 4)

            # Step 6: 选块
            if skip_select:
                top_chunks = father_chunks
                logger.info(f"[ES检索服务] 跳过选块，保留全部 {len(top_chunks)} 条结果")
            else:
                top_chunks = _select_chunks_fine(father_chunks, params)

        elif mode == "both":
            # 并发执行父块和子块检索
            father_params = _get_profile_params("father", context_profile)
            fine_params = _get_profile_params("fine", context_profile)
            if rerank_min_score is not None:
                father_params['rerank_min_score'] = rerank_min_score
                fine_params['rerank_min_score'] = rerank_min_score

            def _timed_call(key, fn, *args):
                """both 模式：分别记录父/子两路的完整耗时（含各自内部的重排与聚合）"""
                _s = time.perf_counter()
                try:
                    return fn(*args)
                finally:
                    timing[key] = round(time.perf_counter() - _s, 4)

            with ThreadPoolExecutor(max_workers=2) as executor:
                father_future = executor.submit(
                    _timed_call, "both_father_total", _run_father_search, search_query, q_vec, father_params,
                    father_index, file_name, file_directory, extracted_time, time_range, use_rerank
                )
                fine_future = executor.submit(
                    _timed_call, "both_fine_total", _run_fine_search, search_query, q_vec, fine_params,
                    father_index, fine_index, file_name, file_directory, extracted_time, time_range, use_rerank
                )
                father_chunks = father_future.result()
                fine_chunks = fine_future.result()

            logger.info(f"[ES检索服务] both模式: 父块 {len(father_chunks)} 条, 子块聚合 {len(fine_chunks)} 条")

            # 合并去重（以父块 chunk_id 为 key，父块结果优先）
            merged = {}
            for c in father_chunks:
                key = f"{c['doc_name']}_{c['chunk_id']}"
                c["_from"] = "father"
                merged[key] = c
            for c in fine_chunks:
                key = f"{c['doc_name']}_{c['chunk_id']}"
                if key not in merged:
                    c["_from"] = "fine"
                    merged[key] = c

            top_chunks = list(merged.values())
            top_chunks.sort(key=lambda x: x.get("rerank_score") or x.get("rrf_score") or x.get("agg_score", 0), reverse=True)
            logger.info(f"[ES检索服务] both模式合并后 {len(top_chunks)} 条（去重后）")

        else:
            return {"code": 400, "error": f"不支持的检索模式: {mode}"}

        # 截取 top_k
        top_chunks = top_chunks[:top_k]

        # 格式化结果
        if mode in ("father", "both"):
            results = _format_father_result(top_chunks)
        else:
            results = _format_fine_result(top_chunks)

        elapsed = round(time.time() - t0, 2)
        timing["total"] = elapsed
        logger.info(f"[ES检索服务] 完成, 耗时={elapsed}s, 返回 {len(results)} 条, 细分={timing}")

        return {
            "code": 200,
            "data": {
                "mode": mode,
                "query": query,
                "search_query": search_query,
                "context_profile": context_profile,
                "results": results,
                "total": len(results),
                "elapsed_seconds": elapsed,
                "timing": timing,
            }
        }

    except Exception as e:
        logger.error(f"[ES检索服务] 检索失败: {e}", exc_info=True)
        return {"code": 500, "error": f"ES检索失败: {str(e)}"}


# ===================== 获取可用索引列表 =====================
def list_indices() -> List[Dict]:
    """获取 ES 中可用的索引信息"""
    try:
        indices = []
        for index_name in [FATHER_INDEX, FINE_INDEX]:
            if es.indices.exists(index=index_name):
                info = es.indices.get(index=index_name)
                count = es.count(index=index_name)["count"]
                indices.append({
                    "name": index_name,
                    "docs_count": count,
                    "status": "available"
                })
            else:
                indices.append({
                    "name": index_name,
                    "docs_count": 0,
                    "status": "not_found"
                })
        return indices
    except Exception as e:
        logger.error(f"[ES检索服务] 获取索引列表失败: {e}", exc_info=True)
        return []


# ===================== 获取检索参数说明 =====================
def get_search_params() -> Dict:
    """返回支持的检索参数说明"""
    return {
        "modes": {
            "both": "混合模式（父块+子块并发检索 → 合并去重 → 返回）",
            "father": "父块直查模式（BM25+向量混合召回 → 重排 → 选块）",
            "fine": "子块模式（子块召回 → 重排 → 聚合父块 → 回查 → 选块）",
        },
        "context_profiles": {
            "small": "8K 上下文（轻量模型/快速问答）",
            "medium": "32K 上下文（常规模型）",
            "large": "128K 上下文（大上下文模型）",
            "xlarge": "200K+ 上下文（超大上下文模型）",
        },
        "defaults": {
            "mode": DEFAULT_MODE,
            "top_k": DEFAULT_TOP_K,
            "context_profile": DEFAULT_CONTEXT_PROFILE,
            "use_rerank": True,
            "use_query_rewrite": ENABLE_QUERY_REWRITE,
        }
    }
