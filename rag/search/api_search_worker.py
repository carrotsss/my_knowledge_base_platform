"""
api_search_worker.py - 向量检索子进程工作器（自包含，不依赖 vector_search.py）

在独立进程中运行向量检索，避免 torch c10.dll 与 deepdoc 原生 DLL 冲突。
由 vector_search_service.py 通过 subprocess 调用。

用法：
  python api_search_worker.py --query "查询文本" --collection "collection_name" [options]

输出：JSON 格式的检索结果到 stdout
"""
import json
import logging
import os
import re
import sys
import argparse
import time
from collections import defaultdict
from typing import List, Dict, Any, Optional

# 路径
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "..", "embed"))

# 配置 logger，输出到 stderr（供父进程实时读取）
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler(sys.stderr)
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)

# ============ 从统一配置文件导入服务地址 ============
from config.service_config import (
    QDRANT_HOST,
    QDRANT_PORT,
    BGE_M3_API_URL,
    BGE_M3_MODEL,
    FALLBACK_EMB_MODEL,
)

_emb_backend = None
_emb_model = None
_VEC_DIM = None

# 检索策略描述
STRATEGIES = {
    "single": "单向量检索 (text_vec)",
    "multi": "多向量分别检索",
    "fusion": "多策略融合检索 (RRF)",
    "hybrid": "关键词+向量混合检索",
}

# LLM 查询重写 Prompt
QUERY_REWRITE_PROMPT = """你是一个查询改写专家。用户将输入一个检索查询，你需要将其改写为3个不同角度的查询语句，以便在知识库中进行多维度检索。

要求：
1. 第一个改写：保持原意，用更精确/专业的表述
2. 第二个改写：从关键词提取角度，提取核心实体和概念
3. 第三个改写：从问题解答角度，转换为更具体的问题

输出格式（严格3行，每行一个改写结果）：
改写1: ...
改写2: ...
改写3: ...

原始查询：{query}"""

LLM_KEYWORD_EXTRACT_PROMPT = """你是一个关键词提取专家。从用户输入的查询语句中提取核心关键词，用于在知识库中进行精准检索。

要求：
1. 提取查询中的核心实体、概念和术语
2. 去除常见的疑问词、助词、连词等无意义词汇
3. 保留专业术语和业务概念
4. 按重要性从高到低排列

输出格式（每行一个关键词，最多{topK}个）：
关键词1
关键词2
...

查询语句：{query}"""


# ============ Embedding 后端 ============

def _resolve_local_model_path(model_name: str) -> str:
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_id == model_name:
                revisions = list(repo.revisions)
                if revisions:
                    return str(revisions[0].snapshot_path)
    except Exception:
        pass
    return model_name


def _check_bge_m3_api() -> bool:
    try:
        from openai import OpenAI
        client = OpenAI(base_url=BGE_M3_API_URL, api_key="EMPTY")
        r = client.embeddings.create(model=BGE_M3_MODEL, input=["ping"])
        dim = len(r.data[0].embedding)
        logger.info(f"  bge-m3 API 可用: {BGE_M3_API_URL} (维度={dim})")
        return True
    except Exception as e:
        logger.info(f"  bge-m3 API 不可用 ({BGE_M3_API_URL}): {type(e).__name__}")
        return False


def _init_backend():
    global _emb_backend, _emb_model, _VEC_DIM
    if _emb_backend is not None:
        return
    if _check_bge_m3_api():
        _emb_backend = "bge-m3"
        _VEC_DIM = 1024
        logger.info(f"  向量化后端: bge-m3 API ({BGE_M3_API_URL})")
        return
    logger.info(f"  回退到本地模型: {FALLBACK_EMB_MODEL}")
    local_path = _resolve_local_model_path(FALLBACK_EMB_MODEL)
    if local_path != FALLBACK_EMB_MODEL:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        logger.info(f"  本地缓存命中，离线加载: {local_path}")
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        logger.info(f"  本地无缓存，联网下载: {local_path}")
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    _emb_model = SentenceTransformer(local_path)
    _emb_backend = "local"
    _VEC_DIM = _emb_model.get_sentence_embedding_dimension()
    logger.info(f"  向量化后端: 本地模型 (维度={_VEC_DIM}, 耗时{time.time()-t0:.1f}s)")


def _encode(texts):
    _init_backend()
    if _emb_backend == "bge-m3":
        from openai import OpenAI
        client = OpenAI(base_url=BGE_M3_API_URL, api_key="EMPTY")
        all_vecs = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            r = client.embeddings.create(model=BGE_M3_MODEL, input=batch)
            all_vecs.extend([d.embedding for d in r.data])
        return all_vecs
    else:
        return _emb_model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()


def encode_query(text: str) -> List[float]:
    vec = _encode([text])
    return vec[0]


# ============ Collection 发现 ============

def discover_collections():
    """扫描所有 Qdrant collections，仅返回名称和基础信息（不逐个查询详情）"""
    from qdrant_client import QdrantClient
    collections = []
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
        # 只列出所有 collection 名称，不逐个查询详情
        for coll in client.get_collections().collections:
            collections.append({
                "name": coll.name,
                "client_type": "server",
                "dimension": None,  # 需要时才查询
                "points_count": None,
                "named_vectors": [],
            })
        client.close()
    except Exception as e:
        logger.info(f"  服务端 Qdrant ({QDRANT_HOST}:{QDRANT_PORT}) 不可用: {e}")
    return collections


def get_client(collection_name: str):
    from qdrant_client import QdrantClient
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)


# ============ LLM 查询重写 ============

def llm_rewrite_query(query: str) -> List[str]:
    try:
        from llm_client import call_llm
        prompt = QUERY_REWRITE_PROMPT.format(query=query)
        response = call_llm(prompt=prompt, stream=False, max_tokens=512, temperature=0.3)
        if not response:
            return [query]
        rewrites = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            m = re.match(r'^改写\d+[:：]\s*(.+)$', line)
            if m:
                rewrites.append(m.group(1).strip())
            elif re.match(r'^\d+[:：.]\s*(.+)$', line):
                m2 = re.match(r'^\d+[:：.]\s*(.+)$', line)
                rewrites.append(m2.group(1).strip())
        return rewrites if rewrites else [query]
    except Exception as e:
        logger.info(f"    LLM 重写失败 ({e})，使用原始查询")
        return [query]


# ============ 关键词提取 ============

def _extract_jieba(query: str, topK: int = 8) -> List[str]:
    import jieba
    import jieba.analyse
    keywords = []
    quoted = re.findall(r'[「""\'](.+?)[」""\']', query)
    keywords.extend(quoted)
    tfidf_kws = jieba.analyse.extract_tags(query, topK=topK, withWeight=False)
    for w in tfidf_kws:
        if w not in keywords:
            keywords.append(w)
    if len(keywords) < topK:
        stop_words = {"什么", "哪些", "如何", "怎么", "怎样", "需要", "多少", "是否",
                      "以及", "或者", "但是", "因为", "所以", "可以", "进行", "通过",
                      "对于", "关于", "其中", "并且", "还是", "已经", "这个", "那个",
                      "的", "了", "在", "是", "有", "和", "与", "及", "等", "中",
                      "不", "也", "都", "就", "到", "被", "把", "让", "用", "从",
                      "为", "对", "而", "于", "上", "下", "后", "前", "其", "之"}
        words = jieba.lcut(query)
        for w in words:
            w = w.strip()
            if len(w) >= 2 and w not in stop_words and w not in keywords:
                if re.match(r'^[\u4e00-\u9fff]+$', w) or len(w) > 1:
                    keywords.append(w)
                    if len(keywords) >= topK:
                        break
    return keywords[:topK]


def _extract_llm(query: str, topK: int = 8) -> List[str]:
    try:
        from llm_client import call_llm
        prompt = LLM_KEYWORD_EXTRACT_PROMPT.format(query=query, topK=topK)
        response = call_llm(prompt=prompt, stream=False, max_tokens=256, temperature=0.1)
        if not response:
            return []
        keywords = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            m = re.match(r'^(?:\d+[:：.\)]\s*|关键词\d+[:：]\s*)', line)
            if m:
                line = line[m.end():].strip()
            if line and len(line) <= 20 and line not in keywords:
                keywords.append(line)
            if len(keywords) >= topK:
                break
        return keywords
    except Exception as e:
        logger.info(f"    LLM 关键词提取失败 ({e})，回退 jieba")
        return []


def extract_keywords(query: str, topK: int = 8, method: str = "jieba") -> List[str]:
    if method == "llm":
        keywords = _extract_llm(query, topK)
        if not keywords:
            keywords = _extract_jieba(query, topK)
        return keywords[:topK]
    elif method == "combine":
        llm_kws = _extract_llm(query, topK)
        jieba_kws = _extract_jieba(query, topK)
        keywords = list(llm_kws)
        for w in jieba_kws:
            if w not in keywords:
                keywords.append(w)
            if len(keywords) >= topK:
                break
        return keywords[:topK]
    else:
        return _extract_jieba(query, topK)


# ============ 检索策略 ============

def _build_filter(method=None, role=None, source=None, file_directory=None, extracted_time=None,
                  time_range: dict = None):
    from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
    conditions = []
    if method:
        conditions.append(FieldCondition(key="chunk_method", match=MatchValue(value=method)))
    if role:
        conditions.append(FieldCondition(key="chunk_role", match=MatchValue(value=role)))
    if source:
        conditions.append(FieldCondition(key="source_file", match=MatchValue(value=source)))
    # file_directory 和 extracted_time 已改为命名向量语义匹配（file_directory_vec / extracted_time_vec），
    # 不再作为硬过滤条件，由 execute_query() 中的 _search_named_vector_fusion() 处理。
    # time_range 仍保留为 payload 范围过滤（无法用向量替代）。
    if time_range and time_range.get("start") and time_range.get("end"):
        conditions.append(FieldCondition(
            key="extracted_time",
            range=Range(gte=time_range["start"], lte=time_range["end"])
        ))
    return Filter(must=conditions) if conditions else None


def _format_point(point, strategy_name: str) -> Dict:
    payload = point.payload or {}
    text = payload.get("content", "") or payload.get("text", "")
    return {
        "score": round(point.score, 6),
        "strategy": strategy_name,
        "text": text,
        "text_preview": text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""),
        "source_file": payload.get("doc_name", "") or payload.get("source_file", ""),
        "file_id": payload.get("file_id", ""),
        "title": payload.get("title", ""),
        "summary": payload.get("summary", ""),
        "content": text,
        "page": payload.get("page", 0),
        "page_range": payload.get("page_range", []),
        "chunk_role": payload.get("chunk_role", payload.get("element_type", "")),
        "chunk_method": payload.get("chunk_method", ""),
        "chunk_index": payload.get("chunk_index", 0),
        "file_directory": payload.get("file_directory", ""),
        "extracted_time": payload.get("extracted_time", ""),
    }


def search_single_vector(client, coll_name, query, top_k, vector_name="text_vec",
                         named_vectors=None, method=None, role=None, source=None,
                         time_range=None) -> List[Dict]:
    query_vec = encode_query(query)
    using_param = vector_name if named_vectors else None
    qf = _build_filter(method, role, source, time_range=time_range)
    kwargs = {"query_filter": qf} if qf else {}
    if using_param:
        kwargs["using"] = using_param
    response = client.query_points(
        collection_name=coll_name, query=query_vec, limit=top_k, **kwargs,
    )
    return [_format_point(pt, "single") for pt in response.points]


def search_multi_strategy_fusion(client, coll_name, query, top_k, named_vectors,
                                 method=None, role=None, source=None,
                                 time_range=None) -> List[Dict]:
    if not named_vectors:
        return search_single_vector(client, coll_name, query, top_k, "text_vec",
                                    None, method, role, source, time_range)

    # 排除冗余向量：table_vec 与 text_vec 完全相同，text_vec 是全文拼接（content+summary+title+qa）
    # 其信息已被各独立向量完全覆盖，保留会在 RRF 中产生冗余投票
    fusion_vectors = [v for v in named_vectors if v not in ("file_name_vec", "table_vec", "text_vec")]
    if not fusion_vectors:
        fusion_vectors = named_vectors[:3]

    # title_vec 权重提升：标题匹配对语义相关性更重要
    _VEC_WEIGHTS = {"title_vec": 1.5}

    query_vec = encode_query(query)
    qf = _build_filter(method, role, source, time_range=time_range)
    all_results = {}

    for vec_name in fusion_vectors:
        vec_weight = _VEC_WEIGHTS.get(vec_name, 1.0)
        kwargs = {}
        if qf:
            kwargs["query_filter"] = qf
        response = client.query_points(
            collection_name=coll_name, query=query_vec, using=vec_name,
            limit=top_k * 2, **kwargs,
        )
        for rank, point in enumerate(response.points, 1):
            pid = str(point.id)
            if pid not in all_results:
                all_results[pid] = {
                    "id": point.id, "payload": point.payload or {},
                    "vector_scores": {}, "rrf_score": 0.0,
                }
            all_results[pid]["vector_scores"][vec_name] = point.score
            all_results[pid]["rrf_score"] += vec_weight * (1.0 / (20 + rank))

    sorted_results = sorted(all_results.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]

    results = []
    for item in sorted_results:
        payload = item["payload"]
        text = payload.get("content", "") or payload.get("text", "")
        vec_scores = list(item["vector_scores"].values())
        avg_score = sum(vec_scores) / len(vec_scores) if vec_scores else 0
        results.append({
            "score": round(item["rrf_score"], 6),
            "avg_vector_score": round(avg_score, 6),
            "vector_scores": {k: round(v, 4) for k, v in item["vector_scores"].items()},
            "strategy": "fusion",
            "text": text,
            "text_preview": text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""),
            "source_file": payload.get("doc_name", "") or payload.get("source_file", ""),
            "file_id": payload.get("file_id", ""),
            "title": payload.get("title", ""),
            "summary": payload.get("summary", ""),
            "content": text,
            "page": payload.get("page", 0),
            "page_range": payload.get("page_range", []),
            "chunk_role": payload.get("chunk_role", payload.get("element_type", "")),
            "chunk_method": payload.get("chunk_method", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "file_directory": payload.get("file_directory", ""),
            "extracted_time": payload.get("extracted_time", ""),
        })
    return results


def _deduplicate(results: List[Dict]) -> List[Dict]:
    seen = set()
    unique = []
    for r in results:
        key = (r.get("content", "") or r.get("text", ""))[:100]
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ============ 命名向量语义匹配（file_directory / extracted_time） ============

def _search_named_vector_fusion(client, coll_name, query_vec, named_vec_searches,
                                top_k, qf=None) -> List[Dict]:
    """
    对指定的命名向量进行检索并用 RRF 融合结果。
    用于 file_directory_vec / extracted_time_vec 等语义匹配场景。

    Args:
        named_vec_searches: 要搜索的命名向量列表，如 ["file_directory_vec", "extracted_time_vec"]
    """
    all_results = {}
    for vec_name in named_vec_searches:
        kwargs = {}
        if qf:
            kwargs["query_filter"] = qf
        response = client.query_points(
            collection_name=coll_name, query=query_vec, using=vec_name,
            limit=top_k * 2, **kwargs,
        )
        for rank, point in enumerate(response.points, 1):
            pid = str(point.id)
            if pid not in all_results:
                all_results[pid] = {
                    "id": point.id, "payload": point.payload or {},
                    "vector_scores": {}, "rrf_score": 0.0,
                }
            all_results[pid]["vector_scores"][vec_name] = point.score
            all_results[pid]["rrf_score"] += 1.0 / (20 + rank)

    results = []
    for item in sorted(all_results.values(), key=lambda x: x["rrf_score"], reverse=True):
        payload = item["payload"]
        text = payload.get("content", "") or payload.get("text", "")
        vec_scores = list(item["vector_scores"].values())
        avg_score = sum(vec_scores) / len(vec_scores) if vec_scores else 0
        results.append({
            "score": round(item["rrf_score"], 6),
            "avg_vector_score": round(avg_score, 6),
            "vector_scores": {k: round(v, 4) for k, v in item["vector_scores"].items()},
            "strategy": "fusion",
            "text": text,
            "text_preview": text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""),
            "source_file": payload.get("doc_name", "") or payload.get("source_file", ""),
            "file_id": payload.get("file_id", ""),
            "title": payload.get("title", ""),
            "summary": payload.get("summary", ""),
            "content": text,
            "page": payload.get("page", 0),
            "page_range": payload.get("page_range", []),
            "chunk_role": payload.get("chunk_role", payload.get("element_type", "")),
            "chunk_method": payload.get("chunk_method", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "file_directory": payload.get("file_directory", ""),
            "extracted_time": payload.get("extracted_time", ""),
        })
    return results


# ============ 核心检索调度 ============

def execute_query(client, coll_name, named_vectors, original_query,
                  strategy="fusion", use_llm=False, top_k=20, kw_method="jieba",
                  method=None, role=None, source=None,
                  file_directory=None, extracted_time=None,
                  time_range=None) -> List[Dict]:
    has_named = len(named_vectors) > 0
    logger.info(f"  原始查询: {original_query}")
    logger.info(f"  [execute_query] strategy={strategy}, use_llm={use_llm}, top_k={top_k}, "
                f"has_named={has_named}, named_vectors={named_vectors}")

    # LLM 查询重写
    queries = [original_query]
    if use_llm:
        _t0 = time.time()
        rewrites = llm_rewrite_query(original_query)
        if len(rewrites) > 1:
            queries = rewrites
            logger.info(f"  LLM 重写 ({len(rewrites)} 条):")
            for i, rw in enumerate(rewrites, 1):
                logger.info(f"    {i}. {rw}")
        logger.info(f"  [execute_query] LLM重写耗时: {(time.time()-_t0)*1000:.0f}ms")

    # 提取关键词
    keywords = extract_keywords(original_query, method=kw_method)
    logger.info(f"  提取关键词: {keywords}")

    # 执行主检索（fusion 向量：summary_vec, title_vec(×1.5), content_vec, qa_vec,
    # file_directory_vec, extracted_time_vec，已排除冗余的 text_vec/table_vec/file_name_vec）
    all_results = []
    if strategy == "fusion" and has_named:
        for q in queries:
            results = search_multi_strategy_fusion(client, coll_name, q, top_k, named_vectors, method, role, source, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    elif strategy == "single" or not has_named:
        for q in queries:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors if has_named else None, method, role, source, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    elif strategy == "multi" and has_named:
        for q in queries[:1]:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors, method, role, source, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    else:
        for q in queries:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors if has_named else None, method, role, source, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)

    all_results = _deduplicate(all_results)[:top_k]
    for i, r in enumerate(all_results):
        r["rank"] = i + 1

    return all_results


# ============ 主入口 ============

def main():
    _total_t0 = time.time()
    logger.info("[worker] ====== 启动 ======")

    parser = argparse.ArgumentParser(description="向量检索子进程工作器")
    parser.add_argument("--query", required=True, help="查询文本")
    parser.add_argument("--collection", required=True, help="Collection 名称")
    parser.add_argument("--strategy", default="fusion", help="检索策略")
    parser.add_argument("--use-llm", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--top-k", type=int, default=10, help="返回条数")
    parser.add_argument("--kw-method", default="jieba", help="关键词提取方法")
    parser.add_argument("--method-filter", default=None)
    parser.add_argument("--role-filter", default=None)
    parser.add_argument("--source-filter", default=None)
    parser.add_argument("--file-directory", default=None)
    parser.add_argument("--extracted-time", default=None)
    parser.add_argument("--time-range", default=None, help="时间范围 JSON，如 {\"start\":\"2024-01-01\",\"end\":\"2024-12-31\"}")

    args = parser.parse_args()
    logger.info(f"[worker] 参数: query='{args.query[:80]}', collection={args.collection}, "
                f"strategy={args.strategy}, use_llm={args.use_llm}, top_k={args.top_k}, kw_method={args.kw_method}")

    # 1. 初始化向量化后端
    _t1 = time.time()
    logger.info("[worker] 初始化向量化后端...")
    _init_backend()
    logger.info(f"[worker] 后端就绪: {_emb_backend}, 维度={_VEC_DIM}, 耗时: {time.time()-_t1:.2f}s")

    # 2. 预热 jieba
    _t2 = time.time()
    logger.info("[worker] 预热 jieba...")
    try:
        import jieba
        import jieba.analyse
        jieba.initialize()
        jieba.analyse.extract_tags("预热", topK=1, withWeight=False)
    except Exception:
        pass
    # 做一次空编码预热
    _encode(["预热"])
    logger.info(f"[worker] 预热完成, 耗时: {time.time()-_t2:.2f}s")

    # 3. 发现 collections
    _t3 = time.time()
    logger.info("[worker] 发现 collections...")
    collections = discover_collections()
    logger.info(f"[worker] 发现 {len(collections)} 个 collections, 耗时: {time.time()-_t3:.2f}s")
    coll_names = {c['name'] for c in collections}
    for c in collections:
        logger.info(f"[worker]   - {c['name']}: {c['points_count']} points, dim={c['dimension']}")

    # 4. 根据嵌入模型维度自动匹配带后缀的 collection
    target_collection = args.collection
    dim_suffix = f"{args.collection}_{_VEC_DIM}"
    
    # 直接尝试获取目标 collection 信息（避免遍历所有 collection）
    try:
        client_temp = get_client(target_collection)
        info_temp = client_temp.get_collection(target_collection)
        coll_info = {
            "name": target_collection,
            "client_type": "server",
            "dimension": info_temp.config.params.vectors.size if hasattr(info_temp.config.params.vectors, 'size') else list(info_temp.config.params.vectors.values())[0].size,
            "points_count": info_temp.points_count,
            "named_vectors": list(info_temp.config.params.vectors.keys()) if isinstance(info_temp.config.params.vectors, dict) else [],
        }
        client_temp.close()
        logger.info(f"[worker] 找到目标 collection: {target_collection}")
    except Exception:
        # 目标不存在，尝试带维度后缀的版本
        if dim_suffix != target_collection:
            try:
                client_temp = get_client(dim_suffix)
                info_temp = client_temp.get_collection(dim_suffix)
                coll_info = {
                    "name": dim_suffix,
                    "client_type": "server",
                    "dimension": info_temp.config.params.vectors.size if hasattr(info_temp.config.params.vectors, 'size') else list(info_temp.config.params.vectors.values())[0].size,
                    "points_count": info_temp.points_count,
                    "named_vectors": list(info_temp.config.params.vectors.keys()) if isinstance(info_temp.config.params.vectors, dict) else [],
                }
                client_temp.close()
                logger.info(f"[worker] 自动匹配维度 collection: {args.collection} -> {dim_suffix} (dim={_VEC_DIM})")
                target_collection = dim_suffix
            except Exception:
                logger.info(f"[worker] 错误: Collection '{args.collection}' 和 '{dim_suffix}' 均不存在!")
                result = {"error": f"Collection '{args.collection}' 和 '{dim_suffix}' 均不存在",
                          "available": list(coll_names)}
                print(json.dumps(result, ensure_ascii=False), flush=True)
                return
        else:
            logger.info(f"[worker] 错误: Collection '{args.collection}' 不存在!")
            result = {"error": f"Collection '{args.collection}' 不存在",
                      "available": list(coll_names)}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return

    # 维度兼容性检查：嵌入模型维度必须与 collection 维度一致
    if coll_info["dimension"] != _VEC_DIM:
        logger.info(f"[worker] 错误: 嵌入模型维度({_VEC_DIM}) 与 collection '{target_collection}' 维度({coll_info['dimension']}) 不匹配!")
        logger.info(f"[worker] 请用对应维度的模型重新构建 collection，或先构建 {target_collection}_{_VEC_DIM}")
        result = {
            "error": f"向量维度不匹配: 嵌入模型={_VEC_DIM}维, collection '{target_collection}'={coll_info['dimension']}维。"
                     f"请先构建 {args.collection}_{_VEC_DIM} collection",
            "available": list(coll_names),
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return

    logger.info(f"[worker] 目标 collection: {coll_info['name']}, points={coll_info['points_count']}, "
                f"dim={coll_info['dimension']}, named_vectors={coll_info.get('named_vectors', [])}")

    # 5. 执行检索
    _t4 = time.time()
    logger.info("[worker] 开始执行检索...")
    client = get_client(target_collection)
    try:
        results = execute_query(
            client, target_collection, coll_info.get("named_vectors", []),
            args.query,
            strategy=args.strategy,
            use_llm=args.use_llm,
            top_k=args.top_k,
            kw_method=args.kw_method,
            method=args.method_filter,
            role=args.role_filter,
            source=args.source_filter,
            file_directory=args.file_directory,
            extracted_time=args.extracted_time,
            time_range=json.loads(args.time_range) if args.time_range else None,
        )
    finally:
        client.close()
    logger.info(f"[worker] 检索完成, 结果数: {len(results)}, 耗时: {time.time()-_t4:.2f}s")

    # 打印每条检索结果详情
    for _r in results:
        logger.info(f"[worker]   Top{_r.get('rank', '?'):2d} | score={_r.get('score', 0):.6f} | "
                    f"source={(_r.get('source_file', ''))[:50]} | "
                    f"title={(_r.get('title', ''))[:50]} | "
                    f"content={(_r.get('content', '') or _r.get('text', ''))[:100]}")

    if not results:
        logger.warning(f"[worker] 检索结果为空! collection={target_collection}, query='{args.query[:100]}'")

    # 输出 JSON 结果到 stdout
    _total_elapsed = time.time() - _total_t0
    logger.info(f"[worker] ====== 完成 ====== 结果数={len(results)}, 总耗时={_total_elapsed:.2f}s")

    output = {
        "results": results,
        "collection": target_collection,
        "strategy": args.strategy,
        "total": len(results),
        "elapsed_seconds": round(_total_elapsed, 2),
    }
    print(json.dumps(output, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
