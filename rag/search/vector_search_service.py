"""
vector_search_service.py - 向量检索服务层（自包含，不依赖 vector_search.py）

对外提供简洁的函数式 API。
- Windows: search 通过子进程执行，避免 deepdoc DLL 与 PyTorch c10.dll 冲突
- Linux/macOS: search 直接在当前进程内调用

对外接口：
  - search(query, ...) -> dict          执行向量检索，返回结构化结果
  - list_collections() -> list          获取所有可用 collection
  - get_strategies() -> dict            获取支持的检索策略说明

命令行用法（独立运行测试）：
  python vector_search_service.py --query "测试查询" --collection "v2_chunks"
"""

import json
import os
import re
import sys
import time
import logging
import subprocess
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)

# ─── 路径配置 ──────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
_WORKER_SCRIPT = os.path.join(_SCRIPT_DIR, "api_search_worker.py")

# 确保项目根目录在 sys.path 中
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── 从统一配置文件导入服务地址 ────────────────────────────────────────────────────────
from config.service_config import (
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION_NAME,
    BGE_M3_API_URL,
    BGE_M3_MODEL,
    FALLBACK_EMB_MODEL,
)

_emb_backend = None
_emb_model = None
_VEC_DIM = None       # 动态维度，由 _init_backend() 确定

# 检索策略描述
STRATEGIES = {
    "single": "单向量检索 (text_vec)",
    "multi": "多向量分别检索",
    "fusion": "多策略融合检索 (RRF)",
    "hybrid": "关键词+向量混合检索",
}

KW_METHODS = {
    "jieba": "jieba TF-IDF 分词",
    "llm": "大模型提取",
    "combine": "jieba + 大模型融合",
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
    """从 HuggingFace 本地缓存中解析模型的 snapshot 路径"""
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
    """检测 bge-m3 API 是否可用"""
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
    """初始化向量化后端：优先 bge-m3 API，不可用时加载/下载本地模型"""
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
    """编码文本为向量（自动选择后端）"""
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
    """编码查询文本为向量"""
    vec = _encode([text])
    return vec[0]


# ============ Collection 发现 ============

def discover_collections():
    """扫描所有 Qdrant（服务端），返回 collection 信息列表"""
    from qdrant_client import QdrantClient
    collections = []
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
        for coll in client.get_collections().collections:
            info = client.get_collection(coll.name)
            count = info.points_count
            vector_params = info.config.params.vectors
            if hasattr(vector_params, 'size'):
                collections.append({
                    "name": coll.name,
                    "client_type": "server",
                    "dimension": vector_params.size,
                    "points_count": count,
                    "named_vectors": [],
                })
            elif isinstance(vector_params, dict):
                vec_names = list(vector_params.keys())
                dim = list(vector_params.values())[0].size
                collections.append({
                    "name": coll.name,
                    "client_type": "server",
                    "dimension": dim,
                    "points_count": count,
                    "named_vectors": vec_names,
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
    if file_directory:
        conditions.append(FieldCondition(key="file_directory", match=MatchValue(value=file_directory)))
    if extracted_time:
        conditions.append(FieldCondition(key="extracted_time", match=MatchValue(value=extracted_time)))
    # 时间范围过滤（从查询时间意图自动解析）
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
                         file_directory=None, extracted_time=None,
                         time_range=None) -> List[Dict]:
    query_vec = encode_query(query)
    using_param = vector_name if named_vectors else None
    qf = _build_filter(method, role, source, file_directory, extracted_time, time_range)
    kwargs = {"query_filter": qf} if qf else {}
    if using_param:
        kwargs["using"] = using_param
    response = client.query_points(
        collection_name=coll_name, query=query_vec, limit=top_k, **kwargs,
    )
    return [_format_point(pt, "single") for pt in response.points]


def search_multi_strategy_fusion(client, coll_name, query, top_k, named_vectors,
                                 method=None, role=None, source=None,
                                 file_directory=None, extracted_time=None,
                                 time_range=None) -> List[Dict]:
    if not named_vectors:
        return search_single_vector(client, coll_name, query, top_k, "text_vec",
                                    None, method, role, source, file_directory, extracted_time, time_range)

    # 排除 table_vec（与 text_vec 内容重复）和 file_name_vec（非语义向量），增大 title_vec 权重
    fusion_vectors = [v for v in named_vectors if v not in ("file_name_vec", "table_vec", "text_vec")]
    if not fusion_vectors:
        fusion_vectors = named_vectors[:3]

    # title_vec 权重提升：标题匹配对语义相关性更重要
    _VEC_WEIGHTS = {"title_vec": 1.5}

    query_vec = encode_query(query)
    qf = _build_filter(method, role, source, file_directory, extracted_time, time_range)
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


# ============ 核心检索调度 ============

def execute_query(client, coll_name, named_vectors, original_query,
                  strategy="fusion", use_llm=False, top_k=10, kw_method="jieba",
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

    # 执行检索
    all_results = []
    if strategy == "fusion" and has_named:
        for q in queries:
            results = search_multi_strategy_fusion(client, coll_name, q, top_k, named_vectors, method, role, source, file_directory, extracted_time, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    elif strategy == "single" or not has_named:
        for q in queries:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors if has_named else None, method, role, source, file_directory, extracted_time, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    elif strategy == "multi" and has_named:
        for q in queries[:1]:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors, method, role, source, file_directory, extracted_time, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)
    else:
        for q in queries:
            results = search_single_vector(client, coll_name, q, top_k, "text_vec",
                                           named_vectors if has_named else None, method, role, source, file_directory, extracted_time, time_range)
            all_results.extend(results)
        all_results = _deduplicate(all_results)

    all_results = _deduplicate(all_results)[:top_k]
    for i, r in enumerate(all_results):
        r["rank"] = i + 1

    return all_results


# ─── 对外服务接口 ─────────────────────────────────────────────────────────────

def list_collections() -> List[Dict[str, Any]]:
    """获取所有可用 Collection 列表"""
    return discover_collections()


def get_strategies() -> Dict[str, Any]:
    """获取支持的检索策略和关键词提取方法说明"""
    return {
        "strategies": STRATEGIES,
        "kw_methods": KW_METHODS,
    }


def search(
        query: str,
        collection_name: Optional[str] = None,
        strategy: str = "fusion",
        use_llm: bool = False,
        top_k: int = 10,
        kw_method: str = "jieba",
        method_filter: Optional[str] = None,
        role_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        file_directory: Optional[str] = None,
        extracted_time: Optional[str] = None,
        time_range: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    执行向量检索。
    - Windows: 通过子进程隔离执行，避免 DLL 冲突
    - Linux/macOS: 直接在当前进程内调用

    Args:
        query:           检索查询文本
        collection_name: 目标 collection 名称，None 则自动选择第一个
        strategy:        检索策略 - single / multi / fusion / hybrid
        use_llm:         是否启用 LLM 查询重写
        top_k:           返回结果数量 (1-50)
        kw_method:       关键词提取方法 - jieba / llm / combine
        method_filter:   过滤分块方法 (design / hierarchy / semantic)
        role_filter:     过滤块角色 (parent / child / search / chunk)
        source_filter:   过滤来源文件 (精确匹配)
        file_directory:  文件目录过滤 (精确匹配 Qdrant payload)
        extracted_time:  文档时间过滤 (精确匹配 Qdrant payload)
        time_range:      时间范围过滤 {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}，由查询时间意图自动解析

    Returns:
        {"code": 200, "data": {...}} 或 {"code": 500, "error": "..."}
    """
    _t0 = time.time()

    # 0. 清洗过滤参数（前端可能传入 "string"/"null"/"undefined" 等占位符）
    _INVALID_FILTERS = {"string", "null", "undefined", "none", ""}
    if method_filter and method_filter.lower() in _INVALID_FILTERS:
        method_filter = None
    if role_filter and role_filter.lower() in _INVALID_FILTERS:
        role_filter = None
    if source_filter and source_filter.lower() in _INVALID_FILTERS:
        source_filter = None
    if file_directory and file_directory.lower() in _INVALID_FILTERS:
        file_directory = None
    if extracted_time and extracted_time.lower() in _INVALID_FILTERS:
        extracted_time = None

    # 1. 发现 collections
    try:
        collections = list_collections()
    except Exception as e:
        logger.error(f"[search-service] 发现 collections 失败: {e}", exc_info=True)
        return {"code": 500, "error": f"发现 collections 失败: {str(e)}"}

    if not collections:
        return {"code": 404, "error": "未找到任何 Collection，请先构建索引"}

    # 2. 选择目标 collection（根据嵌入模型维度自动匹配带后缀的 collection）
    _init_backend()
    coll_names = {c["name"] for c in collections}

    if collection_name:
        # 优先尝试带维度后缀的 collection（如 deepdoc_semantic_chunks_1024）
        dim_suffix = f"{collection_name}_{_VEC_DIM}"
        if dim_suffix in coll_names:
            target_name = dim_suffix
            logger.info(f"[search-service] 自动匹配维度 collection: {collection_name} -> {target_name} (dim={_VEC_DIM})")
        elif collection_name in coll_names:
            target_name = collection_name
        else:
            available = [c["name"] for c in collections]
            return {"code": 400, "error": f"Collection '{collection_name}' 不存在，可用: {available}"}
    else:
        # 使用 service_config 中配置的默认 collection，按维度匹配
        default_base = QDRANT_COLLECTION_NAME
        default_dim = f"{default_base}_{_VEC_DIM}"
        if default_dim in coll_names:
            target_name = default_dim
            logger.info(f"[search-service] 使用配置默认 collection: {target_name} (dim={_VEC_DIM})")
        elif default_base in coll_names:
            target_name = default_base
            logger.info(f"[search-service] 使用配置默认 collection: {target_name}")
        else:
            target_name = collections[0]["name"]
            logger.warning(f"[search-service] 配置默认 collection '{default_base}' 不存在，回退到: {target_name}")

    # 找到目标 collection 信息
    coll_info = None
    for c in collections:
        if c["name"] == target_name:
            coll_info = c
            break

    # 3. 按平台分发
    if sys.platform == "win32":
        return _search_subprocess(
            query=query, target_name=target_name, strategy=strategy,
            use_llm=use_llm, top_k=top_k, kw_method=kw_method,
            method_filter=method_filter, role_filter=role_filter,
            source_filter=source_filter, file_directory=file_directory,
            extracted_time=extracted_time, time_range=time_range, timeout=300, _t0=_t0,
        )

    # Linux/macOS: 直接调用（自包含实现）
    return _search_direct(
        query=query, target_name=target_name, coll_info=coll_info,
        strategy=strategy, use_llm=use_llm, top_k=top_k, kw_method=kw_method,
        method_filter=method_filter, role_filter=role_filter,
        source_filter=source_filter, file_directory=file_directory,
        extracted_time=extracted_time, time_range=time_range, _t0=_t0,
    )


def _search_direct(query, target_name, coll_info, strategy, use_llm, top_k, kw_method,
                   method_filter, role_filter, source_filter,
                   file_directory=None, extracted_time=None, time_range=None, _t0=None) -> Dict[str, Any]:
    """Linux/macOS: 直接在当前进程内执行检索（自包含）"""
    # 预热
    _t_prewarm = time.time()
    _init_backend()
    try:
        import jieba
        import jieba.analyse
        jieba.initialize()
        jieba.analyse.extract_tags("预热", topK=1, withWeight=False)
    except Exception:
        pass
    _encode(["预热"])
    logger.info(f"[search-service] 预热完成, 耗时: {time.time()-_t_prewarm:.2f}s")

    client = get_client(target_name)
    try:
        _t_search = time.time()
        results = execute_query(
            client, target_name, coll_info.get("named_vectors", []),
            query,
            strategy=strategy,
            use_llm=use_llm,
            top_k=top_k,
            kw_method=kw_method,
            method=method_filter,
            role=role_filter,
            source=source_filter,
            file_directory=file_directory,
            extracted_time=extracted_time,
            time_range=time_range,
        )
        logger.info(f"[search-service] 检索完成, 结果数={len(results)}, "
                    f"耗时: {time.time()-_t_search:.2f}s")
        for _r in results:
            logger.info(f"[search-service]   Top{_r.get('rank', '?'):2d} | score={_r.get('score', 0):.6f} | "
                        f"source={(_r.get('source_file', ''))[:50]} | "
                        f"title={(_r.get('title', ''))[:50]} | "
                        f"content={(_r.get('content', '') or _r.get('text', ''))[:100]}")
        if not results:
            logger.warning(f"[search-service] 检索结果为空! collection={target_name}, query='{query[:100]}'")
    finally:
        client.close()

    total_elapsed = time.time() - _t0
    logger.info(f"[search-service] 总耗时={total_elapsed:.2f}s")

    return {
        "code": 200,
        "data": {
            "query": query,
            "collection": target_name,
            "strategy": strategy,
            "total": len(results),
            "results": results,
            "elapsed_seconds": round(total_elapsed, 2),
        }
    }


def _search_subprocess(query, target_name, strategy, use_llm, top_k, kw_method,
                       method_filter, role_filter, source_filter,
                       file_directory=None, extracted_time=None, time_range=None,
                       timeout=300, _t0=None) -> Dict[str, Any]:
    """Windows: 通过子进程隔离执行，避免 deepdoc DLL 与 PyTorch c10.dll 冲突"""
    import threading

    cmd = [
        sys.executable, _WORKER_SCRIPT,
        "--query", query,
        "--collection", target_name,
        "--strategy", strategy,
        "--use-llm", str(use_llm).lower(),
        "--top-k", str(top_k),
        "--kw-method", kw_method,
    ]
    if method_filter:
        cmd.extend(["--method-filter", method_filter])
    if role_filter:
        cmd.extend(["--role-filter", role_filter])
    if source_filter:
        cmd.extend(["--source-filter", source_filter])
    if file_directory:
        cmd.extend(["--file-directory", file_directory])
    if extracted_time:
        cmd.extend(["--extracted-time", extracted_time])
    if time_range:
        import json as _json
        cmd.extend(["--time-range", _json.dumps(time_range)])

    logger.info(f"[search-service] Windows 子进程模式, 命令: {' '.join(cmd)}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, cwd=_SCRIPT_DIR, env=env,
        encoding="utf-8", errors="replace",
    )

    stderr_lines = []

    def _read_stderr():
        try:
            for line in iter(proc.stderr.readline, ""):
                line = line.rstrip("\n\r")
                if line:
                    stderr_lines.append(line)
                    logger.info(f"[search-worker] {line}")
        except ValueError:
            pass

    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_err.start()

    try:
        stdout, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return {"code": 500, "error": f"检索超时（{timeout}s）"}

    t_err.join(timeout=5)

    if proc.returncode != 0:
        error_msg = "\n".join(stderr_lines[-10:]) if stderr_lines else f"exit code {proc.returncode}"
        return {"code": 500, "error": f"子进程失败: {error_msg}"}

    try:
        result = json.loads(stdout.strip())
    except json.JSONDecodeError as e:
        return {"code": 500, "error": f"解析结果失败: {e}"}

    results = result.get("results", [])
    total_elapsed = time.time() - _t0
    logger.info(f"[search-service] 子进程检索完成, collection={target_name}, "
                f"strategy={result.get('strategy', strategy)}, "
                f"结果数={len(results)}, 总耗时={total_elapsed:.2f}s")

    for _r in results:
        logger.info(f"[search-service]   Top{_r.get('rank', '?'):2d} | score={_r.get('score', 0):.6f} | "
                    f"source={(_r.get('source_file', ''))[:50]} | "
                    f"title={(_r.get('title', ''))[:50]} | "
                    f"content={(_r.get('content', '') or _r.get('text', ''))[:100]}")

    if not results:
        logger.warning(f"[search-service] 检索结果为空! collection={target_name}, query='{query[:100]}'")

    return {
        "code": 200,
        "data": {
            "query": query,
            "collection": result.get("collection", target_name),
            "strategy": result.get("strategy", strategy),
            "total": result.get("total", len(results)),
            "results": results,
            "elapsed_seconds": round(total_elapsed, 2),
        }
    }


# ─── 命令行入口（独立测试用） ─────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="向量检索服务 - 命令行测试")
    parser.add_argument("--query", required=True, help="查询文本")
    parser.add_argument("--collection", default=None, help="Collection 名称（默认自动选择）")
    parser.add_argument("--strategy", default="fusion", choices=["single", "multi", "fusion", "hybrid"])
    parser.add_argument("--use-llm", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--kw-method", default="jieba", choices=["jieba", "llm", "combine"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")

    print(f"\n{'='*60}")
    print(f"  向量检索服务 - 测试模式")
    print(f"{'='*60}")
    print(f"  查询: {args.query}")
    print(f"  策略: {args.strategy}, LLM: {args.use_llm}, Top-K: {args.top_k}")
    print()

    result = search(
        query=args.query,
        collection_name=args.collection,
        strategy=args.strategy,
        use_llm=args.use_llm,
        top_k=args.top_k,
        kw_method=args.kw_method,
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
