"""
vector_search.py - 增强版统一交互式向量检索系统

功能：
  - 自动发现所有 Qdrant collection（本地 + 服务端）
  - LLM 大模型查询重写，扩展语义检索
  - 多种检索策略：single / multi / fusion(RRF) / hybrid(关键词+向量)
  - 默认返回 Top-10 结果
  - 丰富输出：文件名、摘要、内容预览、关键词匹配、多维度打分
  - 按分块方法/角色过滤 (v2_chunks)
  - 按来源文件过滤

用法：
  D:\\Python\\Python312\\python.exe vector_search.py
  D:\\Python\\Python312\\python.exe vector_search.py --strategy fusion
  D:\\Python\\Python312\\python.exe vector_search.py --no-llm-rewrite
  D:\\Python\\Python312\\python.exe vector_search.py --top-k 5
"""

import os
import re
import sys
import time
from collections import defaultdict
from typing import List, Dict, Any, Optional

# ===================== 【环境变量 - 必须在所有 import 之前设置】 =====================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # 屏蔽 TF 日志
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"          # 关闭 oneDNN 警告
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像（下载/加载备用）
os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.join(
    os.path.expanduser("~"), ".cache", "torch", "sentence_transformers"
)

# 保证能导入项目模块
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _RAG_DIR)
sys.path.insert(0, os.path.join(_RAG_DIR, "embed"))

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

# ===================== 【路径 & 配置】 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QDRANT_DIRS = [
    os.path.join(BASE_DIR, "qdrant_data"),
    os.path.join(BASE_DIR, "qdrant_data_v2"),
]

# 服务端 Qdrant 配置
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))

EMB_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 本地模型快照路径（优先使用，避免网络依赖）
# 若为 None 则自动从 HF 缓存中查找
_LOCAL_MODEL_PATH = os.environ.get(
    "EMB_MODEL_PATH",
    os.path.join(
        os.path.expanduser("~"),
        ".cache", "huggingface", "hub",
        "models--BAAI--bge-small-zh-v1.5", "snapshots",
        "7999e1d3359715c523056ef9478215996d62a620",
    )
)

# 关键词提取方法描述
KW_METHODS = {
    "jieba": "jieba TF-IDF 分词",
    "llm": "大模型提取",
    "combine": "jieba + 大模型融合",
}

# 可变配置（方便命令行修改）
CFG = {
    "top_k": 10,
    "strategy": "fusion",
    "use_llm": False,
    "kw_method": "jieba",
}

# deepdoc_semantic 命名向量列表
DEEPDOC_VECTOR_NAMES = [
    "text_vec", "content_vec", "summary_vec",
    "title_vec", "qa_vec", "file_name_vec", "table_vec",
]

# 检索策略描述
STRATEGIES = {
    "single": "单向量检索 (text_vec)",
    "multi": "多向量分别检索",
    "fusion": "多策略融合检索 (RRF)",
    "hybrid": "关键词+向量混合检索",
}

# ===================== 【Embedding】 =====================
_emb_model = None


def _find_local_snapshot() -> Optional[str]:
    """在 HF 缓存目录中查找本地模型快照路径"""
    if _LOCAL_MODEL_PATH and os.path.isdir(_LOCAL_MODEL_PATH):
        # 验证快照目录包含必要文件
        if os.path.isfile(os.path.join(_LOCAL_MODEL_PATH, "config.json")):
            return _LOCAL_MODEL_PATH
    # 自动扫描缓存目录
    cache_base = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub"
    )
    model_dir_name = "models--" + EMB_MODEL_NAME.replace("/", "--")
    snapshots_dir = os.path.join(cache_base, model_dir_name, "snapshots")
    if os.path.isdir(snapshots_dir):
        for entry in os.listdir(snapshots_dir):
            snap_path = os.path.join(snapshots_dir, entry)
            if os.path.isdir(snap_path) and os.path.isfile(os.path.join(snap_path, "config.json")):
                return snap_path
    return None


def load_model():
    global _emb_model
    if _emb_model:
        return
    from sentence_transformers import SentenceTransformer
    print(f"  加载模型: {EMB_MODEL_NAME} ...", end="", flush=True)
    t0 = time.time()

    # 优先使用本地快照路径（完全离线，无网络依赖）
    local_path = _find_local_snapshot()
    if local_path:
        print(f" [本地: {local_path}]", end="", flush=True)
        _emb_model = SentenceTransformer(local_path)
    else:
        # 本地无缓存，使用国内镜像下载
        print(f" [从镜像下载: {os.environ.get('HF_ENDPOINT', 'huggingface.co')}]", end="", flush=True)
        _emb_model = SentenceTransformer(EMB_MODEL_NAME)

    dim = _emb_model.get_sentence_embedding_dimension()
    print(f" 模型就绪 (维度={dim}, 耗时{time.time()-t0:.1f}s)")


def prewarm():
    """预热：提前加载模型和 jieba 词典，避免首次查询时卡顿"""
    print("  预热中...", end="", flush=True)
    t0 = time.time()
    # 1. 加载 embedding 模型
    load_model()
    print("load model结束，耗时", time.time()-t0, "s，下面加载jieba")
    # 2. 预热 jieba（触发词典加载和 TF-IDF 缓存）
    try:
        import jieba
        import jieba.analyse
        jieba.initialize()
        # 用空字符串触发 TF-IDF 内部缓存初始化
        jieba.analyse.extract_tags("预热", topK=1, withWeight=False)
    except Exception:
        pass
    # 3. 做一次空编码，让 TF 完成 oneDNN 初始化
    encode(["预热"])
    print(f" 预热完成 (耗时{time.time()-t0:.1f}s)")


def encode(texts):
    load_model()
    return _emb_model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()


def encode_query(text: str) -> List[float]:
    """编码查询文本为向量"""
    vec = encode([text])
    return vec[0]


# ===================== 【LLM 查询重写】 =====================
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


def llm_rewrite_query(query: str) -> List[str]:
    """使用 LLM 重写查询，返回多个改写版本"""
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
        print(f"    LLM 重写失败 ({e})，使用原始查询")
        return [query]


# ===================== 【关键词提取方法】 =====================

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


def _extract_jieba(query: str, topK: int = 8) -> List[str]:
    """基于 jieba TF-IDF 提取关键词"""
    import jieba
    import jieba.analyse

    keywords = []

    # 高优：提取引号内的原文片段
    quoted = re.findall(r'[「""\'](.+?)[」""\']', query)
    keywords.extend(quoted)

    # 主力：jieba TF-IDF 关键词提取
    tfidf_kws = jieba.analyse.extract_tags(query, topK=topK, withWeight=False)
    for w in tfidf_kws:
        if w not in keywords:
            keywords.append(w)

    # 补充：jieba 分词 + 停用词过滤（当 TF-IDF 结果不足时）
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
    """使用大模型提取关键词"""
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
            # 支持 "1. xxx" / "关键词1: xxx" / 纯文本 等格式
            m = re.match(r'^(?:\d+[:：.\)]\s*|关键词\d+[:：]\s*)', line)
            if m:
                line = line[m.end():].strip()
            if line and len(line) <= 20 and line not in keywords:
                keywords.append(line)
            if len(keywords) >= topK:
                break
        return keywords
    except Exception as e:
        print(f"    LLM 关键词提取失败 ({e})，回退 jieba")
        return []


def extract_keywords(query: str, topK: int = 8, method: str = None) -> List[str]:
    """提取关键词，支持多种方法

    Args:
        query: 查询文本
        topK: 返回关键词数量上限
        method: 提取方法 - "jieba" / "llm" / "combine"
                默认使用 CFG["kw_method"]
    """
    if method is None:
        method = CFG.get("kw_method", "jieba")

    if method == "llm":
        keywords = _extract_llm(query, topK)
        # LLM 失败时回退 jieba
        if not keywords:
            keywords = _extract_jieba(query, topK)
        return keywords[:topK]

    elif method == "combine":
        # jieba + LLM 融合：取两者并集，LLM 结果优先
        llm_kws = _extract_llm(query, topK)
        jieba_kws = _extract_jieba(query, topK)
        # LLM 结果在前，jieba 补充不重复的
        keywords = list(llm_kws)
        for w in jieba_kws:
            if w not in keywords:
                keywords.append(w)
            if len(keywords) >= topK:
                break
        return keywords[:topK]

    else:
        # 默认 jieba
        return _extract_jieba(query, topK)


# ===================== 【Collection 发现】 =====================
def discover_collections():
    """扫描所有 Qdrant（本地 + 服务端），返回 collection 信息列表"""
    collections = []

    # 1. 本地目录
    for qdir in QDRANT_DIRS:
        if not os.path.isdir(qdir):
            continue
        try:
            client = QdrantClient(path=qdir)
            for coll in client.get_collections().collections:
                info = client.get_collection(coll.name)
                count = info.points_count
                vector_params = info.config.params.vectors
                if hasattr(vector_params, 'size'):
                    collections.append({
                        "name": coll.name,
                        "qdrant_path": qdir,
                        "client_type": "local",
                        "dimension": vector_params.size,
                        "points_count": count,
                        "has_filters": coll.name == "v2_chunks",
                        "named_vectors": [],
                    })
                elif isinstance(vector_params, dict):
                    vec_names = list(vector_params.keys())
                    dim = list(vector_params.values())[0].size
                    collections.append({
                        "name": coll.name,
                        "qdrant_path": qdir,
                        "client_type": "local",
                        "dimension": dim,
                        "points_count": count,
                        "has_filters": False,
                        "named_vectors": vec_names,
                    })
            client.close()
        except Exception as e:
            print(f"  警告: 无法读取 {qdir} - {e}")

    # 2. 服务端
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        for coll in client.get_collections().collections:
            info = client.get_collection(coll.name)
            count = info.points_count
            vector_params = info.config.params.vectors
            if hasattr(vector_params, 'size'):
                collections.append({
                    "name": coll.name,
                    "qdrant_path": f"{QDRANT_HOST}:{QDRANT_PORT}",
                    "client_type": "server",
                    "dimension": vector_params.size,
                    "points_count": count,
                    "has_filters": False,
                    "named_vectors": [],
                })
            elif isinstance(vector_params, dict):
                vec_names = list(vector_params.keys())
                dim = list(vector_params.values())[0].size
                collections.append({
                    "name": coll.name,
                    "qdrant_path": f"{QDRANT_HOST}:{QDRANT_PORT}",
                    "client_type": "server",
                    "dimension": dim,
                    "points_count": count,
                    "has_filters": False,
                    "named_vectors": vec_names,
                })
        client.close()
    except Exception as e:
        print(f"  服务端 Qdrant ({QDRANT_HOST}:{QDRANT_PORT}) 不可用: {e}")

    return collections


def get_client_for_collection(coll_info: Dict) -> QdrantClient:
    """根据 collection 信息获取对应的 Qdrant 客户端"""
    if coll_info["client_type"] == "server":
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    else:
        return QdrantClient(path=coll_info["qdrant_path"])


# ===================== 【检索策略】 =====================

def _build_filter(method=None, role=None, source=None):
    """构建 Qdrant 过滤条件"""
    conditions = []
    if method:
        conditions.append(FieldCondition(key="chunk_method", match=MatchValue(value=method)))
    if role:
        conditions.append(FieldCondition(key="chunk_role", match=MatchValue(value=role)))
    if source:
        conditions.append(FieldCondition(key="source_file", match=MatchValue(value=source)))
    return Filter(must=conditions) if conditions else None


def _format_point(point, strategy_name: str) -> Dict:
    """格式化单个 Qdrant point 为统一结果字典"""
    payload = point.payload or {}
    text = payload.get("content", "") or payload.get("text", "")
    return {
        "score": round(point.score, 6),
        "strategy": strategy_name,
        "text": text,
        "text_preview": text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""),
        "source_file": payload.get("doc_name", "") or payload.get("source_file", ""),
        "title": payload.get("title", ""),
        "summary": payload.get("summary", ""),
        "content": text,
        "page": payload.get("page", 0),
        "page_range": payload.get("page_range", []),
        "chunk_role": payload.get("chunk_role", payload.get("element_type", "")),
        "chunk_method": payload.get("chunk_method", ""),
        "chunk_index": payload.get("chunk_index", 0),
    }


def search_single_vector(client, coll_info, query, top_k, vector_name="text_vec",
                         method=None, role=None, source=None) -> List[Dict]:
    """策略1: 单向量检索"""
    _t0 = time.time()
    query_vec = encode_query(query)
    _t_encode = time.time() - _t0
    named_vectors = coll_info.get("named_vectors", [])
    using_param = vector_name if named_vectors else None
    qf = _build_filter(method, role, source)

    kwargs = {"query_filter": qf} if qf else {}
    if using_param:
        kwargs["using"] = using_param

    _t1 = time.time()
    response = client.query_points(
        collection_name=coll_info["name"],
        query=query_vec,
        limit=top_k,
        **kwargs,
    )
    _t_query = time.time() - _t1
    _n = len(response.points)
    print(f"    [single] vector={vector_name}, encode={_t_encode*1000:.0f}ms, "
          f"qdrant_query={_t_query*1000:.0f}ms, results={_n}")
    if _n > 0:
        print(f"    [single] Top1: score={response.points[0].score:.4f}, "
              f"source={(response.points[0].payload or {}).get('doc_name', '')[:40]}")
    return [_format_point(pt, "single") for pt in response.points]


def search_multi_strategy_fusion(client, coll_info, query, top_k,
                                  method=None, role=None, source=None) -> List[Dict]:
    """策略2: 多策略融合检索 - 多个向量分别检索后 RRF 融合排序"""
    _fusion_t0 = time.time()
    named_vectors = coll_info.get("named_vectors", [])
    if not named_vectors:
        return search_single_vector(client, coll_info, query, top_k, "text_vec", method, role, source)

    fusion_vectors = [v for v in named_vectors if v not in ("file_name_vec", "table_vec")]
    if not fusion_vectors:
        fusion_vectors = named_vectors[:3]

    query_vec = encode_query(query)
    qf = _build_filter(method, role, source)
    all_results = {}

    for vec_name in fusion_vectors:
        _tv0 = time.time()
        kwargs = {}
        if qf:
            kwargs["query_filter"] = qf
        response = client.query_points(
            collection_name=coll_info["name"],
            query=query_vec,
            using=vec_name,
            limit=top_k * 2,
            **kwargs,
        )
        _tv = time.time() - _tv0
        _nv = len(response.points)
        print(f"    [fusion] {vec_name}: {_tv*1000:.0f}ms, results={_nv}")
        for rank, point in enumerate(response.points, 1):
            pid = str(point.id)
            if pid not in all_results:
                all_results[pid] = {
                    "id": point.id,
                    "payload": point.payload or {},
                    "vector_scores": {},
                    "rrf_score": 0.0,
                }
            all_results[pid]["vector_scores"][vec_name] = point.score
            all_results[pid]["rrf_score"] += 1.0 / (60 + rank)

    sorted_results = sorted(all_results.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
    print(f"    [fusion] 融合结果: 去重后{len(all_results)}条, 取top{top_k}={len(sorted_results)}条, "
          f"总耗时{(time.time()-_fusion_t0)*1000:.0f}ms")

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
            "title": payload.get("title", ""),
            "summary": payload.get("summary", ""),
            "content": text,
            "page": payload.get("page", 0),
            "page_range": payload.get("page_range", []),
            "chunk_role": payload.get("chunk_role", payload.get("element_type", "")),
            "chunk_method": payload.get("chunk_method", ""),
            "chunk_index": payload.get("chunk_index", 0),
        })
    return results


def search_keyword_hybrid(client, coll_info, query, keywords, top_k,
                          method=None, role=None, source=None) -> List[Dict]:
    """策略3: 关键词+向量混合检索"""
    candidates = search_single_vector(client, coll_info, query, top_k * 3, "text_vec", method, role, source)

    for r in candidates:
        text = r.get("text", "").lower()
        title = r.get("title", "").lower()
        summary = r.get("summary", "").lower()
        kw_score = 0.0
        matched = []
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in text:
                kw_score += 2.0
                matched.append(kw)
            if kw_lower in title:
                kw_score += 3.0
                if kw not in matched:
                    matched.append(kw)
            if kw_lower in summary:
                kw_score += 1.5
                if kw not in matched:
                    matched.append(kw)
        r["keyword_score"] = round(kw_score, 4)
        r["matched_keywords"] = matched
        max_kw_score = len(keywords) * 3.0 + 1
        r["hybrid_score"] = round(0.6 * r["score"] + 0.4 * (kw_score / max(max_kw_score, 1)), 6)

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    for i, r in enumerate(candidates[:top_k]):
        r["rank"] = i + 1
    return candidates[:top_k]


def _deduplicate(results: List[Dict]) -> List[Dict]:
    """去重：按内容前100字符判断重复"""
    seen = set()
    unique = []
    for r in results:
        key = (r.get("content", "") or r.get("text", ""))[:100]
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ===================== 【关键词匹配分析】 =====================

def analyze_keyword_match(results: List[Dict], keywords: List[str]) -> Dict:
    """分析检索结果的关键词命中情况"""
    if not keywords:
        return {"total_hits": 0, "total_results": len(results), "hit_rate": 0, "keyword_stats": {}}
    total_hits = 0
    keyword_hit_count = defaultdict(int)
    for r in results:
        text = (r.get("content", "") or r.get("text", "")).lower()
        title = r.get("title", "").lower()
        summary = r.get("summary", "").lower()
        matched = []
        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in text or kw_lower in title or kw_lower in summary:
                matched.append(kw)
                keyword_hit_count[kw] += 1
        r["matched_keywords"] = matched
        if matched:
            total_hits += 1
    return {
        "total_hits": total_hits,
        "total_results": len(results),
        "hit_rate": round(total_hits / max(len(results), 1) * 100, 1),
        "keyword_stats": dict(keyword_hit_count),
    }


# ===================== 【结果输出】 =====================

def print_result_detail(results: List[Dict], strategy_label: str, keywords: List[str]):
    """详细输出检索结果"""
    kw_analysis = analyze_keyword_match(results, keywords)

    print(f"    策略: {strategy_label}")
    if keywords:
        print(f"    关键词命中率: {kw_analysis['total_hits']}/{kw_analysis['total_results']} ({kw_analysis['hit_rate']}%)")
        if kw_analysis["keyword_stats"]:
            kw_detail = ", ".join(f"{k}:{v}" for k, v in kw_analysis["keyword_stats"].items())
            print(f"    关键词统计: {kw_detail}")
    print(f"    {'─' * 70}")

    for r in results:
        rank = r.get("rank", 0)
        score_str = f"{r['score']:.6f}"
        extra_score = ""
        if "hybrid_score" in r:
            extra_score = f" 混合={r['hybrid_score']:.4f}"
        if r.get("strategy") == "fusion":
            extra_score += f" RRF={r['score']:.6f} 均分={r.get('avg_vector_score', 0):.4f}"

        # 构建标签
        tags = []
        if r.get("chunk_method"):
            tags.append(r["chunk_method"])
        if r.get("chunk_role"):
            tags.append(r["chunk_role"])
        tag_str = "/".join(tags) if tags else ""

        print(f"\n    Top{rank:2d} | 分数: {score_str}{extra_score}  [{tag_str}]")
        print(f"           文件: {r.get('source_file', '未知')}")
        if r.get("title"):
            print(f"           标题: {r['title'][:80]}")
        if r.get("page_range") and any(p is not None for p in r["page_range"]):
            print(f"           页码: {r['page_range']}")
        elif r.get("page"):
            print(f"           页码: p{r['page']}")
        if r.get("summary"):
            summary_preview = r['summary'][:150].replace("\n", " ")
            print(f"           摘要: {summary_preview}...")

        # 内容预览
        text = r.get("text", "").replace("\n", " ").strip()
        if len(text) > 300:
            text = text[:300] + "..."
        print(f"           内容: {text}")

        matched_kw = r.get("matched_keywords", [])
        kw_str = ", ".join(matched_kw) if matched_kw else "无"
        print(f"           命中关键词: {kw_str}")

        if r.get("vector_scores"):
            vec_detail = " | ".join(f"{k}:{v:.4f}" for k, v in r["vector_scores"].items())
            print(f"           向量分数: {vec_detail}")
        print("")


# ===================== 【核心检索调度】 =====================

def execute_query(client, coll_info, original_query, strategy=None, use_llm=None,
                  method=None, role=None, source=None, extra_keywords=None) -> List[Dict]:
    """对单条查询执行检索，返回结果列表"""
    _eq_t0 = time.time()
    if strategy is None:
        strategy = CFG["strategy"]
    if use_llm is None:
        use_llm = CFG["use_llm"]
    top_k = CFG["top_k"]
    named_vectors = coll_info.get("named_vectors", [])
    has_named = len(named_vectors) > 0

    print(f"\n  原始查询: {original_query}")
    print(f"  [execute_query] strategy={strategy}, use_llm={use_llm}, top_k={top_k}, "
          f"has_named={has_named}, named_vectors={named_vectors}")

    # LLM 查询重写
    _t_llm0 = time.time()
    queries = [original_query]
    if use_llm:
        rewrites = llm_rewrite_query(original_query)
        if len(rewrites) > 1:
            queries = rewrites
            print(f"  LLM 重写 ({len(rewrites)} 条):")
            for i, rw in enumerate(rewrites, 1):
                print(f"    {i}. {rw}")
        else:
            print(f"  LLM 重写: 无有效改写，使用原始查询")
    _t_llm = time.time() - _t_llm0
    print(f"  [execute_query] LLM重写耗时: {_t_llm*1000:.0f}ms, 查询数: {len(queries)}")

    # 提取关键词
    _t_kw0 = time.time()
    kw_method = CFG.get("kw_method", "jieba")
    keywords = extract_keywords(original_query, method=kw_method)
    if extra_keywords:
        keywords = list(set(keywords + extra_keywords))
    _t_kw = time.time() - _t_kw0
    print(f"  提取关键词: {keywords}  (耗时{_t_kw*1000:.0f}ms, method={kw_method})")

    # 执行检索
    _t_search0 = time.time()
    all_results = []

    if strategy == "single":
        vec_name = "text_vec" if has_named else "text_vec"
        for q in queries:
            results = search_single_vector(client, coll_info, q, top_k, vec_name, method, role, source)
            all_results.extend(results)
        all_results = _deduplicate(all_results)

    elif strategy == "multi" and has_named:
        for vec_name in named_vectors[:5]:
            for q in queries[:1]:
                results = search_single_vector(client, coll_info, q, top_k, vec_name, method, role, source)
                print(f"    [{vec_name}] Top3: {', '.join(r['source_file'][:30] for r in results[:3])}")
        all_results = search_single_vector(client, coll_info, original_query, top_k, "text_vec", method, role, source)

    elif strategy == "fusion" and has_named:
        for q in queries:
            results = search_multi_strategy_fusion(client, coll_info, q, top_k, method, role, source)
            all_results.extend(results)
        all_results = _deduplicate(all_results)

    elif strategy == "hybrid":
        all_results = search_keyword_hybrid(client, coll_info, original_query, keywords, top_k, method, role, source)

    else:
        # 无命名向量时 fusion/multi 退化为 single
        for q in queries:
            results = search_single_vector(client, coll_info, q, top_k, "text_vec", method, role, source)
            all_results.extend(results)
        all_results = _deduplicate(all_results)

    _t_search = time.time() - _t_search0

    # 去重并截取
    all_results = _deduplicate(all_results)[:top_k]
    for i, r in enumerate(all_results):
        r["rank"] = i + 1

    _t_total = time.time() - _eq_t0
    print(f"  检索耗时: {_t_search*1000:.0f}ms (LLM重写{_t_llm*1000:.0f}ms + 关键词{_t_kw*1000:.0f}ms + "
          f"搜索{_t_search*1000:.0f}ms) | 返回 {len(all_results)} 条 | 总耗时{_t_total*1000:.0f}ms")
    print(f"  {'─' * 70}")

    # 输出详细结果
    strategy_label = STRATEGIES.get(strategy, strategy)
    print_result_detail(all_results, strategy_label, keywords)
    return all_results


# ===================== 【交互界面】 =====================
def print_header():
    print()
    print("=" * 72)
    print("       增强版向量库检索系统 - Qdrant Interactive Search")
    print("=" * 72)


def print_collections(collections):
    print("\n  可用 Collection:")
    print("  " + "-" * 66)
    for i, c in enumerate(collections, 1):
        label = c["qdrant_path"]
        nv = f"  命名向量: {', '.join(c['named_vectors'])}" if c.get("named_vectors") else ""
        print(f"  [{i}] {c['name']}")
        print(f"      数据点: {c['points_count']}  |  维度: {c['dimension']}  |  存储: {label}{nv}")
    print()


def print_help():
    print("""
  命令说明:
    直接输入问题          执行检索（LLM重写 + 多策略）
    /col <编号>           切换 Collection
    /strategy <名称>      切换检索策略: single / multi / fusion / hybrid
    /topk <数字>          设置返回条数 (默认10)
    /llm on|off           开关 LLM 查询重写
    /kwmethod <名称>      切换关键词提取: jieba / llm / combine
    /method <名称>        过滤分块方法: design / hierarchy / semantic
    /role <名称>          过滤块角色: parent / child / search / chunk
    /source <关键词>      过滤来源文件 (模糊匹配)
    /clear                清除所有过滤条件
    /status               显示当前配置
    /help                 显示帮助
    quit / exit           退出
""")


def print_status(coll_info, strategy, use_llm, top_k, kw_method, method, role, source_filter):
    print(f"\n  当前配置:")
    print(f"    Collection   : {coll_info['name']} ({coll_info['points_count']} 条)")
    print(f"    检索策略     : {STRATEGIES.get(strategy, strategy)}")
    print(f"    LLM 重写     : {'启用' if use_llm else '禁用'}")
    print(f"    关键词提取   : {KW_METHODS.get(kw_method, kw_method)}")
    print(f"    Top-K        : {top_k}")
    if method:
        print(f"    方法过滤   : {method}")
    if role:
        print(f"    角色过滤   : {role}")
    if source_filter:
        print(f"    来源过滤   : {source_filter}")
    if not any([method, role, source_filter]):
        print(f"    过滤条件     : 无")
    nv = coll_info.get("named_vectors", [])
    if nv:
        print(f"    命名向量   : {', '.join(nv)}")
    print()


def fuzzy_match_sources(client, collection_name, keyword):
    """列出包含关键词的来源文件供用户选择"""
    all_sources = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=1000,
            with_payload=True,
            offset=offset,
        )
        for pt in points:
            sf = (pt.payload or {}).get("source_file", "")
            if sf:
                all_sources.add(sf)
        if offset is None:
            break
    matched = [s for s in sorted(all_sources) if keyword.lower() in s.lower()]
    return matched


def interactive_loop(collections):
    current_idx = 0
    strategy = CFG["strategy"]
    use_llm = CFG["use_llm"]
    top_k = CFG["top_k"]
    method_filter = None
    role_filter = None
    source_filter = None

    client = None

    def switch_collection(idx):
        nonlocal client, current_idx, method_filter, role_filter, source_filter
        if idx < 1 or idx > len(collections):
            print(f"  无效编号，请输入 1-{len(collections)}")
            return
        current_idx = idx - 1
        c = collections[current_idx]
        if client:
            client.close()
        client = get_client_for_collection(c)
        if not c["has_filters"]:
            method_filter = None
            role_filter = None
        source_filter = None
        print(f"  已切换到: {c['name']} ({c['points_count']} 条)")

    switch_collection(1)
    print_help()
    kw_method = CFG.get("kw_method", "jieba")
    print_status(collections[current_idx], strategy, use_llm, top_k, kw_method, method_filter, role_filter, source_filter)

    while True:
        try:
            prompt_label = f"[{strategy}]"
            query = input(f"\n\033[36m  {prompt_label} 查询> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  再见!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q", "exit()"):
            print("  再见!")
            break

        if query.startswith("/"):
            parts = query.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/help":
                print_help()

            elif cmd == "/col":
                if not arg:
                    print_collections(collections)
                else:
                    try:
                        switch_collection(int(arg))
                    except ValueError:
                        print("  用法: /col <编号>")

            elif cmd == "/strategy":
                if arg in STRATEGIES:
                    strategy = arg
                    print(f"  检索策略: {STRATEGIES[strategy]}")
                else:
                    print(f"  可选策略: {', '.join(STRATEGIES.keys())}")

            elif cmd == "/topk":
                try:
                    top_k = max(1, min(50, int(arg)))
                    CFG["top_k"] = top_k
                    print(f"  Top-K 已设为 {top_k}")
                except ValueError:
                    print("  用法: /topk <数字> (1-50)")

            elif cmd == "/llm":
                if arg.lower() == "on":
                    use_llm = True
                    CFG["use_llm"] = True
                    print("  LLM 重写: 启用")
                elif arg.lower() == "off":
                    use_llm = False
                    CFG["use_llm"] = False
                    print("  LLM 重写: 禁用")
                else:
                    print("  用法: /llm on|off")

            elif cmd == "/kwmethod":
                if arg.lower() in KW_METHODS:
                    kw_method = arg.lower()
                    CFG["kw_method"] = kw_method
                    print(f"  关键词提取: {KW_METHODS[kw_method]}")
                else:
                    print(f"  可选方法: {', '.join(KW_METHODS.keys())}")
                coll = collections[current_idx]
                if not coll["has_filters"]:
                    print(f"  当前 Collection ({coll['name']}) 不支持方法过滤")
                    continue
                valid = ("design", "hierarchy", "semantic")
                if arg.lower() in valid:
                    method_filter = arg.lower()
                    print(f"  方法过滤: {method_filter}")
                elif not arg:
                    method_filter = None
                    print("  方法过滤已清除")
                else:
                    print(f"  无效方法，可选: {', '.join(valid)}，或留空清除")

            elif cmd == "/role":
                coll = collections[current_idx]
                if not coll["has_filters"]:
                    print(f"  当前 Collection ({coll['name']}) 不支持角色过滤")
                    continue
                valid = ("parent", "child", "search", "chunk")
                if arg.lower() in valid:
                    role_filter = arg.lower()
                    print(f"  角色过滤: {role_filter}")
                elif not arg:
                    role_filter = None
                    print("  角色过滤已清除")
                else:
                    print(f"  无效角色，可选: {', '.join(valid)}，或留空清除")

            elif cmd == "/source":
                if not arg:
                    source_filter = None
                    print("  来源过滤已清除")
                else:
                    matched = fuzzy_match_sources(client, collections[current_idx]["name"], arg)
                    if not matched:
                        print(f"  未找到包含 '{arg}' 的来源文件")
                    elif len(matched) == 1:
                        source_filter = matched[0]
                        print(f"  来源过滤: {source_filter}")
                    else:
                        print(f"  找到 {len(matched)} 个匹配文件，请选择:")
                        for j, s in enumerate(matched, 1):
                            print(f"    [{j}] {s}")
                        try:
                            choice = input("  选择编号 (0=取消): ").strip()
                            c_idx = int(choice)
                            if c_idx > 0 and c_idx <= len(matched):
                                source_filter = matched[c_idx - 1]
                                print(f"  来源过滤: {source_filter}")
                            else:
                                print("  已取消")
                        except (ValueError, EOFError, KeyboardInterrupt):
                            print("  已取消")

            elif cmd == "/clear":
                method_filter = None
                role_filter = None
                source_filter = None
                print("  所有过滤条件已清除")

            elif cmd == "/status":
                print_status(collections[current_idx], strategy, use_llm, top_k, kw_method, method_filter, role_filter, source_filter)

            else:
                print(f"  未知命令: {cmd}，输入 /help 查看帮助")

            continue

        # 执行检索
        coll = collections[current_idx]
        print(f"  检索中...", end="", flush=True)

        try:
            results = execute_query(
                client, coll, query,
                strategy=strategy,
                use_llm=use_llm,
                method=method_filter,
                role=role_filter,
                source=source_filter,
            )
            print("\n  " + "-" * 60)
            if results:
                scores = [r["score"] for r in results]
                print(f"  分数分布: 最高={max(scores):.4f}  最低={min(scores):.4f}  平均={sum(scores)/len(scores):.4f}")
            print("  " + "-" * 60)
        except Exception as e:
            print(f"\r  检索失败: {e}")

    if client:
        client.close()


# ===================== 【主入口】 =====================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="增强版向量库检索系统")
    parser.add_argument("--strategy", type=str, default="fusion",
                        choices=["single", "multi", "fusion", "hybrid"],
                        help="检索策略: single / multi / fusion / hybrid (默认 fusion)")
    parser.add_argument("--no-llm-rewrite", action="store_true",
                        help="禁用 LLM 查询重写")
    parser.add_argument("--kw-method", type=str, default="jieba",
                        choices=["jieba", "llm", "combine"],
                        help="关键词提取方法: jieba / llm / combine (默认 jieba)")
    parser.add_argument("--top-k", type=int, default=10,
                        help="返回结果数量 (默认10)")
    args = parser.parse_args()

    CFG["top_k"] = args.top_k
    CFG["strategy"] = args.strategy
    CFG["use_llm"] = not args.no_llm_rewrite
    CFG["kw_method"] = args.kw_method

    print_header()
    print("  正在扫描向量库...")

    collections = discover_collections()
    if not collections:
        print("  未找到任何 Collection，请先构建索引。")
        print(f"  预期本地路径: {QDRANT_DIRS}")
        print(f"  预期服务端: {QDRANT_HOST}:{QDRANT_PORT}")
        return

    print(f"  发现 {len(collections)} 个 Collection:")
    for c in collections:
        label = c["qdrant_path"]
        nv = f" (命名向量: {', '.join(c['named_vectors'])})" if c.get("named_vectors") else ""
        print(f"    - {c['name']} ({c['points_count']} 条, {c['dimension']}维) [{label}]{nv}")

    print(f"\n  检索策略: {STRATEGIES.get(CFG['strategy'], CFG['strategy'])}")
    print(f"  LLM 重写: {'启用' if CFG['use_llm'] else '禁用'}")
    print(f"  关键词提取: {KW_METHODS.get(CFG['kw_method'], CFG['kw_method'])}")
    print(f"  Top-K: {CFG['top_k']}")

    # 预热：提前加载模型和 jieba，避免首次查询卡顿
    prewarm()

    interactive_loop(collections)


if __name__ == "__main__":
    main()
