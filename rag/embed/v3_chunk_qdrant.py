"""
v2_chunk_qdrant.py - v2分块结果统一向量化入库

功能：
  读取 rag/case/gen/chunked/v2 目录下三种分块器输出的JSON文件
  (design_*, hierarchy_*, semantic_*)，统一格式后向量化存入 Qdrant。

  三种格式的差异：
    design_:     parents + sub_chunks + flat_search_chunks
    hierarchy_:  parents + children + flat_search_chunks
    semantic_:   chunks (扁平，无父子)

  统一 payload 结构：
    {
        "text":          用于向量化的检索文本,
        "chunk_role":    "parent" / "child" / "search" / "chunk",
        "chunk_method":  "design" / "hierarchy" / "semantic",
        "source_file":   原始文档文件名,
        "title":         块标题,
        "original_id":   原始JSON中的块ID,
        "parent_id":     父块ID（如有）,
        "page":          页码,
        "char_count":    字符数
    }

用法：
  python v2_chunk_qdrant.py build              # 构建索引
  python v2_chunk_qdrant.py search             # 交互检索
  python v2_chunk_qdrant.py stats              # 查看索引统计
"""

import json
import os
import sys
import time
import uuid
from typing import List, Dict, Any, Optional

# 保证能导入项目模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

# ===================== 【配置】 =====================
# v2 分块结果目录
V2_DIR = os.path.join(os.path.dirname(__file__), "..", "case", "gen", "chunked", "v2")

# Qdrant 服务地址
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
COLLECTION_NAME = "v2_chunks"
TOP_K = 5

# Embedding 配置（默认本地模型）
EMB_METHOD = os.environ.get("EMB_METHOD", "local")
EMB_MODEL_NAME = os.environ.get("EMB_MODEL_NAME", "BAAI/bge-small-zh-v1.5")

# ===================== 【Embedding】 =====================
_local_emb_model = None
_local_emb_dim = None


def _get_local_embeddings(texts: List[str]) -> List[List[float]]:
    """使用本地 sentence-transformers 模型批量向量化"""
    global _local_emb_model, _local_emb_dim
    if _local_emb_model is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import SentenceTransformer
        print(f"  加载本地 Embedding 模型: {EMB_MODEL_NAME} ...")
        t0 = time.time()
        _local_emb_model = SentenceTransformer(EMB_MODEL_NAME)
        _local_emb_dim = _local_emb_model.get_sentence_embedding_dimension()
        t1 = time.time()
        print(f"  模型加载完成，维度={_local_emb_dim}，耗时 {t1 - t0:.1f}s")
    embeddings = _local_emb_model.encode(
        texts, show_progress_bar=True, normalize_embeddings=True
    )
    return embeddings.tolist()


def get_emb_dim() -> int:
    global _local_emb_dim
    if _local_emb_dim is None:
        _get_local_embeddings(["dim probe"])
    return _local_emb_dim


# ===================== 【JSON 解析 - 三种格式统一提取】 =====================

def _get_page(chunk: Dict) -> int:
    """统一提取页码"""
    if "page" in chunk:
        return chunk["page"]
    if "page_range" in chunk:
        return chunk["page_range"][0] if chunk["page_range"] else 0
    if "start_page" in chunk:
        return chunk["start_page"]
    return 0


def _get_text_for_vectorize(chunk: Dict, role: str) -> str:
    """
    获取用于向量化的文本。
    - search 块：直接使用 content（已包含标题前缀）
    - parent 块：使用 full_content（design）或 content
    - child 块：使用 content
    - chunk（semantic）：使用 content
    """
    if role == "parent":
        # design 格式 parent 有 full_content；hierarchy 只有 content
        return chunk.get("full_content", "") or chunk.get("content", "")
    return chunk.get("content", "")


def _build_payload(
        chunk: Dict,
        role: str,
        method: str,
        source_file: str,
) -> Dict[str, Any]:
    """构建统一 payload"""
    text = _get_text_for_vectorize(chunk, role)
    return {
        "text": text,
        "chunk_role": role,           # parent / child / search / chunk
        "chunk_method": method,       # design / hierarchy / semantic
        "source_file": source_file,   # 原始文档名
        "title": chunk.get("title", ""),
        "original_id": chunk.get("id", ""),
        "parent_id": chunk.get("parent_id", ""),
        "page": _get_page(chunk),
        "char_count": chunk.get("char_count", len(text)),
    }


def parse_design_json(data: Dict, source_file: str) -> List[Dict[str, Any]]:
    """解析 design_chunker 输出: parents + sub_chunks + flat_search_chunks"""
    records = []

    # 1. parents
    for p in data.get("parents", []):
        records.append(_build_payload(p, "parent", "design", source_file))

    # 2. sub_chunks
    for s in data.get("sub_chunks", []):
        records.append(_build_payload(s, "child", "design", source_file))

    # 3. flat_search_chunks (检索专用块)
    for f in data.get("flat_search_chunks", []):
        records.append(_build_payload(f, "search", "design", source_file))

    return records


def parse_hierarchy_json(data: Dict, source_file: str) -> List[Dict[str, Any]]:
    """解析 hierarchy_chunker 输出: parents + children + flat_search_chunks"""
    records = []

    # 1. parents
    for p in data.get("parents", []):
        records.append(_build_payload(p, "parent", "hierarchy", source_file))

    # 2. children
    for c in data.get("children", []):
        records.append(_build_payload(c, "child", "hierarchy", source_file))

    # 3. flat_search_chunks
    for f in data.get("flat_search_chunks", []):
        records.append(_build_payload(f, "search", "hierarchy", source_file))

    return records


def parse_semantic_json(data: Dict, source_file: str) -> List[Dict[str, Any]]:
    """解析 semantic_chunker 输出: chunks (扁平结构)"""
    records = []

    for c in data.get("chunks", []):
        records.append(_build_payload(c, "chunk", "semantic", source_file))

    return records


def detect_and_parse(file_path: str) -> List[Dict[str, Any]]:
    """根据文件名前缀自动检测格式并解析"""
    file_name = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 从 JSON 中提取原始源文件名
    source_file = data.get("source_file", file_name)

    if file_name.startswith("design_"):
        return parse_design_json(data, source_file)
    elif file_name.startswith("hierarchy_"):
        return parse_hierarchy_json(data, source_file)
    elif file_name.startswith("semantic_"):
        return parse_semantic_json(data, source_file)
    else:
        print(f"  [WARN] 无法识别文件前缀: {file_name}，跳过")
        return []


# ===================== 【加载所有文件】 =====================

def load_all_chunks(v2_dir: str = V2_DIR) -> List[Dict[str, Any]]:
    """加载 v2 目录下所有分块 JSON"""
    all_records = []

    if not os.path.isdir(v2_dir):
        print(f"  v2目录不存在: {v2_dir}")
        return all_records

    json_files = sorted([
        f for f in os.listdir(v2_dir)
        if f.endswith(".json") and (
                f.startswith("design_") or
                f.startswith("hierarchy_") or
                f.startswith("semantic_")
        )
    ])

    print(f"  发现 {len(json_files)} 个JSON文件")

    for jf in json_files:
        file_path = os.path.join(v2_dir, jf)
        try:
            records = detect_and_parse(file_path)
            print(f"    {jf}: {len(records)} 条记录")
            all_records.extend(records)
        except Exception as e:
            print(f"    {jf}: 解析失败 - {e}")

    print(f"\n  总计提取 {len(all_records)} 条记录")
    return all_records


# ===================== 【Qdrant 索引构建】 =====================

def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def build_index(v2_dir: str = V2_DIR):
    """构建统一向量索引"""
    print("\n" + "=" * 60)
    print("  开始构建 v2 分块统一向量索引")
    print("=" * 60)

    # 1. 加载所有块
    records = load_all_chunks(v2_dir)
    if not records:
        print("  无记录可索引")
        return

    # 过滤掉空文本
    records = [r for r in records if r["text"].strip()]
    print(f"  有效记录（非空文本）: {len(records)} 条")

    # 2. 批量向量化
    texts = [r["text"] for r in records]
    print(f"\n  批量向量化（{len(texts)} 条，方法: local {EMB_MODEL_NAME}）...")
    t0 = time.time()
    vectors = _get_local_embeddings(texts)
    t1 = time.time()
    print(f"  向量化完成，耗时 {t1 - t0:.1f}s")

    vector_dim = len(vectors[0])

    # 3. 写入 Qdrant
    client = get_qdrant_client()

    # 检查并删除旧 collection
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        print(f"  Collection '{COLLECTION_NAME}' 已存在，将重建...")
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
    )
    print(f"  Collection '{COLLECTION_NAME}' 已创建 (维度={vector_dim}, 距离=余弦)")

    # 构建 Points
    points = []
    for i, (rec, vec) in enumerate(zip(records, vectors)):
        point_id = str(uuid.uuid4())
        points.append(PointStruct(
            id=point_id,
            vector=vec,
            payload={
                "text": rec["text"],
                "chunk_role": rec["chunk_role"],
                "chunk_method": rec["chunk_method"],
                "source_file": rec["source_file"],
                "title": rec["title"],
                "original_id": rec["original_id"],
                "parent_id": rec["parent_id"],
                "page": rec["page"],
                "char_count": rec["char_count"],
            },
        ))

    # 批量写入
    batch_size = 100
    for batch_start in range(0, len(points), batch_size):
        batch = points[batch_start:batch_start + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        print(f"    写入 {batch_start + len(batch)}/{len(points)} 条")

    print(f"\n  索引构建完成:")
    print(f"    总记录数: {len(records)}")
    print(f"    向量维度: {vector_dim}")
    print(f"    Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    print(f"    Collection: {COLLECTION_NAME}")

    # 打印统计
    _print_stats(records)


def _print_stats(records: List[Dict]):
    """打印分块统计"""
    from collections import Counter

    method_counts = Counter(r["chunk_method"] for r in records)
    role_counts = Counter(r["chunk_role"] for r in records)

    print(f"\n  按分块方法统计:")
    for method, cnt in sorted(method_counts.items()):
        print(f"    {method}: {cnt} 条")

    print(f"\n  按块角色统计:")
    for role, cnt in sorted(role_counts.items()):
        print(f"    {role}: {cnt} 条")

    source_files = set(r["source_file"] for r in records)
    print(f"\n  来源文档数: {len(source_files)} 个")


# ===================== 【检索】 =====================

def search_chunks(
        query: str,
        top_k: int = TOP_K,
        chunk_method: Optional[str] = None,
        chunk_role: Optional[str] = None,
        source_file: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    检索与 query 最相关的 top_k 个块

    Args:
        query: 查询文本
        top_k: 返回数量
        chunk_method: 限定分块方法 (design/hierarchy/semantic)
        chunk_role: 限定块角色 (parent/child/search/chunk)
        source_file: 限定来源文件
    """
    client = get_qdrant_client()

    # 构建过滤条件
    conditions = []
    if chunk_method:
        conditions.append(FieldCondition(key="chunk_method", match=MatchValue(value=chunk_method)))
    if chunk_role:
        conditions.append(FieldCondition(key="chunk_role", match=MatchValue(value=chunk_role)))
    if source_file:
        conditions.append(FieldCondition(key="source_file", match=MatchValue(value=source_file)))

    query_filter = Filter(must=conditions) if conditions else None

    # 向量化查询
    query_vector = _get_local_embeddings([query])[0]

    t0 = time.time()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
    )
    elapsed = (time.time() - t0) * 1000

    results = []
    for rank, point in enumerate(response.points, 1):
        p = point.payload
        results.append({
            "rank": rank,
            "score": round(point.score, 4),
            "text": p.get("text", "")[:200],
            "chunk_role": p.get("chunk_role", ""),
            "chunk_method": p.get("chunk_method", ""),
            "source_file": p.get("source_file", ""),
            "title": p.get("title", ""),
            "page": p.get("page", 0),
        })

    print(f"  检索完成，耗时 {elapsed:.0f}ms，命中 {len(results)} 条")
    return results


def show_stats():
    """显示索引统计信息"""
    client = get_qdrant_client()
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        print("  索引不存在，请先运行 build")
        return

    info = client.get_collection(COLLECTION_NAME)
    print(f"  Collection: {COLLECTION_NAME}")
    print(f"  向量维度: {info.config.params.vectors.size}")
    print(f"  总点数: {info.points_count}")

    # 统计各角色/方法数量
    all_records = []
    offset = None
    while True:
        results, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=["chunk_role", "chunk_method", "source_file"],
        )
        for r in results:
            all_records.append(r.payload)
        if offset is None:
            break

    _print_stats(all_records)


# ===================== 【入口】 =====================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法:")
        print("  python v2_chunk_qdrant.py build     # 构建索引")
        print("  python v2_chunk_qdrant.py search    # 交互检索")
        print("  python v2_chunk_qdrant.py stats     # 查看统计")
        sys.exit(0)

    cmd = sys.argv[1].lower()

    if cmd == "build":
        build_index()

    elif cmd == "search":
        client = get_qdrant_client()
        collections = [c.name for c in client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            print("  索引不存在，请先运行: python v2_chunk_qdrant.py build")
            sys.exit(1)

        print("=" * 60)
        print("  v2 分块统一检索")
        print("  可选过滤: --method design|hierarchy|semantic")
        print("            --role parent|child|search|chunk")
        print("  输入 quit 退出")
        print("=" * 60)

        # 解析过滤参数
        filter_method = None
        filter_role = None
        if "--method" in sys.argv:
            idx = sys.argv.index("--method")
            if idx + 1 < len(sys.argv):
                filter_method = sys.argv[idx + 1]
        if "--role" in sys.argv:
            idx = sys.argv.index("--role")
            if idx + 1 < len(sys.argv):
                filter_role = sys.argv[idx + 1]

        while True:
            try:
                query = input("\n  查询: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not query or query.lower() in ("quit", "exit", "q"):
                break

            results = search_chunks(
                query, top_k=TOP_K,
                chunk_method=filter_method,
                chunk_role=filter_role,
            )

            if not results:
                print("    未找到相关块")
                continue

            print(f"\n  Top {len(results)} 结果:")
            print("  " + "-" * 60)
            for r in results:
                text_preview = r["text"][:120].replace("\n", " ")
                if len(r["text"]) > 120:
                    text_preview += "..."
                print(f"  [{r['rank']}] score={r['score']:.4f} | "
                      f"{r['chunk_method']}/{r['chunk_role']} | "
                      f"p{r['page']} | {r['source_file']}")
                print(f"      {text_preview}")

    elif cmd == "stats":
        show_stats()

    else:
        print(f"  未知命令: {cmd}")
        print("  可用命令: build, search, stats")
