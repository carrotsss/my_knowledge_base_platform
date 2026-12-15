"""
v2_chunk_qdrant.py - 简单版：v2分块JSON -> Qdrant向量库

读取 v2 目录下 design_/hierarchy_/semantic_ 三种JSON，
统一提取文本块，向量化后存入 Qdrant。

用法：
  python v2_chunk_qdrant.py build    # 构建索引
  python v2_chunk_qdrant.py search   # 交互检索
  python v2_chunk_qdrant.py stats    # 统计
"""

import json, os, sys, time, uuid
from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).parent
V2_DIR = BASE_DIR.parent / "case" / "gen" / "chunked" / "v2"
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
COLLECTION = "v2_chunks"
EMB_MODEL = "BAAI/bge-small-zh-v1.5"

# ============ Embedding ============
_emb_model = None
_emb_dim = None

def load_model():
    global _emb_model, _emb_dim
    if _emb_model:
        return
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from sentence_transformers import SentenceTransformer
    print(f"  加载模型: {EMB_MODEL} ...")
    _emb_model = SentenceTransformer(EMB_MODEL)
    _emb_dim = _emb_model.get_sentence_embedding_dimension()
    print(f"  模型就绪, 维度={_emb_dim}")

def encode(texts):
    load_model()
    return _emb_model.encode(texts, show_progress_bar=True, normalize_embeddings=True).tolist()

# ============ 提取文本块 ============

def extract_chunks(filepath):
    """从JSON文件提取所有文本块, 返回 list of dict"""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    fname = filepath.name
    source = data.get("source_file", fname)
    chunks = []

    if fname.startswith("design_"):
        # parents
        for p in data.get("parents", []):
            text = p.get("full_content") or p.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "parent", "design", source, p, fname))
        # sub_chunks
        for s in data.get("sub_chunks", []):
            text = s.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "child", "design", source, s, fname))
        # flat_search_chunks
        for s in data.get("flat_search_chunks", []):
            text = s.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "search", "design", source, s, fname))

    elif fname.startswith("hierarchy_"):
        for p in data.get("parents", []):
            text = p.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "parent", "hierarchy", source, p, fname))
        for c in data.get("children", []):
            text = c.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "child", "hierarchy", source, c, fname))
        for s in data.get("flat_search_chunks", []):
            text = s.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "search", "hierarchy", source, s, fname))

    elif fname.startswith("semantic_"):
        for c in data.get("chunks", []):
            text = c.get("content", "")
            if text.strip():
                chunks.append(make_record(text, "chunk", "semantic", source, c, fname))

    return chunks


def make_record(text, role, method, source_file, raw, json_filename):
    """构建一条记录"""
    # 页码
    page = raw.get("page", 0)
    if page == 0 and "page_range" in raw:
        pr = raw["page_range"]
        page = pr[0] if pr else 0
    if page == 0 and "start_page" in raw:
        page = raw["start_page"]

    return {
        "text": text,
        "chunk_role": role,          # parent / child / search / chunk
        "chunk_method": method,      # design / hierarchy / semantic
        "source_file": source_file,  # 原始文档名
        "json_file": json_filename,  # 来源JSON文件名
        "title": raw.get("title", ""),
        "original_id": raw.get("id", ""),
        "parent_id": raw.get("parent_id", ""),
        "page": page,
        "char_count": raw.get("char_count", len(text)),
    }

# ============ 加载全部 ============

def load_all():
    all_chunks = []
    files = sorted([f for f in V2_DIR.iterdir()
                    if f.suffix == ".json" and f.name.startswith(("design_", "hierarchy_", "semantic_"))])
    print(f"  找到 {len(files)} 个JSON文件")

    for fp in files:
        try:
            chunks = extract_chunks(fp)
            print(f"    {fp.name}: {len(chunks)} 条")
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"    {fp.name}: 失败 - {e}")

    print(f"\n  总计: {len(all_chunks)} 条")
    return all_chunks

# ============ Qdrant ============

def get_client():
    from qdrant_client import QdrantClient
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def build():
    print("\n" + "=" * 50)
    print("  构建 v2 向量索引")
    print("=" * 50)

    chunks = load_all()
    if not chunks:
        print("  无数据")
        return

    # 向量化
    texts = [c["text"] for c in chunks]
    print(f"\n  向量化 {len(texts)} 条 ...")
    t0 = time.time()
    vectors = encode(texts)
    print(f"  向量化完成, 耗时 {time.time()-t0:.1f}s")

    # 写入Qdrant
    from qdrant_client.models import Distance, VectorParams, PointStruct

    client = get_client()
    # 删除旧collection
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION in names:
        client.delete_collection(COLLECTION)

    dim = len(vectors[0])
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = []
    for rec, vec in zip(chunks, vectors):
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={k: v for k, v in rec.items()},
        ))

    # 批量写入
    for i in range(0, len(points), 100):
        batch = points[i:i+100]
        client.upsert(collection_name=COLLECTION, points=batch)
        print(f"    写入 {min(i+100, len(points))}/{len(points)}")

    print(f"\n  索引构建完成!")
    print(f"    总记录: {len(chunks)}")
    print(f"    维度: {dim}")
    print(f"    Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")

    # 统计
    from collections import Counter
    by_method = Counter(c["chunk_method"] for c in chunks)
    by_role = Counter(c["chunk_role"] for c in chunks)
    print(f"\n  按方法: {dict(by_method)}")
    print(f"  按角色: {dict(by_role)}")
    print(f"  来源文档: {len(set(c['source_file'] for c in chunks))} 个")


def search(query, top_k=5, method=None, role=None):
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_client()
    conditions = []
    if method:
        conditions.append(FieldCondition(key="chunk_method", match=MatchValue(value=method)))
    if role:
        conditions.append(FieldCondition(key="chunk_role", match=MatchValue(value=role)))
    qf = Filter(must=conditions) if conditions else None

    vec = encode([query])[0]
    t0 = time.time()
    resp = client.query_points(
        collection_name=COLLECTION, query=vec,
        query_filter=qf, limit=top_k,
    )
    ms = (time.time() - t0) * 1000

    results = []
    for i, pt in enumerate(resp.points, 1):
        p = pt.payload
        results.append({
            "rank": i, "score": round(pt.score, 4),
            "text": p["text"][:200],
            "role": p["chunk_role"], "method": p["chunk_method"],
            "source": p["source_file"], "page": p["page"],
        })
    print(f"  检索完成, {ms:.0f}ms, {len(results)} 条")
    return results


def stats():
    client = get_client()
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION not in names:
        print("  索引不存在, 先运行 build")
        return
    info = client.get_collection(COLLECTION)
    print(f"  Collection: {COLLECTION}")
    print(f"  维度: {info.config.params.vectors.size}")
    print(f"  总点数: {info.points_count}")


def interactive_search():
    client = get_client()
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION not in names:
        print("  索引不存在, 先运行 build")
        return

    print("=" * 50)
    print("  v2 分块检索")
    print("  过滤: --method design|hierarchy|semantic")
    print("        --role parent|child|search|chunk")
    print("  输入 quit 退出")
    print("=" * 50)

    fm = None; fr = None
    if "--method" in sys.argv:
        idx = sys.argv.index("--method")
        if idx + 1 < len(sys.argv): fm = sys.argv[idx + 1]
    if "--role" in sys.argv:
        idx = sys.argv.index("--role")
        if idx + 1 < len(sys.argv): fr = sys.argv[idx + 1]

    while True:
        try:
            q = input("\n  查询: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break

        results = search(q, method=fm, role=fr)
        if not results:
            print("    无结果")
            continue
        for r in results:
            preview = r["text"][:100].replace("\n", " ")
            print(f"  [{r['rank']}] {r['score']:.4f} | {r['method']}/{r['role']} | p{r['page']} | {r['source']}")
            print(f"      {preview}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python v2_chunk_qdrant.py [build|search|stats]")
        sys.exit(0)

    cmd = sys.argv[1].lower()
    if cmd == "build":
        build()
    elif cmd == "search":
        interactive_search()
    elif cmd == "stats":
        stats()
    else:
        print(f"未知命令: {cmd}")
