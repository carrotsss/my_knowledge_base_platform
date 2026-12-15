"""
deepdoc_semantic_qdrant.py - deepdoc语义块多向量索引构建

功能：
  1. 读取 rag/case/gen/chunked/deepdoc_semantic 目录下所有JSON文件
  2. 对每个chunk生成7个命名向量：
     - file_name_vec: 文档名称向量 (512维)
     - summary_vec:   摘要向量 (512维)
     - title_vec:     标题向量 (512维)
     - content_vec:   正文内容向量 (512维)
     - qa_vec:        QA对向量 (512维)
     - text_vec:      通用语义向量 (512维, 全部拼接)
     - table_vec:     表格/结构化内容向量 (512维, 全部拼接)
  3. 文档完整内容（除qa对以外）存入payload
  4. 索引到Qdrant向量库（命名向量模式），存储在localhost:6333

用法：
  D:\\Python\\Python312\\python.exe deepdoc_semantic_qdrant.py build    # 构建索引
  D:\\Python\\Python312\\python.exe deepdoc_semantic_qdrant.py stats    # 统计信息
  D:\\Python\\Python312\\python.exe deepdoc_semantic_qdrant.py search   # 交互检索
"""

import hashlib
import json
import os
import sys
import time
import uuid

# ============ 路径配置 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEEPDOC_SEMANTIC_DIR = os.path.join(BASE_DIR, "..", "case", "gen", "chunked", "all")
print('DEEPDOC_SEMANTIC_DIR:', DEEPDOC_SEMANTIC_DIR)
COLLECTION_NAME = "product_semantic_kb_chunks_highLevel"

# ============ Qdrant 连接配置 ============
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))

# ============ 向量模型配置 ============
EMB_MODEL = "BAAI/bge-small-zh-v1.5"
VEC_DIM = 512

# 所有命名向量及其对应内容
VECTOR_NAMES = [
    "file_name_vec",
    "summary_vec",
    "title_vec",
    "content_vec",
    "qa_vec",
    "text_vec",
    "table_vec",
]

# ============ Embedding 模型 ============
_model = None


def load_model():
    global _model
    if _model:
        return
    from sentence_transformers import SentenceTransformer
    # ★ 本地有缓存→离线加载；本地无缓存→联网下载
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_id == EMB_MODEL:
                revisions = list(repo.revisions)
                if revisions:
                    EMB_MODEL_LOCAL = str(revisions[0].snapshot_path)
                    os.environ["HF_HUB_OFFLINE"] = "1"
                    os.environ["TRANSFORMERS_OFFLINE"] = "1"
                    print(f"  本地缓存命中，离线加载: {EMB_MODEL_LOCAL}")
                    break
        else:
            EMB_MODEL_LOCAL = EMB_MODEL
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            print(f"  本地无缓存，联网下载: {EMB_MODEL}")
    except Exception:
        EMB_MODEL_LOCAL = EMB_MODEL
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
    print(f"  加载模型: {EMB_MODEL} -> {EMB_MODEL_LOCAL}")
    t0 = time.time()
    _model = SentenceTransformer(EMB_MODEL_LOCAL)
    dim = _model.get_sentence_embedding_dimension()
    print(f"  模型就绪 (维度={dim}, 耗时{time.time()-t0:.1f}s)")


def encode(texts, label=""):
    """生成向量"""
    load_model()
    if label:
        print(f"    [{label}] 向量化 {len(texts)} 条 ...")
    return _model.encode(texts, show_progress_bar=bool(label), normalize_embeddings=True).tolist()


# ============ 数据加载 ============

def load_all_chunks():
    """加载所有deepdoc_semantic JSON文件"""
    semantic_dir = os.path.normpath(DEEPDOC_SEMANTIC_DIR)
    if not os.path.isdir(semantic_dir):
        print(f"  错误: 目录不存在 {semantic_dir}")
        return []

    files = sorted([f for f in os.listdir(semantic_dir)
                    # if f.endswith(".json") and f.startswith("deepdoc_semantic_")])
                    if f.endswith(".json")])
    print(f"  找到 {len(files)} 个JSON文件")

    all_chunks = []
    for fname in files:
        fpath = os.path.join(semantic_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            source_file = data.get("source_file", fname)
            chunks = data.get("chunks", [])
            for chunk in chunks:
                chunk["_json_file"] = fname
                chunk["_source_file"] = source_file
            all_chunks.extend(chunks)
            print(f"    {fname}: {len(chunks)} 条 (来源: {source_file})")
        except Exception as e:
            print(f"    {fname}: 失败 - {e}")

    print(f"\n  总计: {len(all_chunks)} 条chunks")
    return all_chunks


# ============ Qdrant 操作 ============

def get_client():
    from qdrant_client import QdrantClient
    print(f"  连接 Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def build():
    """构建多向量索引"""
    from qdrant_client.models import Distance, VectorParams, PointStruct

    print("\n" + "=" * 60)
    print("  构建 deepdoc_semantic 多向量索引")
    print("=" * 60)

    # 1. 加载数据
    chunks = load_all_chunks()
    if not chunks:
        print("  无数据，退出")
        return

    # 1.5 去重：基于 (source_file + title + content) 的哈希
    seen = set()
    unique_chunks = []
    dup_count = 0
    for chunk in chunks:
        dedup_key = hashlib.md5(
            f"{chunk.get('_source_file', '')}|{chunk.get('title', '')}|{chunk.get('content', '')}".encode("utf-8")
        ).hexdigest()
        if dedup_key in seen:
            dup_count += 1
            continue
        seen.add(dedup_key)
        unique_chunks.append(chunk)
    if dup_count > 0:
        print(f"\n  去重: 移除 {dup_count} 条重复chunks, 保留 {len(unique_chunks)} 条")
    chunks = unique_chunks

    # 2. 准备各向量输入文本
    file_name_texts = []
    summary_texts = []
    title_texts = []
    content_texts = []
    qa_texts = []
    text_texts = []      # 全部拼接
    table_texts = []     # 全部拼接（同text）

    for chunk in chunks:
        doc_name = chunk.get("_source_file", "")
        title = chunk.get("title", "")
        summary = chunk.get("summary", "")
        content = chunk.get("content", "")
        qa_pairs = chunk.get("qa_pairs", [])

        # qa_vec 输入
        qa_parts = []
        if qa_pairs:
            for qa in qa_pairs:
                q = qa.get("question", "")
                a = qa.get("answer", "")
                if q:
                    qa_parts.append(f"Q: {q}")
                if a:
                    qa_parts.append(f"A: {a}")
        qa_text = "\n".join(qa_parts) if qa_parts else "无"

        # 各字段文本
        file_name_texts.append(doc_name if doc_name else "未知文档")
        summary_texts.append(summary if summary else "无摘要")
        title_texts.append(title if title else "无标题")
        content_texts.append(content if content else "无内容")
        qa_texts.append(qa_text)

        # text_vec / table_vec: 全部拼接
        all_parts = []
        if doc_name:
            all_parts.append(f"文档名称: {doc_name}")
        if title:
            all_parts.append(f"标题: {title}")
        if summary:
            all_parts.append(f"摘要: {summary}")
        if content:
            all_parts.append(content)
        if qa_text and qa_text != "无":
            all_parts.append(qa_text)
        combined = "\n".join(all_parts) if all_parts else "空"
        text_texts.append(combined)
        table_texts.append(combined)

    # 3. 生成7组向量
    print(f"\n  生成向量 ({len(chunks)} 条 x {len(VECTOR_NAMES)} 个向量) ...")
    t0 = time.time()

    vectors = {}
    vectors["file_name_vec"] = encode(file_name_texts, "file_name_vec")
    vectors["summary_vec"] = encode(summary_texts, "summary_vec")
    vectors["title_vec"] = encode(title_texts, "title_vec")
    vectors["content_vec"] = encode(content_texts, "content_vec")
    vectors["qa_vec"] = encode(qa_texts, "qa_vec")
    vectors["text_vec"] = encode(text_texts, "text_vec")
    vectors["table_vec"] = encode(table_texts, "table_vec")

    total_time = time.time() - t0
    print(f"\n  全部向量生成完成, 总耗时 {total_time:.1f}s")
    for vn in VECTOR_NAMES:
        print(f"    {vn}: {len(vectors[vn][0])} 维")

    vec_dim = len(vectors[VECTOR_NAMES[0]][0])

    # 4. 连接Qdrant，创建collection
    client = get_client()
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in names:
        print(f"\n  删除旧 collection: {COLLECTION_NAME}")
        client.delete_collection(COLLECTION_NAME)

    print(f"\n  创建 collection: {COLLECTION_NAME}")
    vectors_config = {}
    for vn in VECTOR_NAMES:
        vectors_config[vn] = VectorParams(size=vec_dim, distance=Distance.COSINE)
        print(f"    {vn}: {vec_dim} 维 (Cosine)")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=vectors_config,
    )

    # 5. 构建Points
    print(f"\n  构建 {len(chunks)} 个Points ...")
    points = []
    for i, chunk in enumerate(chunks):
        doc_name = chunk.get("_source_file", "")
        # payload: 文档完整内容，不含qa对
        payload = {
            "doc_name": doc_name,
            "title": chunk.get("title", ""),
            "summary": chunk.get("summary", ""),
            "content": chunk.get("content", ""),
            "chunk_index": chunk.get("index", 0),
            "page_range": [
                chunk.get("start_page"),
                chunk.get("end_page"),
            ],
            "element_types": chunk.get("element_types", []),
            "element_count": chunk.get("element_count", 0),
            "char_count": chunk.get("char_count", 0),
            "token_count": chunk.get("token_count", 0),
            "json_file": chunk.get("_json_file", ""),
            # "upload_time": chunk.get("upload_time", ""),
        }

        # 组装该point的所有向量
        point_vectors = {}
        for vn in VECTOR_NAMES:
            point_vectors[vn] = vectors[vn][i]

        # 用内容哈希生成确定性UUID，相同内容 -> 相同ID -> upsert自动覆盖
        dedup_key = hashlib.md5(
            f"{chunk.get('_source_file', '')}|{chunk.get('title', '')}|{chunk.get('content', '')}".encode("utf-8")
        ).hexdigest()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, dedup_key))
        point = PointStruct(
            id=point_id,
            vector=point_vectors,
            payload=payload,
        )
        points.append(point)

    # 6. 批量写入
    print(f"\n  写入 {len(points)} 条到 Qdrant ...")
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        print(f"    写入 {min(i + batch_size, len(points))}/{len(points)}")

    # 7. 统计
    info = client.get_collection(COLLECTION_NAME)
    print(f"\n  索引构建完成!")
    print(f"    Collection: {COLLECTION_NAME}")
    print(f"    总记录: {info.points_count}")
    print(f"    向量数: {len(VECTOR_NAMES)} 个命名向量")
    for vn in VECTOR_NAMES:
        print(f"      {vn}: {vec_dim} 维")
    print(f"    Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")

    # 按文档统计
    from collections import Counter
    doc_counts = Counter(c.get("_source_file", "") for c in chunks)
    print(f"\n  来源文档: {len(doc_counts)} 个")
    for doc, cnt in doc_counts.most_common(5):
        print(f"    {doc}: {cnt} 条")
    if len(doc_counts) > 5:
        print(f"    ... 及其他 {len(doc_counts)-5} 个文档")

    client.close()


def stats():
    """统计索引信息"""
    client = get_client()
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in names:
        print("  索引不存在，先运行 build")
        client.close()
        return

    info = client.get_collection(COLLECTION_NAME)
    print(f"\n  Collection: {COLLECTION_NAME}")
    print(f"  总点数: {info.points_count}")
    print(f"  向量配置:")
    for name, cfg in info.config.params.vectors.items():
        print(f"    {name}: {cfg.size} 维, {cfg.distance.value}")

    # 统计来源文档
    all_docs = set()
    offset = None
    while True:
        pts, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            with_payload=["doc_name"],
            offset=offset,
        )
        for pt in pts:
            doc = (pt.payload or {}).get("doc_name", "")
            if doc:
                all_docs.add(doc)
        if offset is None:
            break
    print(f"  来源文档: {len(all_docs)} 个")
    client.close()


def interactive_search():
    """交互检索 - 支持7种向量独立检索"""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_client()
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in names:
        print("  索引不存在，先运行 build")
        client.close()
        return

    print("\n" + "=" * 60)
    print("  deepdoc_semantic 多向量检索")
    print("  命令:")
    print("    /mode <向量名>    切换检索向量 (默认text_vec)")
    print(f"                    可选: {', '.join(VECTOR_NAMES)}")
    print("    /topk <数字>      设置返回条数 (默认5)")
    print("    /doc <关键词>     过滤来源文档")
    print("    /clear            清除过滤")
    print("    quit              退出")
    print("=" * 60)

    mode = "text_vec"
    top_k = 5
    doc_filter = None

    while True:
        try:
            q = input(f"\n\033[36m  [{mode}] 查询> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break

        if q.startswith("/"):
            parts = q.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/mode":
                if arg in VECTOR_NAMES:
                    mode = arg
                    print(f"  检索向量: {mode}")
                else:
                    print(f"  可选向量: {', '.join(VECTOR_NAMES)}")
            elif cmd == "/topk":
                try:
                    top_k = max(1, min(50, int(arg)))
                    print(f"  Top-K: {top_k}")
                except ValueError:
                    print("  用法: /topk <数字>")
            elif cmd == "/doc":
                if arg:
                    doc_filter = arg
                    print(f"  文档过滤: {doc_filter}")
                else:
                    doc_filter = None
                    print("  文档过滤已清除")
            elif cmd == "/clear":
                doc_filter = None
                print("  已清除所有过滤")
            else:
                print(f"  未知命令: {cmd}")
            continue

        # 执行检索
        vec = encode([q])[0]

        # 构建过滤
        qf = None
        if doc_filter:
            all_docs = set()
            offset = None
            while True:
                pts, offset = client.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=100,
                    with_payload=["doc_name"],
                    offset=offset,
                )
                for pt in pts:
                    d = (pt.payload or {}).get("doc_name", "")
                    if d:
                        all_docs.add(d)
                if offset is None:
                    break
            matched = [d for d in all_docs if doc_filter.lower() in d.lower()]
            if matched:
                conditions = [FieldCondition(key="doc_name", match=MatchValue(value=matched[0]))]
                qf = Filter(must=conditions)

        t0 = time.time()
        resp = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vec,
            using=mode,
            query_filter=qf,
            limit=top_k,
        )
        ms = (time.time() - t0) * 1000

        print(f"  检索完成 ({ms:.0f}ms), 使用 {mode}, 找到 {len(resp.points)} 条:")
        print("  " + "-" * 60)

        for i, pt in enumerate(resp.points, 1):
            p = pt.payload or {}
            score = round(pt.score, 4)
            doc_name = p.get("doc_name", "")
            title = p.get("title", "")
            summary = p.get("summary", "")
            content = p.get("content", "")
            page_range = p.get("page_range", [])

            print(f"\n  >>> Top{i}  分数: {score}")
            print(f"      文档: {doc_name}")
            if title:
                print(f"      标题: {title[:100]}")
            if page_range and any(pg is not None for pg in page_range):
                print(f"      页码: {page_range}")
            if summary:
                print(f"      摘要: {summary[:150]}")
            content_preview = content[:200].replace("\n", " ") if content else ""
            print(f"      内容: {content_preview}...")

        print("\n  " + "-" * 60)
        if resp.points:
            scores = [pt.score for pt in resp.points]
            print(f"  分数: 最高={max(scores):.4f}  最低={min(scores):.4f}  平均={sum(scores)/len(scores):.4f}")

    client.close()


# ============ 主入口 ============
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法:")
        print("  python deepdoc_semantic_qdrant.py build    # 构建索引")
        print("  python deepdoc_semantic_qdrant.py stats    # 统计信息")
        print("  python deepdoc_semantic_qdrant.py search   # 交互检索")
        print(f"\n向量列表: {', '.join(VECTOR_NAMES)}")
        sys.exit(0)

    cmd = sys.argv[1].lower()
    if cmd == "build":
        build()
    elif cmd == "stats":
        stats()
    elif cmd == "search":
        interactive_search()
    else:
        print(f"未知命令: {cmd}")
