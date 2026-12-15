"""
api_semantic_qdrant.py - API 分块结果多向量索引构建

功能：
  1. 读取 rag/category_chunk/temp/chunked 目录下所有 JSON 文件
  2. 对每个 chunk 生成 7 个命名向量：
     - file_name_vec: 文档名称向量 (512维)
     - summary_vec:   摘要向量 (512维)
     - title_vec:     标题向量 (512维)
     - content_vec:   正文内容向量 (512维)
     - qa_vec:        QA对向量 (512维)
     - text_vec:      通用语义向量 (512维, 全部拼接)
     - table_vec:     表格/结构化内容向量 (512维, 全部拼接)
  3. 文档完整内容（除 qa 对以外）存入 payload
  4. 索引到 Qdrant 向量库（命名向量模式）

用法：
  python api_semantic_qdrant.py build              # 构建索引
  python api_semantic_qdrant.py build --append     # 追加模式（不删除旧数据）
  python api_semantic_qdrant.py stats              # 统计信息
  python api_semantic_qdrant.py search             # 交互检索
  python api_semantic_qdrant.py clear              # 清空索引
"""

import hashlib
import json
import logging
import os
import sys
import time
import uuid
import argparse

# ★ 不再调用 basicConfig(force=True)，避免覆盖主应用的日志配置
# 日志由 main.py 的 _setup_app_logging() 统一配置
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ============ 路径配置 ============
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # rag/embed
_RAG_DIR = os.path.dirname(_SCRIPT_DIR)                            # rag
_PROJECT_ROOT = os.path.dirname(_RAG_DIR)                          # 项目根目录
_CATEGORY_CHUNK_DIR = os.path.join(_RAG_DIR, "category_chunk")     # rag/category_chunk

# 确保项目根目录在 sys.path 中（支持独立运行和模块导入）
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 输入目录：api_semantic_chunker 的分块结果
DEFAULT_CHUNKED_DIR = os.path.join(_CATEGORY_CHUNK_DIR, "temp", "chunked")  # rag/category_chunk/temp/chunked

# ============ 从统一配置文件导入服务地址 ============
from config.service_config import (
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION_NAME,
    BGE_M3_API_URL,
    BGE_M3_MODEL,
    FALLBACK_EMB_MODEL,
)

# Collection 名称（从统一配置导入，支持环境变量覆盖）
COLLECTION_NAME = QDRANT_COLLECTION_NAME

# 所有命名向量
VECTOR_NAMES = [
    "file_name_vec",
    "summary_vec",
    "title_vec",
    "content_vec",
    "qa_vec",
    "text_vec",
    "table_vec",
    "file_directory_vec",
    "extracted_time_vec",
]

# ============ Embedding 后端 ============
_backend = None       # "bge-m3" 或 "local"
_model = None         # SentenceTransformer 实例（仅 local 后端）
_VEC_DIM = None       # 动态维度，由 _init_backend() 确定


def _resolve_local_model_path(model_name: str) -> str:
    """从 HuggingFace 本地缓存中解析模型的 snapshot 路径。
    找到则返回本地路径（加载时不联网），找不到则返回原始 model_name。"""
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_id == model_name:
                revisions = list(repo.revisions)
                if revisions:
                    snapshot = str(revisions[0].snapshot_path)
                    logger.info(f"  使用本地缓存模型路径: {snapshot}")
                    return snapshot
    except Exception as e:
        logger.warning(f"  解析本地模型缓存失败: {e}")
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
    global _backend, _model, _VEC_DIM
    if _backend is not None:
        return

    # ★ 优先尝试 bge-m3 API
    if _check_bge_m3_api():
        _backend = "bge-m3"
        _VEC_DIM = 1024
        logger.info(f"  向量化后端: bge-m3 API ({BGE_M3_API_URL})")
        return

    # ★ API 不可用 → 加载/下载本地模型 BAAI/bge-small-zh-v1.5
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
    _model = SentenceTransformer(local_path)
    _VEC_DIM = _model.get_sentence_embedding_dimension()
    _backend = "local"
    logger.info(f"  向量化后端: 本地模型 (维度={_VEC_DIM}, 耗时{time.time()-t0:.1f}s)")


def encode(texts, label=""):
    """生成向量（自动选择后端：bge-m3 API 或本地模型）"""
    _init_backend()
    if label:
        logger.info(f"    [{label}] 向量化 {len(texts)} 条 ...")

    if _backend == "bge-m3":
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
        return _model.encode(texts, show_progress_bar=bool(label),
                             normalize_embeddings=True).tolist()


# ============ 数据加载 ============

def load_all_chunks(chunked_dir: str = DEFAULT_CHUNKED_DIR):
    """加载所有分块结果 JSON 文件"""
    chunked_dir = os.path.normpath(chunked_dir)
    if not os.path.isdir(chunked_dir):
        logger.info(f"  错误: 目录不存在 {chunked_dir}")
        return []

    files = sorted([f for f in os.listdir(chunked_dir)
                    if f.endswith(".json") and not f.startswith("_")])
    logger.info(f"  找到 {len(files)} 个 JSON 文件")

    all_chunks = []
    for fname in files:
        fpath = os.path.join(chunked_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            source_file = data.get("source_file", fname)
            source_url = data.get("source_url", "")
            file_id = data.get("file_id", "")
            file_directory = data.get("file_directory", "")
            extracted_time = data.get("extracted_time", "")
            chunks = data.get("chunks", [])
            for chunk in chunks:
                chunk["_json_file"] = fname
                chunk["_source_file"] = source_file
                chunk["_source_url"] = source_url
                chunk["_file_id"] = file_id
                chunk["_file_directory"] = file_directory
                chunk["_extracted_time"] = extracted_time
            all_chunks.extend(chunks)
            logger.info(f"    {fname}: {len(chunks)} 条 (来源: {source_file})")
        except Exception as e:
            logger.info(f"    {fname}: 失败 - {e}")

    logger.info(f"\n  总计: {len(all_chunks)} 条 chunks")
    return all_chunks


# ============ Qdrant 操作 ============

def get_full_collection_name(base_name: str = "") -> str:
    """获取带维度后缀的完整 collection 名称
    
    向量入库时会自动追加 _{维度} 后缀（如 _1024），
    去重/删除等操作需要使用此函数获取一致的 collection 名称。
    
    Args:
        base_name: 基础名称，为空则使用配置默认值
    
    Returns:
        完整的 collection 名称，如 "all_semantic_chunks_java_1024"
    """
    _init_backend()
    _base = base_name if base_name else COLLECTION_NAME
    return f"{_base}_{_VEC_DIM}"


def get_client():
    from qdrant_client import QdrantClient
    logger.info(f"  连接 Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)


def build(append_mode: bool = False, chunked_dir: str = DEFAULT_CHUNKED_DIR, encode_fn=None, collection_name: str = ""):
    """
    构建多向量索引

    Args:
        append_mode: 是否追加模式（不删除旧数据）
        chunked_dir: 分块结果目录
        encode_fn: 可选的编码函数，签名 encode_fn(texts, label="") -> list[list[float]]
                   如不传则使用本模块的 encode()（会自动加载模型）。
                   embed_worker_server 可传入已加载模型的 encode 函数，避免重复加载。
        collection_name: 自定义 collection 名称（不含维度后缀），为空则使用配置文件默认值。
    """
    from qdrant_client.models import Distance, VectorParams, PointStruct

    # 使用传入的 encode 函数，或本模块默认的
    _encode = encode_fn if encode_fn is not None else encode

    # 初始化后端，确定维度和 collection 名称
    _init_backend()
    _base_name = collection_name if collection_name else COLLECTION_NAME
    collection_name = f"{_base_name}_{_VEC_DIM}"

    logger.info("\n" + "=" * 60)
    logger.info("  构建 API 分块结果多向量索引")
    logger.info(f"  模式: {'追加' if append_mode else '全量'}")
    logger.info(f"  Collection: {collection_name} (维度={_VEC_DIM}, 后端={_backend})")
    logger.info("=" * 60)

    # 1. 加载数据
    chunks = load_all_chunks(chunked_dir)
    if not chunks:
        logger.info("  无数据，退出")
        return

    # 1.5 去重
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
        logger.info(f"\n  去重: 移除 {dup_count} 条重复 chunks, 保留 {len(unique_chunks)} 条")
    chunks = unique_chunks

    # 2. 准备各向量输入文本
    file_name_texts = []
    summary_texts = []
    title_texts = []
    content_texts = []
    qa_texts = []
    text_texts = []
    table_texts = []
    file_directory_texts = []
    extracted_time_texts = []

    for chunk in chunks:
        doc_name = chunk.get("_source_file", "")
        source_url = chunk.get("_source_url", "")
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

        file_directory = chunk.get("_file_directory", "")
        extracted_time = chunk.get("_extracted_time", "")

        # file_directory_vec: 将路径转为语义描述（如 "/docs/合同" → "该文档属于合同目录，包含合同、协议等相关文件"）
        if file_directory:
            dir_name = file_directory.strip("/").strip("\\").split("/")[-1].split("\\")[-1]
            file_directory_text = f"该文档属于{dir_name}目录，包含{dir_name}相关的文件和内容"
        else:
            file_directory_text = "该文档未分类到特定目录"

        # extracted_time_vec: 将日期转为语义描述（如 "2024-01-01" → "该文档提取于2024年1月，属于2024年初的文件"）
        if extracted_time:
            try:
                parts = extracted_time.split("-")
                year = parts[0] if len(parts) > 0 else ""
                month = parts[1] if len(parts) > 1 else ""
                if year and month:
                    month_int = int(month)
                    if month_int <= 3:
                        period = "初"
                    elif month_int <= 6:
                        period = "上半年"
                    elif month_int <= 9:
                        period = "下半年"
                    else:
                        period = "末"
                    extracted_time_text = f"该文档提取于{year}年{month_int}月，属于{year}年{period}的文件"
                elif year:
                    extracted_time_text = f"该文档提取于{year}年，属于{year}年的文件"
                else:
                    extracted_time_text = f"该文档提取时间为{extracted_time}"
            except (ValueError, IndexError):
                extracted_time_text = f"该文档提取时间为{extracted_time}"
        else:
            extracted_time_text = "该文档未记录提取时间"

        # 各字段文本
        file_name_texts.append(doc_name if doc_name else "未知文档")
        summary_texts.append(summary if summary else "无摘要")
        title_texts.append(title if title else "无标题")
        content_texts.append(content if content else "无内容")
        qa_texts.append(qa_text)
        file_directory_texts.append(file_directory_text)
        extracted_time_texts.append(extracted_time_text)

        # text_vec / table_vec: 全部拼接
        all_parts = []
        if doc_name:
            all_parts.append(f"文档名称: {doc_name}")
        if source_url:
            all_parts.append(f"来源URL: {source_url}")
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

    # 3. 生成 9 组向量
    logger.info(f"\n  生成向量 ({len(chunks)} 条 x {len(VECTOR_NAMES)} 个向量) ...")
    t0 = time.time()

    vectors = {}
    vectors["file_name_vec"] = _encode(file_name_texts, "file_name_vec")
    vectors["summary_vec"] = _encode(summary_texts, "summary_vec")
    vectors["title_vec"] = _encode(title_texts, "title_vec")
    vectors["content_vec"] = _encode(content_texts, "content_vec")
    vectors["qa_vec"] = _encode(qa_texts, "qa_vec")
    vectors["text_vec"] = _encode(text_texts, "text_vec")
    vectors["table_vec"] = _encode(table_texts, "table_vec")
    vectors["file_directory_vec"] = _encode(file_directory_texts, "file_directory_vec")
    vectors["extracted_time_vec"] = _encode(extracted_time_texts, "extracted_time_vec")

    total_time = time.time() - t0
    logger.info(f"\n  全部向量生成完成, 总耗时 {total_time:.1f}s")
    for vn in VECTOR_NAMES:
        logger.info(f"    {vn}: {len(vectors[vn][0])} 维")

    vec_dim = len(vectors[VECTOR_NAMES[0]][0])

    # 4. 连接 Qdrant
    client = get_client()
    # 4. 检查/创建 collection（直接尝试获取，避免 list_collections 遍历所有）
    logger.info(f"\n  检查 collection: {collection_name}")
    collection_exists = False
    try:
        existing_info = client.get_collection(collection_name)
        collection_exists = True
        logger.info(f"  Collection 已存在: {collection_name}")
        
        if not append_mode:
            logger.info(f"  全量模式: 删除并重建")
            client.delete_collection(collection_name)
            collection_exists = False
        else:
            # 追加模式：检查向量 schema 完整性
            existing_vectors = set(existing_info.config.params.vectors.keys())
            required_vectors = set(VECTOR_NAMES)
            missing_vectors = required_vectors - existing_vectors
            if missing_vectors:
                logger.warning(f"  缺少命名向量 {missing_vectors}，需重建!")
                logger.warning(f"    现有: {sorted(existing_vectors)}")
                logger.warning(f"    需要: {sorted(required_vectors)}")
                client.delete_collection(collection_name)
                collection_exists = False
            else:
                logger.info(f"  向量完整 ({len(existing_vectors)} 个)，直接追加")
    except Exception:
        collection_exists = False
        logger.info(f"  Collection 不存在，将创建新的")

    # 5. 创建 collection（如果不存在）
    if not collection_exists:
        vectors_config = {}
        for vn in VECTOR_NAMES:
            vectors_config[vn] = VectorParams(size=vec_dim, distance=Distance.COSINE)
            logger.info(f"    {vn}: {vec_dim} 维 (Cosine)")

        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
        )
        logger.info(f"  Collection 创建成功")

    # 6. 构建 Points
    logger.info(f"\n  构建 {len(chunks)} 个 Points ...")
    points = []
    for i, chunk in enumerate(chunks):
        doc_name = chunk.get("_source_file", "")
        source_url = chunk.get("_source_url", "")

        # payload
        payload = {
            "file_id": chunk.get("_file_id", ""),
            "doc_name": doc_name,
            "source_url": source_url,
            "file_directory": chunk.get("_file_directory", ""),
            "extracted_time": chunk.get("_extracted_time", ""),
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
        }

        # 组装向量
        point_vectors = {}
        for vn in VECTOR_NAMES:
            point_vectors[vn] = vectors[vn][i]

        # 确定性 UUID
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

    # 6. 批量写入（小批量避免 nginx 413 Request Entity Too Large）
    logger.info(f"\n  写入 {len(points)} 条到 Qdrant ...")
    batch_size = 100  # nginx client_max_body_size 限制，需小批量写入
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)
        logger.info(f"    写入 {min(i + batch_size, len(points))}/{len(points)}")

    # 7. 统计
    info = client.get_collection(collection_name)
    logger.info(f"\n  索引构建完成!")
    logger.info(f"    Collection: {collection_name}")
    logger.info(f"    总记录: {info.points_count}")
    logger.info(f"    向量数: {len(VECTOR_NAMES)} 个命名向量")
    for vn in VECTOR_NAMES:
        logger.info(f"      {vn}: {vec_dim} 维")
    logger.info(f"    Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")

    # 按文档统计
    from collections import Counter
    doc_counts = Counter(c.get("_source_file", "") for c in chunks)
    logger.info(f"\n  来源文档: {len(doc_counts)} 个")
    for doc, cnt in doc_counts.most_common(5):
        logger.info(f"    {doc}: {cnt} 条")
    if len(doc_counts) > 5:
        logger.info(f"    ... 及其他 {len(doc_counts)-5} 个文档")

    client.close()


def stats():
    """统计索引信息"""
    client = get_client()
    _init_backend()
    collection_name = f"{COLLECTION_NAME}_{_VEC_DIM}"
    names = [c.name for c in client.get_collections().collections]
    if collection_name not in names:
        logger.info(f"  索引不存在 ({collection_name})，先运行 build")
        client.close()
        return

    info = client.get_collection(collection_name)
    logger.info(f"\n  Collection: {collection_name}")
    logger.info(f"  总点数: {info.points_count}")
    logger.info(f"  向量配置:")
    for name, cfg in info.config.params.vectors.items():
        logger.info(f"    {name}: {cfg.size} 维, {cfg.distance.value}")

    # 统计来源文档
    all_docs = set()
    offset = None
    while True:
        pts, offset = client.scroll(
            collection_name=collection_name,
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
    logger.info(f"  来源文档: {len(all_docs)} 个")
    client.close()


def clear_index():
    """清空索引"""
    client = get_client()
    _init_backend()
    collection_name = f"{COLLECTION_NAME}_{_VEC_DIM}"
    names = [c.name for c in client.get_collections().collections]
    if collection_name in names:
        logger.info(f"  删除 collection: {collection_name}")
        client.delete_collection(collection_name)
        logger.info("  已清空")
    else:
        logger.info("  索引不存在")
    client.close()



# ============ MineRU 分块向量索引 ============

def build_mineru(data_dir: str, doc_name: str = "", append_mode: bool = False,
                encode_fn=None, collection_name: str = "",
                file_id: str = "", file_directory: str = "", extracted_time: str = ""):
    """
    将 MinerU 解析结果的 father 块和 fine 块保存到 Qdrant 向量库

    Collection 命名:
        - 父块: {base}_father_mineru_{dim}
        - 子块: {base}_fine_mineru_{dim}

    Args:
        data_dir: 文档解析结果目录（包含 father_chunk/ 和 fine_chunk/ 子目录）
        doc_name: 文档名称（为空则从目录名提取）
        append_mode: 是否追加模式
        encode_fn: 可选编码函数，不传则使用本模块 encode()
        collection_name: 自定义基础名称（不含 _mineru 和维度后缀）
        file_id: 文件 ID
        file_directory: 文件目录
        extracted_time: 提取时间
    """
    from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

    _encode = encode_fn if encode_fn is not None else encode
    _init_backend()

    _base = collection_name if collection_name else COLLECTION_NAME
    father_col = f"{_base}_father_mineru_{_VEC_DIM}"
    fine_col = f"{_base}_fine_mineru_{_VEC_DIM}"

    if not doc_name:
        doc_name = os.path.basename(os.path.normpath(data_dir))

    logger.info("\n" + "=" * 60)
    logger.info("  构建 MinerU 分块向量索引")
    logger.info(f"  模式: {'追加' if append_mode else '全量'}")
    logger.info(f"  数据目录: {data_dir}")
    logger.info(f"  文档名: {doc_name}")
    logger.info(f"  父块 Collection: {father_col}")
    logger.info(f"  子块 Collection: {fine_col}")
    logger.info(f"  维度: {_VEC_DIM}, 后端: {_backend}")
    logger.info("=" * 60)

    # ── 1. 加载 father chunks ──
    father_chunks = []
    father_dir = os.path.join(data_dir, "father_chunk")
    if os.path.isdir(father_dir):
        for fname in sorted(os.listdir(father_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(father_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                summary_node = data[0]
                content_text = ""
                content_struct = []
                for elem in data[1:]:
                    etype = elem.get("type", "")
                    if etype == "chunk_text":
                        content_text = elem.get("content", "")
                    else:
                        content_struct.append(elem)
                if not content_text:
                    content_text = summary_node.get("content_text", "")
                chunk_id = fname.replace(".json", "")
                father_chunks.append({
                    "chunk_id": chunk_id,
                    "doc_name": doc_name,
                    "file_id": file_id,
                    "file_directory": file_directory,
                    "extracted_time": extracted_time,
                    "merge_type": summary_node.get("merge_type", ""),
                    "title_count": summary_node.get("title_count", 0),
                    "total_token_count": summary_node.get("total_token_count", 0),
                    "total_char_count": summary_node.get("total_char_count", 0),
                    "summary": summary_node.get("content", ""),
                    "content_text": content_text,
                })
            except Exception as e:
                logger.warning(f"  [MinerU父块] 读取失败 {fpath}: {e}")
    logger.info(f"  加载父块: {len(father_chunks)} 条")

    # ── 2. 加载 fine chunks ──
    fine_chunks = []
    fine_dir = os.path.join(data_dir, "fine_chunk")
    if os.path.isdir(fine_dir):
        for fname in sorted(os.listdir(fine_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(fine_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                content = ""
                if isinstance(data, dict):
                    content = data.get("content", "")
                    if not content and "chunks" in data:
                        for chunk in data["chunks"]:
                            if chunk.get("type") == "chunk_meta":
                                content = chunk.get("content", "")
                                break
                fine_id = data.get("fine_chunk_id") or fname.replace(".json", "")
                father_id = data.get("father_chunk_id", "unknown")
                global_idx = data.get("fine_global_index", 0)
                local_idx = data.get("fine_local_index", 0)
                fine_chunks.append({
                    "fine_chunk_id": fine_id,
                    "doc_name": doc_name,
                    "file_id": file_id,
                    "file_directory": file_directory,
                    "extracted_time": extracted_time,
                    "father_chunk_id": str(father_id),
                    "fine_global_index": global_idx,
                    "fine_local_index": local_idx,
                    "content": content,
                })
            except Exception as e:
                logger.warning(f"  [MinerU子块] 读取失败 {fpath}: {e}")
    logger.info(f"  加载子块: {len(fine_chunks)} 条")

    if not father_chunks and not fine_chunks:
        logger.info("  无数据，退出")
        return

    client = get_client()

    # ── file_id 去重：若已存在则直接跳过 ──
    if file_id:
        try:
            _skip = False
            for _col in (father_col, fine_col):
                try:
                    _f = Filter(must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))])
                    _c = client.count(collection_name=_col, count_filter=_f, exact=True).count
                    if _c > 0:
                        logger.info(f"  [去重] {_col} 已存在 file_id={file_id} ({_c} 条)，跳过入库")
                        _skip = True
                        break
                except Exception:
                    pass
            if _skip:
                client.close()
                return {"skipped": True, "file_id": file_id, "reason": "file_id already exists"}
        except Exception as e:
            logger.warning(f"  [去重] file_id 检查失败: {e}")

    # ── 3. 父块 collection ──
    if father_chunks:
        logger.info(f"\n  --- 父块向量入库 ({len(father_chunks)} 条) ---")

        # 检查/创建 collection
        father_exists = False
        try:
            existing_info = client.get_collection(father_col)
            father_exists = True
            if not append_mode:
                client.delete_collection(father_col)
                father_exists = False
            else:
                existing_vecs = set(existing_info.config.params.vectors.keys())
                missing = set(VECTOR_NAMES) - existing_vecs
                if missing:
                    logger.warning(f"  缺少命名向量 {missing}，重建!")
                    client.delete_collection(father_col)
                    father_exists = False
        except Exception:
            father_exists = False

        if not father_exists:
            vectors_config = {vn: VectorParams(size=_VEC_DIM, distance=Distance.COSINE)
                              for vn in VECTOR_NAMES}
            client.create_collection(collection_name=father_col, vectors_config=vectors_config)
            logger.info(f"  Collection 创建成功: {father_col}")

        # 准备文本
        fn_texts, sum_texts, title_texts, content_texts = [], [], [], []
        text_texts, dir_texts, time_texts = [], [], []

        for chunk in father_chunks:
            dn = chunk["doc_name"]
            summary = chunk.get("summary", "")
            ct = chunk.get("content_text", "")
            fn_texts.append(dn if dn else "未知文档")
            sum_texts.append(summary if summary else "无摘要")
            title_texts.append(summary[:80] if summary else "无标题")
            content_texts.append(ct if ct else "无内容")

            parts = []
            if dn: parts.append(f"文档名称: {dn}")
            if summary: parts.append(f"摘要: {summary}")
            if ct: parts.append(ct)
            text_texts.append("\n".join(parts) if parts else "空")

            fd = chunk.get("file_directory", "")
            if fd:
                dn_part = fd.strip("/").strip("\\").split("/")[-1].split("\\")[-1]
                dir_texts.append(f"该文档属于{dn_part}目录，包含{dn_part}相关的文件和内容")
            else:
                dir_texts.append("该文档未分类到特定目录")

            et = chunk.get("extracted_time", "")
            if et:
                try:
                    ps = et.split("-")
                    y, m = ps[0] if ps else "", ps[1] if len(ps) > 1 else ""
                    if y and m:
                        mi = int(m)
                        p = "初" if mi <= 3 else "上半年" if mi <= 6 else "下半年" if mi <= 9 else "末"
                        time_texts.append(f"该文档提取于{y}年{mi}月，属于{y}年{p}的文件")
                    elif y:
                        time_texts.append(f"该文档提取于{y}年，属于{y}年的文件")
                    else:
                        time_texts.append(f"该文档提取时间为{et}")
                except (ValueError, IndexError):
                    time_texts.append(f"该文档提取时间为{et}")
            else:
                time_texts.append("该文档未记录提取时间")

        # 生成向量
        vecs = {}
        vecs["file_name_vec"] = _encode(fn_texts, "mineru_father_file_name")
        vecs["summary_vec"] = _encode(sum_texts, "mineru_father_summary")
        vecs["title_vec"] = _encode(title_texts, "mineru_father_title")
        vecs["content_vec"] = _encode(content_texts, "mineru_father_content")
        vecs["qa_vec"] = _encode(["无"] * len(father_chunks), "mineru_father_qa")
        vecs["text_vec"] = _encode(text_texts, "mineru_father_text")
        vecs["table_vec"] = _encode(text_texts, "mineru_father_table")
        vecs["file_directory_vec"] = _encode(dir_texts, "mineru_father_dir")
        vecs["extracted_time_vec"] = _encode(time_texts, "mineru_father_time")

        # 构建 Points
        points = []
        for i, chunk in enumerate(father_chunks):
            payload = {
                "file_id": chunk.get("file_id", ""),
                "doc_name": chunk["doc_name"],
                "source_url": "",
                "file_directory": chunk.get("file_directory", ""),
                "extracted_time": chunk.get("extracted_time", ""),
                "title": chunk.get("summary", "")[:200],
                "summary": chunk.get("summary", ""),
                "content": chunk.get("content_text", ""),
                "chunk_index": i,
                "chunk_id": chunk.get("chunk_id", ""),
                "chunk_type": "father",
                "source": "mineru",
                "merge_type": chunk.get("merge_type", ""),
                "total_char_count": chunk.get("total_char_count", 0),
                "total_token_count": chunk.get("total_token_count", 0),
            }
            pv = {vn: vecs[vn][i] for vn in VECTOR_NAMES}
            dk = hashlib.md5(f"{chunk['doc_name']}|{chunk['chunk_id']}|{chunk.get('content_text', '')[:200]}".encode()).hexdigest()
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, dk))
            points.append(PointStruct(id=pid, vector=pv, payload=payload))

        # 批量写入
        for i in range(0, len(points), 100):
            client.upsert(collection_name=father_col, points=points[i:i+100])
            logger.info(f"    父块写入 {min(i+100, len(points))}/{len(points)}")

    # ── 4. 子块 collection ──
    if fine_chunks:
        logger.info(f"\n  --- 子块向量入库 ({len(fine_chunks)} 条) ---")

        fine_exists = False
        try:
            existing_info = client.get_collection(fine_col)
            fine_exists = True
            if not append_mode:
                client.delete_collection(fine_col)
                fine_exists = False
            else:
                existing_vecs = set(existing_info.config.params.vectors.keys())
                missing = set(VECTOR_NAMES) - existing_vecs
                if missing:
                    logger.warning(f"  缺少命名向量 {missing}，重建!")
                    client.delete_collection(fine_col)
                    fine_exists = False
        except Exception:
            fine_exists = False

        if not fine_exists:
            vectors_config = {vn: VectorParams(size=_VEC_DIM, distance=Distance.COSINE)
                              for vn in VECTOR_NAMES}
            client.create_collection(collection_name=fine_col, vectors_config=vectors_config)
            logger.info(f"  Collection 创建成功: {fine_col}")

        # 准备文本
        content_texts = []
        text_texts = []
        dir_texts = []
        time_texts = []

        for chunk in fine_chunks:
            c = chunk.get("content", "")
            content_texts.append(c if c else "无内容")
            parts = []
            dn = chunk["doc_name"]
            if dn: parts.append(f"文档名称: {dn}")
            if c: parts.append(c)
            text_texts.append("\n".join(parts) if parts else "空")

            fd = chunk.get("file_directory", "")
            if fd:
                dn_part = fd.strip("/").strip("\\").split("/")[-1].split("\\")[-1]
                dir_texts.append(f"该文档属于{dn_part}目录，包含{dn_part}相关的文件和内容")
            else:
                dir_texts.append("该文档未分类到特定目录")

            et = chunk.get("extracted_time", "")
            if et:
                try:
                    ps = et.split("-")
                    y, m = ps[0] if ps else "", ps[1] if len(ps) > 1 else ""
                    if y and m:
                        mi = int(m)
                        p = "初" if mi <= 3 else "上半年" if mi <= 6 else "下半年" if mi <= 9 else "末"
                        time_texts.append(f"该文档提取于{y}年{mi}月，属于{y}年{p}的文件")
                    elif y:
                        time_texts.append(f"该文档提取于{y}年，属于{y}年的文件")
                    else:
                        time_texts.append(f"该文档提取时间为{et}")
                except (ValueError, IndexError):
                    time_texts.append(f"该文档提取时间为{et}")
            else:
                time_texts.append("该文档未记录提取时间")

        # 生成向量
        vecs = {}
        vecs["file_name_vec"] = _encode([c["doc_name"] or "未知文档" for c in fine_chunks], "mineru_fine_file_name")
        vecs["summary_vec"] = _encode(["无摘要"] * len(fine_chunks), "mineru_fine_summary")
        vecs["title_vec"] = _encode(["无标题"] * len(fine_chunks), "mineru_fine_title")
        vecs["content_vec"] = _encode(content_texts, "mineru_fine_content")
        vecs["qa_vec"] = _encode(["无"] * len(fine_chunks), "mineru_fine_qa")
        vecs["text_vec"] = _encode(text_texts, "mineru_fine_text")
        vecs["table_vec"] = _encode(text_texts, "mineru_fine_table")
        vecs["file_directory_vec"] = _encode(dir_texts, "mineru_fine_dir")
        vecs["extracted_time_vec"] = _encode(time_texts, "mineru_fine_time")

        # 构建 Points
        points = []
        for i, chunk in enumerate(fine_chunks):
            payload = {
                "file_id": chunk.get("file_id", ""),
                "doc_name": chunk["doc_name"],
                "source_url": "",
                "file_directory": chunk.get("file_directory", ""),
                "extracted_time": chunk.get("extracted_time", ""),
                "title": "",
                "summary": "",
                "content": chunk.get("content", ""),
                "chunk_index": chunk.get("fine_global_index", i),
                "chunk_id": chunk.get("fine_chunk_id", ""),
                "chunk_type": "fine",
                "source": "mineru",
                "father_chunk_id": chunk.get("father_chunk_id", ""),
                "fine_local_index": chunk.get("fine_local_index", 0),
            }
            pv = {vn: vecs[vn][i] for vn in VECTOR_NAMES}
            dk = hashlib.md5(f"{chunk['doc_name']}|{chunk.get('father_chunk_id', '')}|{chunk.get('fine_chunk_id', '')}".encode()).hexdigest()
            pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, dk))
            points.append(PointStruct(id=pid, vector=pv, payload=payload))

        # 批量写入
        for i in range(0, len(points), 100):
            client.upsert(collection_name=fine_col, points=points[i:i+100])
            logger.info(f"    子块写入 {min(i+100, len(points))}/{len(points)}")

    # ── 5. 统计 ──
    father_count = 0
    fine_count = 0
    try:
        if father_chunks:
            father_count = client.get_collection(father_col).points_count
        if fine_chunks:
            fine_count = client.get_collection(fine_col).points_count
    except Exception:
        pass

    logger.info(f"\n  MinerU 索引构建完成!")
    logger.info(f"    父块 Collection: {father_col} ({father_count} 条)")
    logger.info(f"    子块 Collection: {fine_col} ({fine_count} 条)")
    logger.info(f"    Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")

    client.close()
    return {"father_collection": father_col, "fine_collection": fine_col,
            "father_count": father_count, "fine_count": fine_count}


def interactive_search():
    """交互检索"""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_client()
    _init_backend()
    collection_name = f"{COLLECTION_NAME}_{_VEC_DIM}"
    names = [c.name for c in client.get_collections().collections]
    if collection_name not in names:
        logger.info(f"  索引不存在 ({collection_name})，先运行 build")
        client.close()
        return

    logger.info("\n" + "=" * 60)
    logger.info("  API 分块结果多向量检索")
    logger.info("  命令:")
    logger.info("    /mode <向量名>    切换检索向量 (默认 text_vec)")
    logger.info(f"                    可选: {', '.join(VECTOR_NAMES)}")
    logger.info("    /topk <数字>      设置返回条数 (默认 5)")
    logger.info("    /doc <关键词>     过滤来源文档")
    logger.info("    /clear            清除过滤")
    logger.info("    quit              退出")
    logger.info("=" * 60)

    mode = "text_vec"
    top_k = 5
    doc_filter = None

    while True:
        try:
            q = input(f"\n  [{mode}] 查询> ").strip()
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
                    logger.info(f"  检索向量: {mode}")
                else:
                    logger.info(f"  可选向量: {', '.join(VECTOR_NAMES)}")
            elif cmd == "/topk":
                try:
                    top_k = max(1, min(50, int(arg)))
                    logger.info(f"  Top-K: {top_k}")
                except ValueError:
                    logger.info("  用法: /topk <数字>")
            elif cmd == "/doc":
                if arg:
                    doc_filter = arg
                    logger.info(f"  文档过滤: {doc_filter}")
                else:
                    doc_filter = None
                    logger.info("  文档过滤已清除")
            elif cmd == "/clear":
                doc_filter = None
                logger.info("  已清除所有过滤")
            else:
                logger.info(f"  未知命令: {cmd}")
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
                    collection_name=collection_name,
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
            collection_name=collection_name,
            query=vec,
            using=mode,
            query_filter=qf,
            limit=top_k,
        )
        ms = (time.time() - t0) * 1000

        logger.info(f"  检索完成 ({ms:.0f}ms), 使用 {mode}, 找到 {len(resp.points)} 条:")
        logger.info("  " + "-" * 60)

        for i, pt in enumerate(resp.points, 1):
            p = pt.payload or {}
            score = round(pt.score, 4)
            doc_name = p.get("doc_name", "")
            source_url = p.get("source_url", "")
            title = p.get("title", "")
            summary = p.get("summary", "")
            content = p.get("content", "")
            page_range = p.get("page_range", [])

            logger.info(f"\n  >>> Top{i}  分数: {score}")
            logger.info(f"      文档: {doc_name}")
            if source_url:
                logger.info(f"      URL: {source_url}")
            if title:
                logger.info(f"      标题: {title[:100]}")
            if page_range and any(pg is not None for pg in page_range):
                logger.info(f"      页码: {page_range}")
            if summary:
                logger.info(f"      摘要: {summary[:150]}")
            content_preview = content[:200].replace("\n", " ") if content else ""
            logger.info(f"      内容: {content_preview}...")

        logger.info("\n  " + "-" * 60)
        if resp.points:
            scores = [pt.score for pt in resp.points]
            logger.info(f"  分数: 最高={max(scores):.4f}  最低={min(scores):.4f}  平均={sum(scores)/len(scores):.4f}")

    client.close()


# ============ 主入口 ============

if __name__ == "__main__":
    # 独立运行时配置 stderr handler，确保父进程能实时读取日志
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(logging.Formatter("[api_semantic_qdrant %(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(_stderr_handler)

    parser = argparse.ArgumentParser(description="API 分块结果向量化存储")
    parser.add_argument("command", nargs="?", default="build",
                        choices=["build", "build_mineru", "stats", "search", "clear"],
                        help="命令: build(构建), build_mineru(MinerU分块构建), stats(统计), search(检索), clear(清空)")
    parser.add_argument("--append", action="store_true", help="追加模式（不删除旧数据）")
    parser.add_argument("--input", "-i", default=DEFAULT_CHUNKED_DIR, help="分块结果目录")
    parser.add_argument("--collection", "-c", default="", help="自定义 collection 名称（不含维度后缀），不传则使用配置默认值")
    parser.add_argument("--mineru-dir", default="", help="MinerU 解析结果目录（build_mineru 时使用）")
    parser.add_argument("--doc-name", default="", help="文档名称（build_mineru 时使用，不传则从目录名提取）")
    args = parser.parse_args()

    if args.command == "build":
        build(append_mode=args.append, chunked_dir=args.input, collection_name=args.collection)
    elif args.command == "build_mineru":
        _mineru_dir = args.mineru_dir or DEFAULT_CHUNKED_DIR
        build_mineru(data_dir=_mineru_dir, doc_name=args.doc_name,
                     append_mode=args.append, collection_name=args.collection)
    elif args.command == "stats":
        stats()
    elif args.command == "search":
        interactive_search()
    elif args.command == "clear":
        clear_index()
    else:
        logger.info(f"未知命令: {args.command}")
