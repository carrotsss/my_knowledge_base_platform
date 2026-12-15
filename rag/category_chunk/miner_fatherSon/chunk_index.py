"""
chunk_index.py - 子块向量化与索引构建

核心功能：
  1. 加载父块/子块 JSON 数据
  2. 构建优化后的检索文本（注入父块标题上下文 + 摘要信息）
  3. 批量向量化（支持分批、断点续建）
  4. 索引持久化（numpy .npy + 元数据 JSON）

索引结构：
  chunk_index/
    ├── vectors.npy          # 子块向量矩阵 (N, dim)
    ├── metadata.json        # 子块元数据（含 father_chunk_id 映射）
    ├── father_cache.json    # 父块内容缓存（避免检索时重复读盘）
    └── index_config.json    # 索引配置信息
"""

import json
import os
import time
from typing import List, Dict, Any, Optional

import numpy as np

from llm_client import get_embeddings

# ===================== 【配置】 =====================
# 输入目录（gen_father_chunk.py 的输出）
FATHER_CHUNK_DIR = "father_chunk"
FATHER_TEXT_DIR = "father_chunk_text"
FINE_CHUNK_DIR = "fine_chunk"

# 输出目录（索引文件存放位置）
INDEX_DIR = "chunk_index"

# 向量化配置
EMBED_BATCH_SIZE = 32         # 每批 embedding 请求大小
EMBED_DIM = 1536              # 向量维度（根据实际模型调整）

# 检索文本优化配置
MAX_CONTEXT_CHARS = 200       # 子块前置的父块标题上下文最大字符数
MAX_SUMMARY_CHARS = 300       # 子块前置的父块摘要最大字符数


# ===================== 【数据加载】 =====================
def load_father_chunks(father_dir: str = FATHER_CHUNK_DIR) -> Dict[str, List[Dict]]:
    """
    加载所有父块 JSON 文件

    Returns:
        {chunk_id: [summary_node, elem1, elem2, ...]}
    """
    father_map = {}
    if not os.path.isdir(father_dir):
        print(f"❌ 父块目录不存在: {father_dir}")
        return father_map

    for fname in sorted(os.listdir(father_dir)):
        if not fname.endswith(".json"):
            continue
        chunk_id = fname.replace(".json", "")
        fpath = os.path.join(father_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        father_map[chunk_id] = data
    print(f"📂 加载父块: {len(father_map)} 个")
    return father_map


def load_father_text(father_text_dir: str = FATHER_TEXT_DIR) -> Dict[str, Dict]:
    """
    加载父块纯检索文本（含 titles、summary 等元数据）

    Returns:
        {chunk_id: {titles, summary, content, ...}}
    """
    text_map = {}
    if not os.path.isdir(father_text_dir):
        print(f"⚠️ 父块文本目录不存在: {father_text_dir}")
        return text_map

    for fname in sorted(os.listdir(father_text_dir)):
        if not fname.endswith(".json"):
            continue
        chunk_id = fname.replace(".json", "")
        fpath = os.path.join(father_text_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        text_map[chunk_id] = data
    print(f"📂 加载父块文本: {len(text_map)} 个")
    return text_map


def load_fine_chunks(fine_dir: str = FINE_CHUNK_DIR) -> List[Dict]:
    """
    加载所有细粒度子块（排除 index.json）

    Returns:
        子块列表，按 fine_global_index 排序
    """
    chunks = []
    if not os.path.isdir(fine_dir):
        print(f"❌ 子块目录不存在: {fine_dir}")
        return chunks

    for fname in sorted(os.listdir(fine_dir)):
        if not fname.endswith(".json") or fname == "index.json":
            continue
        fpath = os.path.join(fine_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_file_name"] = fname
        chunks.append(data)

    chunks.sort(key=lambda x: x.get("fine_global_index", 0))
    print(f"📂 加载子块: {len(chunks)} 个")
    return chunks


# ===================== 【检索文本优化】 =====================
def extract_father_titles(father_data: List[Dict]) -> str:
    """从父块元素中提取标题链（用于子块上下文注入）"""
    titles = []
    for elem in father_data:
        if elem.get("type") == "title" and elem.get("content", "").strip():
            titles.append(elem["content"].strip())
    return " > ".join(titles) if titles else ""


def extract_father_summary(father_data: List[Dict]) -> str:
    """从父块中提取摘要节点内容"""
    for elem in father_data:
        if elem.get("type") == "summary":
            return elem.get("content", "")
    return ""


def build_search_text(
    fine_chunk: Dict,
    father_data: Optional[List[Dict]] = None,
    father_text: Optional[Dict] = None,
    max_context: int = MAX_CONTEXT_CHARS,
    max_summary: int = MAX_SUMMARY_CHARS,
) -> str:
    """
    构建子块的优化检索文本

    策略：[标题上下文] + [父块摘要] + [子块内容]
    这样向量化后的向量同时包含局部内容和全局上下文信息，
    检索时即使子块内容较短，也能通过上下文匹配到正确的语义空间。

    Args:
        fine_chunk: 子块数据
        father_data: 父块完整元素列表（可选）
        father_text: 父块文本元数据（可选）
        max_context: 标题上下文最大字符数
        max_summary: 摘要最大字符数

    Returns:
        优化后的检索文本
    """
    parts = []

    # 1. 注入父块标题上下文（层级路径）
    title_ctx = ""
    if father_data:
        title_ctx = extract_father_titles(father_data)
    elif father_text:
        titles = father_text.get("titles", [])
        title_ctx = " > ".join(titles) if titles else ""
    if title_ctx:
        parts.append(f"[文档结构] {title_ctx[:max_context]}")

    # 2. 注入父块摘要（全局语义锚点）
    summary = ""
    if father_data:
        summary = extract_father_summary(father_data)
    elif father_text:
        summary = father_text.get("summary", "")
    if summary:
        parts.append(f"[摘要] {summary[:max_summary]}")

    # 3. 子块自身内容（核心检索信号）
    content = fine_chunk.get("content", "")
    if content:
        parts.append(content)

    return "\n".join(parts)


# ===================== 【索引构建】 =====================
def build_index(
    father_dir: str = FATHER_CHUNK_DIR,
    father_text_dir: str = FATHER_TEXT_DIR,
    fine_dir: str = FINE_CHUNK_DIR,
    output_dir: str = INDEX_DIR,
    batch_size: int = EMBED_BATCH_SIZE,
) -> Dict[str, Any]:
    """
    构建完整的子块向量索引

    流程：
      1. 加载父块 + 子块数据
      2. 为每个子块构建优化检索文本
      3. 批量向量化
      4. 持久化索引文件

    Returns:
        索引统计信息
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载数据
    print("\n" + "=" * 50)
    print("🔨 开始构建子块向量索引")
    print("=" * 50)

    father_map = load_father_chunks(father_dir)
    father_text_map = load_father_text(father_text_dir)
    fine_chunks = load_fine_chunks(fine_dir)

    if not fine_chunks:
        print("❌ 无子块可索引")
        return {}

    # 2. 构建检索文本 + 元数据
    print(f"\n📝 构建检索文本（共 {len(fine_chunks)} 条）...")
    search_texts = []
    metadata_list = []

    for fc in fine_chunks:
        father_id = fc.get("father_chunk_id", "")
        father_data = father_map.get(father_id)
        father_text = father_text_map.get(father_id)

        # 构建优化检索文本
        search_text = build_search_text(fc, father_data, father_text)
        search_texts.append(search_text)

        # 构建元数据（轻量，仅保留检索所需字段）
        meta = {
            "fine_global_index": fc.get("fine_global_index"),
            "fine_local_index": fc.get("fine_local_index"),
            "father_chunk_id": father_id,
            "file_name": fc.get("_file_name", ""),
            "actual_length": fc.get("actual_length", 0),
            "length_unit": fc.get("length_unit", "token"),
            # 子块内容（用于检索结果展示，可选截断）
            "content": fc.get("content", "")[:2000],
        }
        metadata_list.append(meta)

    # 3. 批量向量化
    print(f"\n🔢 批量向量化（{len(search_texts)} 条，批次大小 {batch_size}）...")
    t0 = time.time()
    vectors = get_embeddings(search_texts, batch_size=batch_size)
    t1 = time.time()
    print(f"✅ 向量化完成，耗时 {t1 - t0:.1f}s，平均 {(t1 - t0) / len(search_texts) * 1000:.0f}ms/条")

    # 4. 持久化
    vectors_arr = np.array(vectors, dtype=np.float32)
    vectors_path = os.path.join(output_dir, "vectors.npy")
    np.save(vectors_path, vectors_arr)
    print(f"💾 向量矩阵已保存: {vectors_path} ({vectors_arr.shape})")

    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, ensure_ascii=False, indent=2)
    print(f"💾 元数据已保存: {metadata_path}")

    # 5. 构建父块缓存（避免检索时重复读盘）
    father_cache = {}
    for chunk_id, data in father_map.items():
        # 缓存父块摘要 + 标题 + 纯文本
        summary = extract_father_summary(data)
        titles = extract_father_titles(data)
        ft = father_text_map.get(chunk_id, {})
        father_cache[chunk_id] = {
            "summary": summary,
            "titles": titles,
            "full_text": ft.get("content", ""),
            "total_token_count": ft.get("total_token_count", 0),
            "total_char_count": ft.get("total_char_count", 0),
            "merge_type": ft.get("merge_type", ""),
        }

    cache_path = os.path.join(output_dir, "father_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(father_cache, f, ensure_ascii=False, indent=2)
    print(f"💾 父块缓存已保存: {cache_path} ({len(father_cache)} 条)")

    # 6. 保存索引配置
    config = {
        "vector_dim": vectors_arr.shape[1] if len(vectors_arr.shape) > 1 else 0,
        "total_chunks": len(fine_chunks),
        "total_father_chunks": len(father_map),
        "embed_batch_size": batch_size,
        "build_time_seconds": round(t1 - t0, 2),
        "build_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    config_path = os.path.join(output_dir, "index_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"\n📊 索引构建统计:")
    print(f"   子块总数: {config['total_chunks']}")
    print(f"   父块总数: {config['total_father_chunks']}")
    print(f"   向量维度: {config['vector_dim']}")
    print(f"   构建耗时: {config['build_time_seconds']}s")
    print(f"   输出目录: {output_dir}")

    return config


# ===================== 【增量更新】 =====================
def update_index(
    new_fine_chunks: List[Dict],
    father_map: Dict[str, List[Dict]],
    father_text_map: Dict[str, Dict],
    output_dir: str = INDEX_DIR,
    batch_size: int = EMBED_BATCH_SIZE,
) -> int:
    """
    增量更新索引：追加新子块到已有索引

    Args:
        new_fine_chunks: 新增的子块列表
        father_map: 父块数据
        father_text_map: 父块文本数据
        output_dir: 索引目录
        batch_size: 批次大小

    Returns:
        新增子块数量
    """
    if not new_fine_chunks:
        return 0

    # 加载已有索引
    vectors_path = os.path.join(output_dir, "vectors.npy")
    metadata_path = os.path.join(output_dir, "metadata.json")

    if os.path.exists(vectors_path):
        old_vectors = np.load(vectors_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            old_metadata = json.load(f)
    else:
        old_vectors = np.array([], dtype=np.float32).reshape(0, EMBED_DIM)
        old_metadata = []

    # 构建新子块的检索文本
    search_texts = []
    new_metadata = []
    for fc in new_fine_chunks:
        father_id = fc.get("father_chunk_id", "")
        father_data = father_map.get(father_id)
        father_text = father_text_map.get(father_id)
        search_text = build_search_text(fc, father_data, father_text)
        search_texts.append(search_text)
        new_metadata.append({
            "fine_global_index": fc.get("fine_global_index"),
            "fine_local_index": fc.get("fine_local_index"),
            "father_chunk_id": father_id,
            "file_name": fc.get("_file_name", ""),
            "actual_length": fc.get("actual_length", 0),
            "length_unit": fc.get("length_unit", "token"),
            "content": fc.get("content", "")[:2000],
        })

    # 向量化新子块
    new_vectors = get_embeddings(search_texts, batch_size=batch_size)
    new_vectors_arr = np.array(new_vectors, dtype=np.float32)

    # 拼接
    all_vectors = np.vstack([old_vectors, new_vectors_arr]) if len(old_vectors) > 0 else new_vectors_arr
    all_metadata = old_metadata + new_metadata

    # 保存
    np.save(vectors_path, all_vectors)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    print(f"✅ 增量更新完成，新增 {len(new_fine_chunks)} 条，总计 {len(all_metadata)} 条")
    return len(new_fine_chunks)


# ===================== 【入口】 =====================
if __name__ == "__main__":
    build_index()
