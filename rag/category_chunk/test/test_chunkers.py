"""
test_chunkers.py - 随机抽取10个JSON文件，测试 semantic_chunker 和 hierarchy_chunker
结果保存到 gen/chunked/ 子目录
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import random
import uuid
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from rag.parse.semantic_chunker import semantic_chunk
from rag.parse.hierarchy_chunker import hierarchy_chunk, flatten_to_search_chunks

GEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case", "gen")
OUTPUT_DIR = os.path.join(GEN_DIR, "chunked")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def pick_random_files(n=10):
    """从 gen 目录随机抽取 n 个 text_*.json 文件"""
    all_files = [
        f for f in os.listdir(GEN_DIR)
        if f.startswith("text_") and f.endswith(".json")
    ]
    if len(all_files) <= n:
        return all_files
    return random.sample(all_files, n)


def process_file(json_path: str):
    """处理单个 JSON 文件，分别运行两种分块器，保存结果"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        logger.warning(f"  跳过（JSON格式损坏）: {os.path.basename(json_path)} - {e}")
        return None, None

    elements = data.get("elements", [])
    file_name = data.get("file_name", "unknown")
    file_type = data.get("file_type", "unknown")

    if not elements:
        logger.warning(f"  跳过（无元素）: {os.path.basename(json_path)}")
        return None, None

    # 提取原始文件名（去掉 text_ 前缀和 _类型_hash.json 后缀）
    # 原始命名: text_{safe_name}_{safe_type}_{hash}.json
    base = os.path.basename(json_path)
    # 去掉 text_ 前缀
    if base.startswith("text_"):
        base = base[5:]
    # 去掉最后的 _hash.json，取中间部分
    parts = base.rsplit("_", 1)
    if len(parts) == 2:
        name_type_part = parts[0]  # 文件名_类型
    else:
        name_type_part = base.rsplit(".", 1)[0]

    hash_code = uuid.uuid4().hex[:8]

    # ===================== 方法一：semantic_chunker =====================
    sem_chunks = semantic_chunk(elements, target_chars=1500, max_chars=3000, min_chunk_chars=100)

    sem_result = {
        "source_file": file_name,
        "source_type": file_type,
        "method": "semantic_chunker",
        "total_chunks": len(sem_chunks),
        "chunks": sem_chunks,
    }

    sem_filename = f"semantic_{name_type_part}_{hash_code}.json"
    sem_path = os.path.join(OUTPUT_DIR, sem_filename)
    with open(sem_path, "w", encoding="utf-8") as f:
        json.dump(sem_result, f, ensure_ascii=False, indent=2)

    # ===================== 方法二：hierarchy_chunker =====================
    hier_result_raw = hierarchy_chunk(elements, child_target_chars=800, child_max_chars=1500)

    # 展平为检索块
    flat_chunks = flatten_to_search_chunks(hier_result_raw, include_parent_title=True)

    hier_result = {
        "source_file": file_name,
        "source_type": file_type,
        "method": "hierarchy_chunker",
        "stats": hier_result_raw.get("stats", {}),
        "parents": hier_result_raw.get("parents", []),
        "children": hier_result_raw.get("children", []),
        "flat_search_chunks": flat_chunks,
    }

    hier_filename = f"hierarchy_{name_type_part}_{hash_code}.json"
    hier_path = os.path.join(OUTPUT_DIR, hier_filename)
    with open(hier_path, "w", encoding="utf-8") as f:
        json.dump(hier_result, f, ensure_ascii=False, indent=2)

    return sem_chunks, hier_result_raw


def main():
    print(f"\n{'='*60}")
    print(f"  分块器测试：随机抽取 10 个 JSON 文件")
    print(f"  输入目录: {GEN_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    selected = pick_random_files(15)  # 多抽几个以防有损坏文件
    print(f"随机抽取的文件（最多处理10个有效文件）:\n")
    for i, f in enumerate(selected, 1):
        print(f"  {i:2d}. {f}")
    print()

    processed = 0
    total_sem = 0
    total_hier_parents = 0
    total_hier_children = 0

    for fname in selected:
        if processed >= 10:
            break
        fpath = os.path.join(GEN_DIR, fname)
        print(f"[{processed+1}/10] 处理: {fname}")

        sem_chunks, hier_result = process_file(fpath)

        if sem_chunks is None:
            print(f"       跳过（无效文件）")
            print()
            continue

        processed += 1

        n_sem = len(sem_chunks)
        n_parents = hier_result["stats"].get("total_parents", 0)
        n_children = hier_result["stats"].get("total_children", 0)

        total_sem += n_sem
        total_hier_parents += n_parents
        total_hier_children += n_children

        print(f"       semantic: {n_sem} 块")
        print(f"       hierarchy: {n_parents} 父块 / {n_children} 子块")

        # 打印第一个 semantic 块预览
        if sem_chunks:
            preview = sem_chunks[0]["content"][:80].replace("\n", " ")
            print(f"       首块预览: {preview}...")
        print()

    print(f"\n{'='*60}")
    print(f"  汇总统计")
    print(f"{'='*60}")
    print(f"  处理文件数:        {processed}")
    print(f"  semantic 总块数:   {total_sem}")
    print(f"  hierarchy 父块数:  {total_hier_parents}")
    print(f"  hierarchy 子块数:  {total_hier_children}")
    print(f"  输出目录:          {OUTPUT_DIR}")
    print(f"  文件命名:          semantic_*.json / hierarchy_*.json")
    print()


if __name__ == "__main__":
    main()
