"""
test_design_chunker.py - 批量处理 gen 目录下所有 JSON 文件
使用 design_chunker 生成分块结果，保存到 case/gen/ 目录
输出文件命名: design_{原文件名去text_前缀}_{hash}.json
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import uuid
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from rag.category_chunk.design_chunker import design_chunk, flatten_for_retrieval

GEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case", "gen")


def get_source_files():
    """获取 gen 目录下所有 text_*.json 文件"""
    return sorted([
        f for f in os.listdir(GEN_DIR)
        if f.startswith("text_") and f.endswith(".json")
    ])


def process_file(fname: str):
    """处理单个 JSON 文件，运行 design_chunker，保存结果"""
    fpath = os.path.join(GEN_DIR, fname)

    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        logger.warning(f"  跳过（JSON格式损坏）: {fname} - {e}")
        return None

    elements = data.get("elements", [])
    file_name = data.get("file_name", "unknown")
    file_type = data.get("file_type", "unknown")

    if not elements:
        logger.warning(f"  跳过（无元素）: {fname}")
        return None

    # 提取原始文件名部分（去掉 text_ 前缀和 _hash.json 后缀）
    base = fname
    if base.startswith("text_"):
        base = base[5:]
    parts = base.rsplit("_", 1)
    if len(parts) == 2:
        name_type_part = parts[0]
    else:
        name_type_part = base.rsplit(".", 1)[0]

    # 运行 design_chunker
    result = design_chunk(elements)

    # 展平为检索块
    flat_chunks = flatten_for_retrieval(result, include_parent_context=True)

    # 构建输出
    output = {
        "source_file": file_name,
        "source_type": file_type,
        "method": "design_chunker",
        "stats": result.get("stats", {}),
        "toc": result.get("toc", []),
        "parents": result.get("parents", []),
        "sub_chunks": result.get("sub_chunks", []),
        "flat_search_chunks": flat_chunks,
    }

    # 保存
    hash_code = uuid.uuid4().hex[:8]
    out_filename = f"design_{name_type_part}_{hash_code}.json"
    out_path = os.path.join(GEN_DIR, out_filename)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return output


def main():
    print(f"\n{'='*60}")
    print(f"  Design Chunker 批量处理")
    print(f"  输入目录: {GEN_DIR}")
    print(f"  输出目录: {GEN_DIR}")
    print(f"  文件命名: design_*.json")
    print(f"{'='*60}\n")

    source_files = get_source_files()
    print(f"发现 {len(source_files)} 个源文件\n")

    processed = 0
    total_parents = 0
    total_subs = 0

    for i, fname in enumerate(source_files, 1):
        print(f"[{i}/{len(source_files)}] 处理: {fname}")

        result = process_file(fname)
        if result is None:
            print(f"       跳过（无效文件）\n")
            continue

        processed += 1
        stats = result["stats"]
        n_parents = stats.get("total_parents", 0)
        n_subs = stats.get("total_sub_chunks", 0)
        total_parents += n_parents
        total_subs += n_subs

        print(f"       父块: {n_parents}  子块: {n_subs}  总字符: {stats.get('total_chars', 0)}")

        # 首块预览
        subs = result.get("sub_chunks", [])
        if subs:
            preview = subs[0]["content"][:80].replace("\n", " ")
            print(f"       首块预览: {preview}...")
        print()

    print(f"\n{'='*60}")
    print(f"  汇总统计")
    print(f"{'='*60}")
    print(f"  处理文件数:     {processed}")
    print(f"  总父块数:       {total_parents}")
    print(f"  总子块数:       {total_subs}")
    print(f"  输出目录:       {GEN_DIR}")
    print(f"  文件命名:       design_*.json")
    print()


if __name__ == "__main__":
    main()
