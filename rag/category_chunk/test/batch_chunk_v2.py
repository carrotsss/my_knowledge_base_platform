"""
batch_chunk_v2.py - 批量分块处理脚本

读取 rag/case/gen/parsed/v2 目录下的所有解析结果 JSON 文件，
分别用三种分块器处理：
  1. design_chunker   - 基于文档目录结构的父子块
  2. hierarchy_chunker - 标题层级父子块组装
  3. semantic_chunker  - 语义相关块组装

结果保存到 rag/case/gen/chunked/v2 目录
"""

import os
import sys
import json
import uuid
import time
import logging

# 上溯到项目根目录
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _project_root)

from rag.category_chunk.design_chunker import design_chunk, flatten_for_retrieval
from rag.category_chunk.hierarchy_chunker import hierarchy_chunk, flatten_to_search_chunks
from rag.category_chunk.semantic_chunker import semantic_chunk

# ===================== 【配置】 =====================
INPUT_DIR = os.path.join(os.path.dirname(__file__), "parsed", "v2")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "chunked", "v2")

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def extract_name_type(json_path: str) -> str:
    """从 JSON 文件名中提取 name_type 部分（去掉 text_ 前缀和 _hash.json 后缀）"""
    base = os.path.basename(json_path)
    if base.startswith("text_"):
        base = base[5:]
    parts = base.rsplit("_", 1)
    if len(parts) == 2:
        return parts[0]
    return base.rsplit(".", 1)[0]


def process_file(json_path: str, output_dir: str) -> dict:
    """
    处理单个 JSON 文件，分别运行三种分块器，保存结果

    Returns:
        {"design": {...}, "hierarchy": {...}, "semantic": {...}} 或错误信息
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return {"error": f"JSON格式损坏: {e}"}

    elements = data.get("elements", [])
    file_name = data.get("file_name", "unknown")
    file_type = data.get("file_type", "unknown")

    if not elements:
        return {"error": "无元素"}

    name_type = extract_name_type(json_path)
    hash_code = uuid.uuid4().hex[:8]
    results = {}

    # ===================== 1. design_chunker =====================
    try:
        design_raw = design_chunk(elements)
        flat_chunks = flatten_for_retrieval(design_raw)

        design_result = {
            "source_file": file_name,
            "source_type": file_type,
            "method": "design_chunker",
            "stats": design_raw.get("stats", {}),
            "toc": design_raw.get("toc", []),
            "parents": design_raw.get("parents", []),
            "sub_chunks": design_raw.get("sub_chunks", []),
            "flat_search_chunks": flat_chunks,
        }

        design_path = os.path.join(output_dir, f"design_{name_type}_{hash_code}.json")
        with open(design_path, "w", encoding="utf-8") as f:
            json.dump(design_result, f, ensure_ascii=False, indent=2)

        results["design"] = {
            "parents": len(design_raw.get("parents", [])),
            "sub_chunks": len(design_raw.get("sub_chunks", [])),
            "flat_chunks": len(flat_chunks),
        }
    except Exception as e:
        results["design"] = {"error": str(e)}

    # ===================== 2. hierarchy_chunker =====================
    try:
        hier_raw = hierarchy_chunk(elements)
        flat_chunks = flatten_to_search_chunks(hier_raw, include_parent_title=True)

        hier_result = {
            "source_file": file_name,
            "source_type": file_type,
            "method": "hierarchy_chunker",
            "stats": hier_raw.get("stats", {}),
            "parents": hier_raw.get("parents", []),
            "children": hier_raw.get("children", []),
            "flat_search_chunks": flat_chunks,
        }

        hier_path = os.path.join(output_dir, f"hierarchy_{name_type}_{hash_code}.json")
        with open(hier_path, "w", encoding="utf-8") as f:
            json.dump(hier_result, f, ensure_ascii=False, indent=2)

        results["hierarchy"] = {
            "parents": hier_raw.get("stats", {}).get("total_parents", 0),
            "children": hier_raw.get("stats", {}).get("total_children", 0),
            "flat_chunks": len(flat_chunks),
        }
    except Exception as e:
        results["hierarchy"] = {"error": str(e)}

    # ===================== 3. semantic_chunker =====================
    try:
        sem_chunks = semantic_chunk(elements, target_chars=1500, max_chars=3000, min_chunk_chars=100)

        sem_result = {
            "source_file": file_name,
            "source_type": file_type,
            "method": "semantic_chunker",
            "total_chunks": len(sem_chunks),
            "chunks": sem_chunks,
        }

        sem_path = os.path.join(output_dir, f"semantic_{name_type}_{hash_code}.json")
        with open(sem_path, "w", encoding="utf-8") as f:
            json.dump(sem_result, f, ensure_ascii=False, indent=2)

        results["semantic"] = {"chunks": len(sem_chunks)}
    except Exception as e:
        results["semantic"] = {"error": str(e)}

    return results


def main():
    # 清理输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    old_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.json')]
    for f in old_files:
        os.remove(os.path.join(OUTPUT_DIR, f))
    if old_files:
        print(f"🧹 已清理输出目录 {len(old_files)} 个旧文件")

    # 收集输入文件
    input_files = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.startswith("text_") and f.endswith(".json")
    ])

    print(f"\n{'='*60}")
    print(f"  批量分块处理 - 三种分块器对比")
    print(f"{'='*60}")
    print(f"  输入目录: {os.path.abspath(INPUT_DIR)}")
    print(f"  输出目录: {os.path.abspath(OUTPUT_DIR)}")
    print(f"  输入文件: {len(input_files)} 个")
    print(f"  每个文件生成 3 个JSON（design/hierarchy/semantic）")
    print(f"{'='*60}\n")

    if not input_files:
        print("❌ 输入目录无文件")
        return

    # 逐个处理
    total = len(input_files)
    success_count = 0
    fail_count = 0
    stats = {"design": [], "hierarchy": [], "semantic": []}

    t_start = time.time()

    for idx, fname in enumerate(input_files, 1):
        fpath = os.path.join(INPUT_DIR, fname)
        print(f"[{idx}/{total}] 📄 {fname}")

        t0 = time.time()
        results = process_file(fpath, OUTPUT_DIR)
        elapsed = round(time.time() - t0, 2)

        if "error" in results:
            print(f"       ❌ 失败: {results['error']} | 耗时 {elapsed}s")
            fail_count += 1
            continue

        success_count += 1

        # 打印各分块器结果
        for method in ["design", "hierarchy", "semantic"]:
            info = results.get(method, {})
            if "error" in info:
                print(f"       ⚠️  {method}: 错误 - {info['error']}")
                stats[method].append({"file": fname, "error": info["error"]})
            else:
                stats[method].append({"file": fname, **info})
                if method == "design":
                    print(f"       📐 design: {info.get('parents', 0)} 父块 / {info.get('sub_chunks', 0)} 子块 / {info.get('flat_chunks', 0)} 检索块")
                elif method == "hierarchy":
                    print(f"       🏗️  hierarchy: {info.get('parents', 0)} 父块 / {info.get('children', 0)} 子块 / {info.get('flat_chunks', 0)} 检索块")
                elif method == "semantic":
                    print(f"       🧩 semantic: {info.get('chunks', 0)} 语义块")

        print(f"       ⏱️  耗时 {elapsed}s\n")

    total_time = round(time.time() - t_start, 1)

    # 汇总
    print(f"\n{'='*60}")
    print(f"  汇总统计")
    print(f"{'='*60}")
    print(f"  处理文件: {success_count} 成功 / {fail_count} 失败")
    print(f"  总耗时:   {total_time}s")
    print(f"  输出文件: {len(os.listdir(OUTPUT_DIR))} 个JSON")
    print()

    # 各分块器统计
    for method in ["design", "hierarchy", "semantic"]:
        items = stats[method]
        errors = [i for i in items if "error" in i]
        if method == "design":
            total_parents = sum(i.get("parents", 0) for i in items if "error" not in i)
            total_subs = sum(i.get("sub_chunks", 0) for i in items if "error" not in i)
            total_flat = sum(i.get("flat_chunks", 0) for i in items if "error" not in i)
            print(f"  📐 design_chunker:")
            print(f"     总父块: {total_parents} | 总子块: {total_subs} | 总检索块: {total_flat}")
        elif method == "hierarchy":
            total_parents = sum(i.get("parents", 0) for i in items if "error" not in i)
            total_children = sum(i.get("children", 0) for i in items if "error" not in i)
            total_flat = sum(i.get("flat_chunks", 0) for i in items if "error" not in i)
            print(f"  🏗️  hierarchy_chunker:")
            print(f"     总父块: {total_parents} | 总子块: {total_children} | 总检索块: {total_flat}")
        elif method == "semantic":
            total_chunks = sum(i.get("chunks", 0) for i in items if "error" not in i)
            print(f"  🧩 semantic_chunker:")
            print(f"     总语义块: {total_chunks}")
        if errors:
            print(f"     ⚠️  错误: {len(errors)} 个")
            for e in errors:
                print(f"       - {e['file']}: {e['error']}")
    print()


if __name__ == "__main__":
    main()
