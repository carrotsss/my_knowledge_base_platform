"""
batch_chunk_v3.py - 批量分块处理脚本（v3）

读取 parsed/v2 目录下的 text_parser 解析结果 JSON 文件，
分别通过 gen_design_chunker / gen_hierarchy_chunker / gen_semantic_chunker
三种分块器处理，输出到 chunked/v3 目录。

输出目录结构：
  chunked/v3/
    {doc_name}/
      design_father_chunk/        # design 父块 JSON
      design_father_chunk_text/   # design 父块纯检索文本
      design_fine_chunk/          # design 细粒度子块 + index.json
      hierarchy_father_chunk/
      hierarchy_father_chunk_text/
      hierarchy_fine_chunk/
      semantic_father_chunk/
      semantic_father_chunk_text/
      semantic_fine_chunk/

用法：
  python batch_chunk_v3.py
"""

import json
import os
import sys
import time
import shutil

# ===================== 【路径配置】 =====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 输入目录：parsed/v2（text_parser.py 解析结果）
INPUT_DIR = os.path.join(SCRIPT_DIR, "parsed", "v2")
# 输出根目录：chunked/v3
OUTPUT_ROOT = os.path.join(SCRIPT_DIR, "chunked", "v3")

# 添加 category_chunk 到 sys.path（导入 gen_*_chunker 模块）
# SCRIPT_DIR = rag/case/gen → category_chunk = rag/category_chunk
CATEGORY_CHUNK_DIR = os.path.join(os.path.dirname(os.path.dirname(SCRIPT_DIR)), "category_chunk")
if CATEGORY_CHUNK_DIR not in sys.path:
    sys.path.insert(0, CATEGORY_CHUNK_DIR)

# 添加 rag 根目录到 sys.path（llm_client 依赖）
# SCRIPT_DIR = rag/case/gen → rag = 上两级
RAG_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if RAG_DIR not in sys.path:
    sys.path.insert(0, RAG_DIR)

# 导入三个分块器
import gen_design_chunker
import gen_hierarchy_chunker
import gen_semantic_chunker

# ===================== 【超大内容处理】 =====================
# 单个元素最大字符数（超过则截断，防止细粒度分块极慢）
MAX_ELEMENT_CONTENT_LENGTH = 10000


def truncate_large_elements(data, max_length: int = MAX_ELEMENT_CONTENT_LENGTH):
    """
    截断过大的元素内容，防止细粒度分块极慢

    Args:
        data: 解析后的JSON数据（dict或list）
        max_length: 单个元素最大字符数

    Returns:
        处理后的数据（深拷贝，不影响原始数据）
    """
    import copy
    data_copy = copy.deepcopy(data)

    elements = data_copy.get("elements", []) if isinstance(data_copy, dict) else data_copy
    truncated_count = 0

    for elem in elements:
        content = elem.get("content", "")
        if len(content) > max_length:
            elem["content"] = content[:max_length] + "..."
            elem["_truncated"] = True
            truncated_count += 1

    if truncated_count > 0:
        print(f"   ⚠️ 已截断 {truncated_count} 个超大元素（>{max_length}字符）")

    return data_copy


def get_doc_base_name(filename: str) -> str:
    """
    从 parsed JSON 文件名提取文档基础名

    text_0.周例会议程_1月5日__pdf_30425172.json → 0.周例会议程_1月5日__pdf
    """
    name = filename
    if name.startswith("text_"):
        name = name[5:]
    # 移除末尾的 _{8位随机码}.json
    if "_" in name:
        base, ext = os.path.splitext(name)
        parts = base.rsplit("_", 1)
        if len(parts) == 2 and len(parts[1]) == 8 and all(c in "0123456789abcdef" for c in parts[1]):
            name = parts[0]
    return name


def configure_design_output(doc_output_dir: str):
    """配置 design_chunker 输出路径"""
    gen_design_chunker.OUTPUT_FOLDER = os.path.join(doc_output_dir, "design_father_chunk")
    gen_design_chunker.FATHER_TEXT_FOLDER = os.path.join(doc_output_dir, "design_father_chunk_text")
    gen_design_chunker.FINE_OUTPUT_FOLDER = os.path.join(doc_output_dir, "design_fine_chunk")


def configure_hierarchy_output(doc_output_dir: str):
    """配置 hierarchy_chunker 输出路径"""
    gen_hierarchy_chunker.OUTPUT_FOLDER = os.path.join(doc_output_dir, "hierarchy_father_chunk")
    gen_hierarchy_chunker.FATHER_TEXT_FOLDER = os.path.join(doc_output_dir, "hierarchy_father_chunk_text")
    gen_hierarchy_chunker.FINE_OUTPUT_FOLDER = os.path.join(doc_output_dir, "hierarchy_fine_chunk")


def configure_semantic_output(doc_output_dir: str):
    """配置 semantic_chunker 输出路径"""
    gen_semantic_chunker.OUTPUT_FOLDER = os.path.join(doc_output_dir, "semantic_father_chunk")
    gen_semantic_chunker.FATHER_TEXT_FOLDER = os.path.join(doc_output_dir, "semantic_father_chunk_text")
    gen_semantic_chunker.FINE_OUTPUT_FOLDER = os.path.join(doc_output_dir, "semantic_fine_chunk")


def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"❌ 输入目录不存在: {INPUT_DIR}")
        print(f"   请先通过 text_parser.py 生成解析结果到 parsed/v2")
        sys.exit(1)

    input_files = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".json")
    ])

    if not input_files:
        print(f"❌ 输入目录无 JSON 文件: {INPUT_DIR}")
        sys.exit(1)

    print(f"{'=' * 60}")
    print(f"📦 批量分块处理 (v3)")
    print(f"{'=' * 60}")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print(f"输入文件: {len(input_files)} 个")
    print(f"分块器:   design / hierarchy / semantic")
    print()

    # 清理输出目录旧文件
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    t0 = time.time()
    success_count = 0
    fail_count = 0
    total_design = 0
    total_hierarchy = 0
    total_semantic = 0

    for idx, filename in enumerate(input_files):
        file_path = os.path.join(INPUT_DIR, filename)
        doc_name = get_doc_base_name(filename)
        doc_output_dir = os.path.join(OUTPUT_ROOT, doc_name)
        os.makedirs(doc_output_dir, exist_ok=True)

        print(f"\n{'─' * 50}")
        print(f"[{idx + 1}/{len(input_files)}] 📄 {filename}")
        print(f"   文档名: {doc_name}")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            elem_count = len(data.get("elements", [])) if isinstance(data, dict) else len(data)
            print(f"   元素数: {elem_count}")

            # 截断超大元素，防止细粒度分块极慢
            data = truncate_large_elements(data)

            # 1. Design chunker
            print(f"   🔹 design_chunker...")
            try:
                configure_design_output(doc_output_dir)
                gen_design_chunker.run_process(data)
                # 统计生成的父块数
                design_dir = os.path.join(doc_output_dir, "design_father_chunk")
                n = len([f for f in os.listdir(design_dir) if f.endswith(".json")]) if os.path.isdir(design_dir) else 0
                total_design += n
                print(f"   ✅ design: {n} 个父块")
            except Exception as e:
                print(f"   ❌ design 失败: {e}")

            # 2. Hierarchy chunker
            print(f"   🔹 hierarchy_chunker...")
            try:
                configure_hierarchy_output(doc_output_dir)
                gen_hierarchy_chunker.run_process(data)
                hierarchy_dir = os.path.join(doc_output_dir, "hierarchy_father_chunk")
                n = len([f for f in os.listdir(hierarchy_dir) if f.endswith(".json")]) if os.path.isdir(hierarchy_dir) else 0
                total_hierarchy += n
                print(f"   ✅ hierarchy: {n} 个父块")
            except Exception as e:
                print(f"   ❌ hierarchy 失败: {e}")

            # 3. Semantic chunker
            print(f"   🔹 semantic_chunker...")
            try:
                configure_semantic_output(doc_output_dir)
                gen_semantic_chunker.run_process(data)
                semantic_dir = os.path.join(doc_output_dir, "semantic_father_chunk")
                n = len([f for f in os.listdir(semantic_dir) if f.endswith(".json")]) if os.path.isdir(semantic_dir) else 0
                total_semantic += n
                print(f"   ✅ semantic: {n} 个父块")
            except Exception as e:
                print(f"   ❌ semantic 失败: {e}")

            success_count += 1

        except Exception as e:
            print(f"   ❌ 文件处理失败: {e}")
            fail_count += 1

    elapsed = round(time.time() - t0, 1)

    print(f"\n{'=' * 60}")
    print(f"📊 批量分块完成")
    print(f"{'=' * 60}")
    print(f"  总文件数: {len(input_files)}")
    print(f"  成功: {success_count}, 失败: {fail_count}")
    print(f"  design 父块总计: {total_design}")
    print(f"  hierarchy 父块总计: {total_hierarchy}")
    print(f"  semantic 父块总计: {total_semantic}")
    print(f"  总耗时: {elapsed}s")
    print(f"  输出目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
