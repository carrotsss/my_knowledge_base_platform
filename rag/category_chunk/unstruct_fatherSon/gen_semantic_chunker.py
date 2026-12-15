"""
gen_semantic_chunker.py - 基于 unstructured 解析格式的语义相关块父子块分块器

思路参考 gen_father_chunk.py，但基于 unstructured 解析输出的元素 JSON 实现完整流水线：
  1. 读取 unstructured 解析 JSON（elements 列表）
  2. 过滤无用元素（page_header/page_footer/page_number）
  3. 语义分块策略（复用 semantic_chunker 的核心逻辑）：
     - 合并被 PDF 排版拆断的连续短 title
     - 区分真标题 vs 假标题（编号模式 + 短文本启发式）
     - 按真标题 + 强边界（table/image）预分组
     - 合并过小的相邻组
     - 切分过大的组（基于语义相似度）
     - 最终合并确保无碎片
  4. 输出流水线：父块合并 → LLM 摘要 → 细粒度子块 → 文件导出 + 索引

与 gen_father_chunk 的区别：
  - 输入格式：unstructured elements（非 MinerU content_list_v2）
  - 分块策略：基于语义关联度分组（非简单按标题切分）
  - 完全独立实现，不依赖 gen_father_chunk

多路召回设计：
  - 路径1: 父块直接 BM25 检索
  - 路径2: 父块摘要 → 向量检索 / rerank
  - 路径3: 512 子块 → BM25/向量/知识图谱检索 → 回溯父块

用法：
  python gen_semantic_chunker.py <unstructured_elements.json>
"""

import json
import os
import sys
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# ===================== 【从 semantic_chunker 导入语义分块核心逻辑】 =====================
from semantic_chunker import (
    _merge_broken_titles,
    _mark_real_titles,
    _pre_group_by_boundaries,
    _merge_small_groups,
    _split_large_groups,
    _merge_undersized_chunks,
    _add_chunk_summaries,
    _build_output_chunks,
    DEFAULT_TARGET_CHARS,
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHUNK_CHARS,
)

# ===================== 【从共享工具导入输出流水线】 =====================
from gen_chunk_utils import (
    FILTER_ELEMENT_TYPES,
    MIN_CHUNK_MERGE_THRESHOLD,
    FINE_CHUNK_TARGET_LENGTH,
    run_output_pipeline,
)

# ===================== 【语义块特有配置】 =====================
SEMANTIC_TARGET_CHARS = DEFAULT_TARGET_CHARS
SEMANTIC_MAX_CHARS = DEFAULT_MAX_CHARS
SEMANTIC_MIN_CHUNK_CHARS = DEFAULT_MIN_CHUNK_CHARS

# ===================== 【输出目录配置】 =====================
OUTPUT_FOLDER = "semantic_father_chunk"
FATHER_TEXT_FOLDER = "semantic_father_chunk_text"
FINE_OUTPUT_FOLDER = "semantic_fine_chunk"


# ===================== 【语义分块核心 - 适配 unstructured 元素】 =====================

def semantic_split_elements(elements: List[Dict]) -> List[List[Dict]]:
    """
    将 unstructured 元素按语义关联度分组

    复用 semantic_chunker 的完整分组策略：
      1. 合并被 PDF 排版拆断的连续短 title
      2. 标记真标题 vs 假标题
      3. 按真标题 + 强边界预分组
      4. 合并过小的相邻组
      5. 切分过大的组（基于语义相似度）
      6. 最终合并确保无碎片

    Returns:
        分组后的元素列表（每组 = 一个父块候选）
    """
    if not elements:
        return []

    # Step 1: 合并断行 title
    merged = _merge_broken_titles(elements)

    # Step 2: 标记真标题
    marked = _mark_real_titles(merged)

    # Step 3: 按真标题 + 强边界预分组
    groups = _pre_group_by_boundaries(marked)

    # Step 4: 合并过小的相邻组
    groups = _merge_small_groups(groups, SEMANTIC_TARGET_CHARS, SEMANTIC_MIN_CHUNK_CHARS)

    # Step 5: 切分过大的组
    groups = _split_large_groups(groups, SEMANTIC_MAX_CHARS, 0.10)

    # Step 6: 最终合并确保无碎片
    groups = _merge_undersized_chunks(groups, SEMANTIC_MIN_CHUNK_CHARS)

    return groups


def add_group_summaries(groups: List[List[Dict]]) -> List[List[Dict]]:
    """
    为每个语义组生成 LLM 摘要，并将摘要作为特殊元素插入组首

    摘要元素格式:
        {"type": "summary", "content": "摘要文本"}

    这样摘要会随父块一起进入输出流水线，被包含在最终 JSON 中。
    """
    # 先构建临时 chunks 以复用 semantic_chunker 的摘要逻辑
    temp_chunks = _build_output_chunks(groups)
    summarized = _add_chunk_summaries(temp_chunks)

    # 将摘要作为特殊元素插入各组开头
    result = []
    for idx, group in enumerate(groups):
        summary_text = summarized[idx].get("summary", "") if idx < len(summarized) else ""
        if summary_text:
            summary_elem = {
                "type": "summary",
                "content": summary_text,
            }
            result.append([summary_elem] + group)
        else:
            result.append(group)

    return result


# ===================== 【主流程】 =====================

def run_process(raw_data):
    """
    gen_semantic_chunker 主流程

    读取 unstructured JSON → 过滤 → 语义分块 → 输出流水线
    """
    # 1. 解析输入（支持纯元素列表 或 含 elements 字段的对象）
    if isinstance(raw_data, list):
        elements = raw_data
    elif isinstance(raw_data, dict) and "elements" in raw_data:
        elements = raw_data["elements"]
    else:
        print("❌ JSON 格式不支持，需要元素列表或含 elements 字段的对象")
        return

    # 2. 过滤无用元素
    elements = [e for e in elements
                if e.get("type") not in FILTER_ELEMENT_TYPES
                and e.get("content", "").strip()]

    if not elements:
        print("⚠️ 无有效文档内容")
        return

    print(f"📊 过滤后元素数: {len(elements)}")

    # 3. 语义分块 → 得到预分组
    groups = semantic_split_elements(elements)
    print(f"✅ 语义分组: {len(elements)} 个元素 → {len(groups)} 个语义块")

    # 4. 为每个语义块生成 LLM 摘要
    groups = add_group_summaries(groups)
    print(f"✅ 语义摘要: 已为 {len(groups)} 个语义块生成摘要")

    # 5. 进入输出流水线
    run_output_pipeline(
        elements, groups,
        output_folder=OUTPUT_FOLDER,
        father_text_folder=FATHER_TEXT_FOLDER,
        fine_output_folder=FINE_OUTPUT_FOLDER,
        min_merge_threshold=MIN_CHUNK_MERGE_THRESHOLD,
        fine_target_length=FINE_CHUNK_TARGET_LENGTH,
    )


# ===================== 【命令行入口】 =====================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python gen_semantic_chunker.py <unstructured_elements.json>")
        print("  JSON 格式: unstructured 解析输出的 elements 列表")
        sys.exit(0)

    file_path = sys.argv[1]
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"📂 读取文件：{file_path}")
        run_process(data)
    except FileNotFoundError:
        print(f"❌ 文件不存在：{file_path}")
    except json.JSONDecodeError:
        print(f"❌ JSON格式错误：{file_path}")
    except Exception as e:
        print(f"❌ 运行异常：{str(e)}")
