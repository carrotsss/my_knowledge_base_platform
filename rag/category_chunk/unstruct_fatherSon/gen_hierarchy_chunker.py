"""
gen_hierarchy_chunker.py - 基于 unstructured 解析格式的标题层级父子块分块器

思路参考 gen_father_chunk.py，但基于 unstructured 解析输出的元素 JSON 实现完整流水线：
  1. 读取 unstructured 解析 JSON（elements 列表）
  2. 过滤无用元素（page_header/page_footer/page_number）
  3. 层级分块策略（复用 hierarchy_chunker 的核心逻辑）：
     - 检测标题级别（基于编号模式 + 文本长度启发式）
     - 按标题切分为 sections（每个 title 开启新 section）
     - 每个 section = 一个父块候选
  4. 输出流水线：父块合并 → LLM 摘要 → 细粒度子块 → 文件导出 + 索引

与 gen_father_chunk / gen_design_chunker 的区别：
  - gen_father_chunk：任何 title 元素都作为分界，不区分层级
  - gen_design_chunker：只有匹配严格编号模式的 title 才作为分界
  - gen_hierarchy_chunker：所有 title 元素都作为分界，并检测层级（1/2/3）
  - 输入格式：unstructured elements（非 MinerU content_list_v2）
  - 完全独立实现，不依赖 gen_father_chunk

多路召回设计：
  - 路径1: 父块直接 BM25 检索
  - 路径2: 父块摘要 → 向量检索 / rerank
  - 路径3: 512 子块 → BM25/向量/知识图谱检索 → 回溯父块

用法：
  python gen_hierarchy_chunker.py <unstructured_elements.json>
"""

import json
import os
import sys
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# ===================== 【从 hierarchy_chunker 导入层级分块核心逻辑】 =====================
from hierarchy_chunker import (
    _detect_title_levels,
    _split_into_sections,
)

# ===================== 【从共享工具导入输出流水线】 =====================
from gen_chunk_utils import (
    FILTER_ELEMENT_TYPES,
    MIN_CHUNK_MERGE_THRESHOLD,
    FINE_CHUNK_TARGET_LENGTH,
    run_output_pipeline,
)

# ===================== 【输出目录配置】 =====================
OUTPUT_FOLDER = "hierarchy_father_chunk"
FATHER_TEXT_FOLDER = "hierarchy_father_chunk_text"
FINE_OUTPUT_FOLDER = "hierarchy_fine_chunk"


# ===================== 【层级分块核心 - 标题级别检测 + 章节切分】 =====================

def hierarchy_split_elements(elements: List[Dict]) -> List[List[Dict]]:
    """
    将 unstructured 元素按标题层级分组

    复用 hierarchy_chunker 的层级切分策略：
      1. 检测标题级别（基于编号模式 + 文本长度启发式）
      2. 按标题切分为 sections（每个 title 开启新 section）

    Returns:
        分组后的元素列表（每组 = 一个标题下的内容/父块候选）
    """
    if not elements:
        return []

    # Step 1: 检测标题级别
    titled = _detect_title_levels(elements)

    # Step 2: 按标题切分为 sections
    sections = _split_into_sections(titled)

    # 将 sections 转换为 groups
    groups = [sec["elements"] for sec in sections if sec["elements"]]

    return groups


# ===================== 【主流程】 =====================

def run_process(raw_data):
    """
    gen_hierarchy_chunker 主流程

    读取 unstructured JSON → 过滤 → 层级分块 → 输出流水线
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

    # 3. 层级分块 → 得到预分组（按标题层级切分的章节）
    groups = hierarchy_split_elements(elements)
    print(f"✅ 层级分块: {len(elements)} 个元素 → {len(groups)} 个层级块")

    # 4. 进入输出流水线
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
        print("用法: python gen_hierarchy_chunker.py <unstructured_elements.json>")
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
