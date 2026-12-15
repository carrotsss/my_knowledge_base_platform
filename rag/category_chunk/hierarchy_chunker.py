"""
hierarchy_chunker.py - 标题层级父子块组装器

将 unstructured 解析出的元素按标题层级构建父子关系：
  - title 元素作为父块（parent chunk）
  - title 下的 paragraphs/lists/tables 作为子块（child chunks）
  - 支持多级标题检测（一级标题 / 二级标题 / ...）
  - 子块可独立用于向量检索，检索命中后回溯父块获取完整上下文

用法：
  from rag.parse.hierarchy_chunker import hierarchy_chunk

  # 从 text_parser 的 elements 构建层级块
  result = hierarchy_chunk(elements)

  # 返回结构：
  # {
  #   "parents": [父块列表],
  #   "children": [子块列表，每个包含 parent_id 引用],
  #   "tree": 树形结构（可选）
  # }

  # 也可以直接从文件路径
  result = hierarchy_chunk_from_file("report.pdf", strategy="fast")
"""

import re
import uuid
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# ===================== 【配置】 =====================

# 子块目标字符数（低于此值不切分）
CHILD_TARGET_CHARS = 800

# 子块最大字符数（超过则切分为多个子块）
CHILD_MAX_CHARS = 1500

# 父块最大字符数（超过则截断摘要）
PARENT_MAX_CHARS = 5000

# 标题级别检测：数字编号模式
NUMBERING_PATTERNS = [
    # 一级: "1.", "一、", "第一章", "第1章"
    (r'^(?:\d{1,2}[\.、．]|[一二三四五六七八九十]+[、．]|[第][一二三四五六七八九十\d]+[章节篇部])', 1),
    # 二级: "1.1", "1.1.", "(一)", "（一）"
    (r'^(?:\d{1,2}\.\d{1,2}[\.．\s]?|[（\(][一二三四五六七八九十]+[）\)])', 2),
    # 三级: "1.1.1", "(1)", "①"
    (r'^(?:\d{1,2}\.\d{1,2}\.\d{1,2}[\.．\s]?|[（\(]\d+[）\)]|[①②③④⑤⑥⑦⑧⑨⑩])', 3),
]

# 短文本阈值：超过此长度的"标题"可能实际是段落
MAX_TITLE_LENGTH = 80


# ===================== 【核心函数】 =====================

def hierarchy_chunk(
    elements: List[Dict[str, Any]],
    child_target_chars: int = CHILD_TARGET_CHARS,
    child_max_chars: int = CHILD_MAX_CHARS,
    parent_max_chars: int = PARENT_MAX_CHARS,
) -> Dict[str, Any]:
    """
    将元素列表按标题层级组装成父子块

    Args:
        elements: text_parser 输出的元素列表
        child_target_chars: 子块目标字符数
        child_max_chars: 子块最大字符数
        parent_max_chars: 父块最大字符数

    Returns:
        {
            "parents": [
                {
                    "id": "p_abc123",
                    "title": "一级标题",
                    "level": 1,
                    "content": "父块完整文本（标题+所有子内容摘要）",
                    "child_ids": ["c_def456", "c_ghi789"],
                    "char_count": 1200,
                    "page_range": [1, 5],
                },
                ...
            ],
            "children": [
                {
                    "id": "c_def456",
                    "parent_id": "p_abc123",
                    "title": "所属标题",
                    "content": "子块文本内容",
                    "element_types": ["paragraph", "list"],
                    "char_count": 650,
                    "page": 2,
                },
                ...
            ],
            "stats": {
                "total_parents": 15,
                "total_children": 42,
                "avg_children_per_parent": 2.8,
            }
        }
    """
    if not elements:
        return {"parents": [], "children": [], "stats": {}}

    # 第一步：过滤无用元素
    filtered = [e for e in elements
                if e.get("type") not in {"page_number", "page_header", "page_footer"}
                and e.get("content", "").strip()]

    if not filtered:
        return {"parents": [], "children": [], "stats": {}}

    # 第二步：检测标题级别
    titled_elements = _detect_title_levels(filtered)

    # 第三步：按标题层级切分为 sections
    sections = _split_into_sections(titled_elements)

    # 第四步：为每个 section 生成父块和子块
    parents = []
    children = []

    for section in sections:
        title_text = section["title"]
        title_level = section["level"]
        section_elements = section["elements"]

        # 生成父块 ID
        parent_id = f"p_{uuid.uuid4().hex[:8]}"

        # 计算 section 总字符数
        section_chars = sum(len(e.get("content", "")) for e in section_elements)

        # 生成子块：如果 section 内容过长，切分为多个子块
        section_children = _build_children(
            section_elements,
            parent_id=parent_id,
            title_text=title_text,
            target_chars=child_target_chars,
            max_chars=child_max_chars,
        )

        # 生成父块内容（标题 + 子块摘要）
        parent_content = _build_parent_content(
            title_text=title_text,
            section_elements=section_elements,
            children=section_children,
            max_chars=parent_max_chars,
        )

        # 收集页码
        pages = set()
        for e in section_elements:
            p = e.get("metadata", {}).get("page_number")
            if p:
                pages.add(p)

        parent = {
            "id": parent_id,
            "title": title_text,
            "level": title_level,
            "content": parent_content,
            "child_ids": [c["id"] for c in section_children],
            "char_count": len(parent_content),
            "page_range": [min(pages), max(pages)] if pages else [None, None],
        }

        parents.append(parent)
        children.extend(section_children)

    # 统计
    avg_children = len(children) / len(parents) if parents else 0

    return {
        "parents": parents,
        "children": children,
        "stats": {
            "total_parents": len(parents),
            "total_children": len(children),
            "avg_children_per_parent": round(avg_children, 1),
        }
    }


def hierarchy_chunk_from_file(
    file_path: str,
    strategy: str = "fast",
    child_target_chars: int = CHILD_TARGET_CHARS,
    child_max_chars: int = CHILD_MAX_CHARS,
) -> Dict[str, Any]:
    """
    从文件直接生成层级块（便捷函数）
    """
    from rag.parse.text_parser import parse_document

    result = parse_document(file_path, strategy=strategy)
    elements = result["elements"]

    return hierarchy_chunk(
        elements,
        child_target_chars=child_target_chars,
        child_max_chars=child_max_chars,
    )


def flatten_to_search_chunks(
    hierarchy_result: Dict[str, Any],
    include_parent_title: bool = True,
) -> List[Dict[str, Any]]:
    """
    将层级结果展平为适合向量检索的块列表

    每个子块可附加上父标题作为上下文前缀，提升检索准确性

    Args:
        hierarchy_result: hierarchy_chunk() 的返回值
        include_parent_title: 是否在子块内容前加上父标题

    Returns:
        展平后的块列表，每个包含 parent_id 用于回溯
    """
    children = hierarchy_result.get("children", [])
    parents_map = {
        p["id"]: p for p in hierarchy_result.get("parents", [])
    }

    flat_chunks = []
    for child in children:
        parent = parents_map.get(child.get("parent_id"), {})
        parent_title = parent.get("title", "")

        if include_parent_title and parent_title:
            content = f"【{parent_title}】\n{child['content']}"
        else:
            content = child["content"]

        flat_chunks.append({
            "id": child["id"],
            "parent_id": child.get("parent_id"),
            "title": parent_title,
            "content": content,
            "char_count": len(content),
            "page": child.get("page"),
        })

    return flat_chunks


# ===================== 【内部实现】 =====================

def _detect_title_levels(elements: List[Dict]) -> List[Dict]:
    """
    为 title 元素检测层级（level 1/2/3）

    检测策略（按优先级）：
    1. 数字编号模式：1. → level 1, 1.1 → level 2, 1.1.1 → level 3
    2. 字体大小：从 metadata coordinates 推断（如果有）
    3. 文本长度：较短的标题倾向更高级别
    """
    result = []

    for elem in elements:
        if elem.get("type") != "title":
            result.append(elem)
            continue

        content = elem.get("content", "").strip()
        level = _guess_title_level(content, elem)

        # 创建带 level 的副本
        new_elem = dict(elem)
        new_elem["title_level"] = level
        result.append(new_elem)

    return result


def _guess_title_level(title_text: str, elem: Dict) -> int:
    """
    推断标题级别

    Returns: 1 (最高级), 2, 3 (最低级)
    """
    # 策略1：数字编号模式
    for pattern, level in NUMBERING_PATTERNS:
        if re.match(pattern, title_text):
            return level

    # 策略2：从 metadata 推断（如果有 font_size）
    metadata = elem.get("metadata", {})
    # unstructured 有时在 coordinates 里不直接给 font_size
    # 但某些情况下 metadata 可能有 title_level 信息
    if hasattr(elem, "_title_level"):
        return elem._title_level

    # 策略3：文本越短越可能是高级标题
    text_len = len(title_text)
    if text_len <= 20:
        return 1
    elif text_len <= 50:
        return 2
    else:
        return 3


def _split_into_sections(elements: List[Dict]) -> List[Dict]:
    """
    按标题将元素切分为多个 section

    每个 section 包含：
    - title: 标题文本
    - level: 标题级别
    - elements: 该标题下的所有元素（不含标题本身）

    没有标题的前置元素归入一个"无标题" section
    """
    sections = []
    current_title = ""
    current_level = 1
    current_elements = []

    for elem in elements:
        if elem.get("type") == "title":
            # 保存前一个 section
            if current_elements:
                sections.append({
                    "title": current_title,
                    "level": current_level,
                    "elements": current_elements,
                })

            current_title = elem["content"].strip()
            current_level = elem.get("title_level", 1)
            current_elements = []
        else:
            current_elements.append(elem)

    # 最后一个 section
    if current_elements:
        sections.append({
            "title": current_title,
            "level": current_level,
            "elements": current_elements,
        })

    return sections


def _build_children(
    elements: List[Dict],
    parent_id: str,
    title_text: str,
    target_chars: int,
    max_chars: int,
) -> List[Dict]:
    """
    为一个 section 内的元素生成子块

    策略：
    - 如果总字符数 <= target_chars：所有元素合并为一个子块
    - 如果总字符数 > max_chars：按段落边界切分为多个子块
    - 每个子块尽量保持段落/表格/列表的完整性
    """
    total_chars = sum(len(e.get("content", "")) for e in elements)

    if not elements:
        return []

    # 情况1：内容较短，合并为一个子块
    if total_chars <= target_chars:
        return [_make_child(elements, parent_id, title_text)]

    # 情况2：内容适中（target ~ max），也合并为一个子块
    if total_chars <= max_chars:
        return [_make_child(elements, parent_id, title_text)]

    # 情况3：内容过长，按段落边界切分
    child_groups = _split_elements_to_children(elements, target_chars, max_chars)
    return [_make_child(group, parent_id, title_text) for group in child_groups]


def _make_child(
    elements: List[Dict],
    parent_id: str,
    title_text: str,
) -> Dict[str, Any]:
    """将一组元素打包为一个子块"""
    content_parts = []
    element_types = []
    pages = set()

    for elem in elements:
        text = elem.get("content", "").strip()
        if text:
            content_parts.append(text)
            element_types.append(elem.get("type", "paragraph"))
        page = elem.get("metadata", {}).get("page_number")
        if page:
            pages.add(page)

    content = "\n".join(content_parts)

    return {
        "id": f"c_{uuid.uuid4().hex[:8]}",
        "parent_id": parent_id,
        "title": title_text,
        "content": content,
        "element_types": element_types,
        "element_count": len(elements),
        "char_count": len(content),
        "page": min(pages) if pages else None,
    }


def _split_elements_to_children(
    elements: List[Dict],
    target_chars: int,
    max_chars: int,
) -> List[List[Dict]]:
    """
    将过长的元素列表按段落边界切分为多个子块组

    切分原则：
    - 在 paragraph / table / list 边界切分（不切在段落中间）
    - 每个子块组尽量接近 target_chars 但不超过 max_chars
    """
    groups = []
    current_group = []
    current_chars = 0

    for elem in elements:
        elem_chars = len(elem.get("content", ""))
        etype = elem.get("type", "paragraph")

        # 检查是否到达切分点
        if current_chars + elem_chars > max_chars and current_group:
            # 超过 max_chars：在当前位置强制切分
            groups.append(current_group)
            current_group = [elem]
            current_chars = elem_chars

        elif current_chars >= target_chars and etype in ("paragraph", "table", "list"):
            # 达到 target_chars 且当前元素是段落/表格/列表：在边界切分
            groups.append(current_group)
            current_group = [elem]
            current_chars = elem_chars

        else:
            current_group.append(elem)
            current_chars += elem_chars

    if current_group:
        groups.append(current_group)

    return groups


def _build_parent_content(
    title_text: str,
    section_elements: List[Dict],
    children: List[Dict],
    max_chars: int,
) -> str:
    """
    构建父块内容

    父块内容 = 标题 + 子块摘要（用于全文检索和上下文回溯）

    如果总内容不超过 max_chars，包含完整内容
    否则，包含标题 + 每个子块的前 N 个字符作为摘要
    """
    # 计算所有子块总字符数
    total_child_chars = sum(c["char_count"] for c in children)

    if total_child_chars <= max_chars:
        # 内容不长，直接拼接完整内容
        parts = [f"# {title_text}"] if title_text else []
        for child in children:
            parts.append(child["content"])
        return "\n".join(parts)

    # 内容过长：生成摘要版
    # 为每个子块分配字符配额
    n_children = len(children)
    chars_per_child = max(100, (max_chars - len(title_text) - 10) // n_children)

    parts = [f"# {title_text}"] if title_text else []

    for i, child in enumerate(children):
        child_content = child["content"]
        if len(child_content) <= chars_per_child:
            parts.append(child_content)
        else:
            # 截取前 chars_per_child 个字符 + "..."
            truncated = child_content[:chars_per_child].rsplit("\n", 1)[0]
            parts.append(f"{truncated}\n...（共{n_children}段，此为第{i+1}段摘要）")

    result = "\n".join(parts)

    # 最终截断保护
    if len(result) > max_chars:
        result = result[:max_chars].rsplit("\n", 1)[0] + "\n...（内容截断）"

    return result


# ===================== 【命令行测试】 =====================

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("用法: python hierarchy_chunker.py <文件路径> [strategy]")
        sys.exit(0)

    file_path = sys.argv[1]
    strategy = sys.argv[2] if len(sys.argv) > 2 else "fast"

    print(f"\n{'='*60}")
    print(f"层级分块测试")
    print(f"{'='*60}")
    print(f"文件: {file_path}")
    print(f"策略: {strategy}")

    result = hierarchy_chunk_from_file(file_path, strategy=strategy)

    print(f"\n📊 统计:")
    print(f"  父块数: {result['stats']['total_parents']}")
    print(f"  子块数: {result['stats']['total_children']}")
    print(f"  平均每父块子块数: {result['stats']['avg_children_per_parent']}")

    print(f"\n📁 父块列表:")
    for p in result["parents"]:
        print(f"  [{p['id']}] L{p['level']} {p['title'][:40] if p['title'] else '(无标题)'}"
              f"  子块数={len(p['child_ids'])}  字符数={p['char_count']}")

    print(f"\n📄 前 10 个子块:")
    for c in result["children"][:10]:
        preview = c['content'][:100].replace('\n', ' ')
        print(f"  [{c['id']}] 父={c['parent_id']}  字符数={c['char_count']}")
        print(f"       内容: {preview}...")
        print()

    # 测试展平
    flat = flatten_to_search_chunks(result)
    print(f"\n📋 展平后共 {len(flat)} 个检索块:")
    for f in flat[:5]:
        preview = f['content'][:100].replace('\n', ' ')
        print(f"  [{f['id']}] 父标题={f['title'][:30] if f['title'] else '(无)'}"
              f"  字符数={f['char_count']}")
        print(f"       内容: {preview}...")
        print()
