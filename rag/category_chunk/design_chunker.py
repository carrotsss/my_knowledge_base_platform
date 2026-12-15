"""
design_chunker.py - 基于文档目录结构的父子块分块器

根据 RAG 流程设计文档的分块思路实现：
  1. 按 page index 生成目录（TOC），识别章节结构
  2. 基于目录将文档切分为父块（parent chunks），每个父块对应一个章节
  3. 为每个父块生成摘要（用于多路召回中的"父块摘要"路径）
  4. 将父块进一步切分为 ~512 token 的子块（sub chunks），用于向量/BM25/知识图谱检索
  5. 检索命中子块后，回溯到父块获取完整上下文

多路召回设计：
  - 路径1: 父块直接 BM25 检索
  - 路径2: 父块摘要 → 向量检索 / rerank
  - 路径3: 512子块 → BM25/向量/知识图谱检索 → 回溯父块

用法：
  from rag.parse.design_chunker import design_chunk

  result = design_chunk(elements)
  # result 包含:
  #   toc:        目录结构
  #   parents:    父块列表（含摘要）
  #   sub_chunks: 子块列表（含 parent_id 引用）
  #   stats:      统计信息

  # 展平为检索块
  search_chunks = flatten_for_retrieval(result)
"""

import re
import uuid
import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)

# ===================== 【配置】 =====================

# 子块目标 token 数（对应 embedding 模型输入限制）
SUB_CHUNK_TARGET_TOKENS = 512

# 子块目标字符数（中文约 1 token ≈ 1.5~2 字符，保守按 1.5 估算）
SUB_CHUNK_TARGET_CHARS = int(SUB_CHUNK_TARGET_TOKENS * 1.5)  # ~768 字符
SUB_CHUNK_MAX_CHARS = int(SUB_CHUNK_TARGET_TOKENS * 2.5)    # ~1280 字符

# 父块最大字符数（超过此值截断摘要）
PARENT_MAX_CHARS = 5000

# 父块摘要中每个子块的字符配额
PARENT_SUMMARY_PER_CHILD_CHARS = 200

# 标题级别检测模式
TITLE_LEVEL_PATTERNS = [
    # 一级: "一、", "第一章", "1."
    (r'^(?:[一二三四五六七八九十]+[、．]|[第][一二三四五六七八九十\d]+[章节篇部]|\d{1,2}[\.、．]\s*\S)', 1),
    # 二级: "（一）", "1.1", "(一)"
    (r'^(?:[（\(][一二三四五六七八九十]+[）\)]|\d{1,2}\.\d{1,2}[\.．\s]?\s*\S)', 2),
    # 三级: "1.1.1", "(1)", "①"
    (r'^(?:\d{1,2}\.\d{1,2}\.\d{1,2}[\.．\s]?|[（\(]\d+[）\)]|[①②③④⑤⑥⑦⑧⑨⑩])', 3),
]

# 短标题阈值：超过此长度的 title 元素可能实际是段落
MAX_TITLE_LENGTH = 80

# 可忽略的元素类型
SKIP_TYPES = {"page_number", "page_header", "page_footer"}

# 真标题模式（用于区分真标题和 PDF 排版假标题）
# 只有匹配编号模式的才作为章节分界
REAL_TITLE_PATTERNS = [
    r'^[一二三四五六七八九十]+[、．.]',
    r'^\d+[\.、．]\s*\S',
    r'^[（\(][一二三四五六七八九十\d]+[）\)]',
    r'^第[一二三四五六七八九十\d]+[章节篇部条]',
    r'^(附则|总则|前言|目录|引言|概述|摘要|结论|参考文献|致谢)$',
]

# 严格真标题模式（仅编号模式，用于 design_chunker 的章节分界）
# 不依赖短文本启发式，避免 PDF 排版导致的假标题
STRICT_REAL_TITLE_PATTERNS = [
    r'^[一二三四五六七八九十]+[、．.]',           # 一、 二、
    r'^\d+[\.、．]\s*\S',                         # 1. 2、
    r'^[（\(][一二三四五六七八九十\d]+[）\)]',     # （一） (1)
    r'^第[一二三四五六七八九十\d]+[章节篇部条]',   # 第一章 第1条
    r'^(附则|总则|前言|目录|引言|概述|摘要|结论|参考文献|致谢)$',
]

# 短 title 合并阈值
SHORT_TITLE_MERGE_CHARS = 40


# ===================== 【核心函数】 =====================

def design_chunk(
        elements: List[Dict[str, Any]],
        sub_target_chars: int = SUB_CHUNK_TARGET_CHARS,
        sub_max_chars: int = SUB_CHUNK_MAX_CHARS,
        parent_max_chars: int = PARENT_MAX_CHARS,
) -> Dict[str, Any]:
    """
    基于文档目录结构的父子块分块

    流程：
      1. 过滤 + 合并断行 title
      2. 检测真标题 + 推断层级
      3. 按标题切分为章节（section）→ 每个章节 = 一个父块
      4. 为每个父块生成摘要
      5. 将父块内容切分为 ~512 token 的子块
      6. 构建目录（TOC）结构

    Args:
        elements: text_parser 输出的元素列表
        sub_target_chars: 子块目标字符数
        sub_max_chars: 子块最大字符数
        parent_max_chars: 父块最大字符数

    Returns:
        {
            "toc": [目录条目列表],
            "parents": [父块列表，含摘要],
            "sub_chunks": [子块列表，含 parent_id],
            "stats": {统计信息}
        }
    """
    if not elements:
        return {"toc": [], "parents": [], "sub_chunks": [], "stats": {}}

    # Step 1: 过滤 + 合并断行
    filtered = _filter_and_merge(elements)
    if not filtered:
        return {"toc": [], "parents": [], "sub_chunks": [], "stats": {}}

    # Step 2: 标记真标题 + 推断层级
    marked = _mark_titles(filtered)

    # Step 3: 按标题切分为 sections
    sections = _split_to_sections(marked)

    # Step 4 & 5: 为每个 section 构建父块和子块
    toc = []
    parents = []
    sub_chunks = []

    for sec_idx, section in enumerate(sections):
        title = section["title"]
        level = section["level"]
        sec_elements = section["elements"]

        # 收集页码
        pages = set()
        for e in sec_elements:
            p = e.get("metadata", {}).get("page_number")
            if p:
                pages.add(p)

        # 计算 section 总字符数
        section_text = _elements_to_text(sec_elements)
        section_chars = len(section_text)

        # 生成父块 ID
        parent_id = f"dp_{uuid.uuid4().hex[:8]}"

        # 生成子块：将 section 内容切分为 ~512 token 的子块
        section_subs = _build_sub_chunks(
            sec_elements,
            parent_id=parent_id,
            title_text=title,
            target_chars=sub_target_chars,
            max_chars=sub_max_chars,
        )

        # 生成父块摘要
        parent_summary = _build_parent_summary(
            title_text=title,
            section_text=section_text,
            section_chars=section_chars,
            sub_chunks=section_subs,
            max_chars=parent_max_chars,
        )

        # 构建父块
        parent = {
            "id": parent_id,
            "title": title,
            "level": level,
            "summary": parent_summary,
            "full_content": section_text,
            "child_ids": [s["id"] for s in section_subs],
            "char_count": section_chars,
            "sub_chunk_count": len(section_subs),
            "page_range": [min(pages), max(pages)] if pages else [None, None],
            "section_index": sec_idx,
        }

        # 构建目录条目
        toc_entry = {
            "index": sec_idx,
            "title": title,
            "level": level,
            "parent_id": parent_id,
            "page_start": min(pages) if pages else None,
            "char_count": section_chars,
        }

        toc.append(toc_entry)
        parents.append(parent)
        sub_chunks.extend(section_subs)

    # 统计
    avg_subs = len(sub_chunks) / len(parents) if parents else 0

    return {
        "toc": toc,
        "parents": parents,
        "sub_chunks": sub_chunks,
        "stats": {
            "total_parents": len(parents),
            "total_sub_chunks": len(sub_chunks),
            "avg_sub_per_parent": round(avg_subs, 1),
            "total_chars": sum(p["char_count"] for p in parents),
        }
    }


def flatten_for_retrieval(
        result: Dict[str, Any],
        include_parent_context: bool = True,
) -> List[Dict[str, Any]]:
    """
    将分块结果展平为适合检索的块列表

    每个子块附加父标题 + 摘要上下文，提升检索准确性。
    检索命中后通过 parent_id 回溯父块。

    Args:
        result: design_chunk() 的返回值
        include_parent_context: 是否在子块内容前加上父标题和摘要

    Returns:
        展平后的检索块列表
    """
    sub_chunks = result.get("sub_chunks", [])
    parents_map = {p["id"]: p for p in result.get("parents", [])}

    flat = []
    for sub in sub_chunks:
        parent = parents_map.get(sub.get("parent_id"), {})
        parent_title = parent.get("title", "")
        parent_summary = parent.get("summary", "")

        if include_parent_context:
            # 构建带上下文的检索文本
            parts = []
            if parent_title:
                parts.append(f"【{parent_title}】")
            parts.append(sub["content"])
            content = "\n".join(parts)
        else:
            content = sub["content"]

        flat.append({
            "id": sub["id"],
            "parent_id": sub.get("parent_id"),
            "title": parent_title,
            "content": content,
            "summary": parent_summary[:200] if parent_summary else "",
            "char_count": len(content),
            "page": sub.get("page"),
            "level": parent.get("level", 1),
        })

    return flat


def get_parent_by_id(
        result: Dict[str, Any],
        parent_id: str,
) -> Optional[Dict[str, Any]]:
    """通过 parent_id 查找父块"""
    for p in result.get("parents", []):
        if p["id"] == parent_id:
            return p
    return None


# ===================== 【预处理】 =====================

def _filter_and_merge(elements: List[Dict]) -> List[Dict]:
    """过滤无用元素 + 合并被 PDF 排版拆断的连续短 title"""
    # 过滤
    filtered = [
        e for e in elements
        if e.get("type") not in SKIP_TYPES
           and e.get("content", "").strip()
    ]
    if not filtered:
        return []

    # 合并断行 title（与 semantic_chunker 逻辑一致）
    result = []
    i = 0
    while i < len(filtered):
        elem = filtered[i]
        if elem.get("type") == "title" and _is_short_title(elem):
            seq = [elem]
            j = i + 1
            while j < len(filtered):
                nxt = filtered[j]
                if (nxt.get("type") == "title"
                        and _is_short_title(nxt)
                        and _same_page(seq[-1], nxt)):
                    seq.append(nxt)
                    j += 1
                else:
                    break

            if len(seq) > 1 and not any(_is_real_title(e) for e in seq):
                merged = _merge_elements(seq)
                result.append(merged)
                i = j
                continue

        result.append(elem)
        i += 1

    return result


def _is_short_title(elem: Dict) -> bool:
    return len(elem.get("content", "").strip()) < SHORT_TITLE_MERGE_CHARS


def _same_page(a: Dict, b: Dict) -> bool:
    pa = a.get("metadata", {}).get("page_number")
    pb = b.get("metadata", {}).get("page_number")
    if pa is None or pb is None:
        return True
    return abs(pa - pb) <= 1


def _merge_elements(elements: List[Dict]) -> Dict:
    contents = [e.get("content", "").strip() for e in elements if e.get("content", "").strip()]
    pages = set()
    for e in elements:
        p = e.get("metadata", {}).get("page_number")
        if p:
            pages.add(p)

    first = elements[0]
    merged_type = first.get("type", "paragraph")
    if merged_type == "title" and not _is_real_title(first):
        merged_type = "paragraph"

    meta = first.get("metadata", {}).copy()
    if pages:
        meta["page_number"] = min(pages)

    return {
        "index": first.get("index", 0),
        "type": merged_type,
        "raw_type": first.get("raw_type", "Text"),
        "content": "".join(contents),
        "metadata": meta,
        "_merged_from": len(elements),
    }


# ===================== 【标题检测】 =====================

def _mark_titles(elements: List[Dict]) -> List[Dict]:
    """为 title 元素标记 is_real_title 和 title_level"""
    result = []
    for elem in elements:
        new_elem = dict(elem)
        if elem.get("type") == "title":
            is_real = _is_real_title(elem)
            new_elem["_is_real_title"] = is_real
            new_elem["_title_level"] = _guess_level(elem["content"].strip(), elem) if is_real else 0
        result.append(new_elem)
    return result


def _is_real_title(elem: Dict) -> bool:
    """判断 title 元素是否为真正的章节标题（严格模式）

    design_chunker 只将匹配编号模式的 title 作为章节分界，
    避免 PDF 排版导致的短文本被误判为标题。
    """
    content = elem.get("content", "").strip()
    if not content or len(content) > 60:
        return False
    for pattern in STRICT_REAL_TITLE_PATTERNS:
        if re.match(pattern, content):
            return True
    return False


def _guess_level(title_text: str, elem: Dict) -> int:
    """推断标题级别 (1=最高)"""
    for pattern, level in TITLE_LEVEL_PATTERNS:
        if re.match(pattern, title_text):
            return level
    text_len = len(title_text)
    if text_len <= 20:
        return 1
    elif text_len <= 50:
        return 2
    return 3


# ===================== 【章节切分】 =====================

def _split_to_sections(elements: List[Dict]) -> List[Dict]:
    """
    按真标题将元素切分为章节（section）

    每个 section:
    {
        "title": 标题文本,
        "level": 标题级别,
        "elements": 该标题下的元素列表（不含标题本身）
    }
    """
    sections = []
    current_title = ""
    current_level = 1
    current_elements = []

    for elem in elements:
        if (elem.get("type") == "title"
                and elem.get("_is_real_title", False)):
            # 保存前一个 section
            if current_elements:
                sections.append({
                    "title": current_title,
                    "level": current_level,
                    "elements": current_elements,
                })
            current_title = elem["content"].strip()
            current_level = elem.get("_title_level", 1)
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

    # 如果没有检测到任何真标题，整个文档作为一个 section
    if not sections and current_elements:
        sections.append({
            "title": "",
            "level": 1,
            "elements": elements,
        })

    return sections


# ===================== 【子块构建】 =====================

def _build_sub_chunks(
        elements: List[Dict],
        parent_id: str,
        title_text: str,
        target_chars: int,
        max_chars: int,
) -> List[Dict]:
    """
    将 section 内的元素切分为子块

    策略：
    - 总字符 <= target_chars → 合并为一个子块
    - 总字符 > target_chars → 按段落/表格边界贪心切分
    - 单个元素超长 → 按句子边界强制切分
    """
    total_chars = sum(len(e.get("content", "")) for e in elements)

    if not elements:
        return []

    if total_chars <= target_chars:
        return [_make_sub_chunk(elements, parent_id, title_text)]

    # 按段落边界贪心切分
    groups = _greedy_split(elements, target_chars, max_chars)
    return [_make_sub_chunk(g, parent_id, title_text) for g in groups]


def _greedy_split(
        elements: List[Dict],
        target_chars: int,
        max_chars: int,
) -> List[List[Dict]]:
    """
    贪心切分：在段落/表格/列表边界切分，每块尽量接近 target_chars 但不超过 max_chars
    """
    groups = []
    current = []
    current_chars = 0

    for elem in elements:
        elem_chars = len(elem.get("content", ""))
        etype = elem.get("type", "paragraph")

        # 单个元素就超过 max_chars：强制按句子切分
        if elem_chars > max_chars:
            if current:
                groups.append(current)
                current = []
                current_chars = 0
            sentence_groups = _split_long_element(elem, max_chars)
            groups.extend(sentence_groups)
            continue

        # 超过 max_chars：强制切分
        if current_chars + elem_chars > max_chars and current:
            groups.append(current)
            current = [elem]
            current_chars = elem_chars

        # 达到 target 且在自然边界：切分
        elif (current_chars >= target_chars
              and etype in ("paragraph", "table", "list")):
            groups.append(current)
            current = [elem]
            current_chars = elem_chars

        else:
            current.append(elem)
            current_chars += elem_chars

    if current:
        groups.append(current)

    return groups


def _split_long_element(elem: Dict, max_chars: int) -> List[List[Dict]]:
    """将超长单个元素按句子边界切分"""
    content = elem.get("content", "")
    # 按中文句号/分号/换行切分
    sentences = re.split(r'(?<=[。；\n])', content)

    groups = []
    current = []
    current_chars = 0

    for sent in sentences:
        if not sent.strip():
            continue
        sent_len = len(sent)

        if current_chars + sent_len > max_chars and current:
            groups.append(current)
            current = []
            current_chars = 0

        # 构造一个临时元素
        temp = {
            "type": elem.get("type", "paragraph"),
            "content": sent,
            "metadata": elem.get("metadata", {}),
        }
        current.append(temp)
        current_chars += sent_len

    if current:
        groups.append(current)

    return groups


def _make_sub_chunk(
        elements: List[Dict],
        parent_id: str,
        title_text: str,
) -> Dict[str, Any]:
    """将一组元素打包为一个子块"""
    parts = []
    etypes = []
    pages = set()

    for e in elements:
        text = e.get("content", "").strip()
        if text:
            parts.append(text)
            etypes.append(e.get("type", "paragraph"))
        p = e.get("metadata", {}).get("page_number")
        if p:
            pages.add(p)

    content = "\n".join(parts)

    return {
        "id": f"ds_{uuid.uuid4().hex[:8]}",
        "parent_id": parent_id,
        "title": title_text,
        "content": content,
        "element_types": etypes,
        "element_count": len(elements),
        "char_count": len(content),
        "page": min(pages) if pages else None,
    }


# ===================== 【父块摘要】 =====================

def _build_parent_summary(
        title_text: str,
        section_text: str,
        section_chars: int,
        sub_chunks: List[Dict],
        max_chars: int,
) -> str:
    """
    构建父块摘要

    策略：
    - 如果 section 总内容 <= max_chars：保留完整内容
    - 否则：标题 + 每个子块的前 N 字符摘要
    """
    if section_chars <= max_chars:
        parts = [f"# {title_text}"] if title_text else []
        parts.append(section_text)
        return "\n".join(parts)

    # 内容过长：生成摘要版
    n_subs = len(sub_chunks)
    chars_per_sub = max(80, (max_chars - len(title_text) - 10) // max(n_subs, 1))

    parts = [f"# {title_text}"] if title_text else []

    for i, sub in enumerate(sub_chunks):
        sub_content = sub["content"]
        if len(sub_content) <= chars_per_sub:
            parts.append(sub_content)
        else:
            truncated = sub_content[:chars_per_sub].rsplit("\n", 1)[0]
            parts.append(f"{truncated}\n...（第{i+1}/{n_subs}段摘要）")

    result = "\n".join(parts)

    # 最终截断保护
    if len(result) > max_chars:
        result = result[:max_chars].rsplit("\n", 1)[0] + "\n...（内容截断）"

    return result


# ===================== 【工具函数】 =====================

def _elements_to_text(elements: List[Dict]) -> str:
    """将元素列表拼接为纯文本"""
    parts = []
    for e in elements:
        text = e.get("content", "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


# ===================== 【命令行测试】 =====================

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("用法: python design_chunker.py <json_elements_file> [sub_target_chars] [sub_max_chars]")
        print("  json_elements_file: text_parser 输出的 elements JSON 文件")
        sys.exit(0)

    file_path = sys.argv[1]
    sub_target = int(sys.argv[2]) if len(sys.argv) > 2 else SUB_CHUNK_TARGET_CHARS
    sub_max = int(sys.argv[3]) if len(sys.argv) > 3 else SUB_CHUNK_MAX_CHARS

    print(f"\n{'='*60}")
    print(f"Design Chunker 测试")
    print(f"{'='*60}")
    print(f"文件: {file_path}")
    print(f"子块目标字符: {sub_target}, 子块最大字符: {sub_max}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 支持两种输入格式：纯元素列表 或 text_parser 输出格式
    if isinstance(data, list):
        elements = data
    elif isinstance(data, dict) and "elements" in data:
        elements = data["elements"]
    else:
        print("错误：JSON 格式不支持，需要元素列表或含 elements 字段的对象")
        sys.exit(1)

    print(f"输入元素数: {len(elements)}")

    result = design_chunk(
        elements,
        sub_target_chars=sub_target,
        sub_max_chars=sub_max,
    )

    # 输出统计
    stats = result["stats"]
    print(f"\n📊 统计:")
    print(f"  目录条目数:   {len(result['toc'])}")
    print(f"  父块数:       {stats.get('total_parents', 0)}")
    print(f"  子块数:       {stats.get('total_sub_chunks', 0)}")
    print(f"  平均子块/父块: {stats.get('avg_sub_per_parent', 0)}")
    print(f"  总字符数:     {stats.get('total_chars', 0)}")

    # 输出目录
    print(f"\n📑 目录结构:")
    for entry in result["toc"]:
        indent = "  " * entry["level"]
        print(f"  {indent}L{entry['level']} {entry['title'][:50] if entry['title'] else '(无标题)'}"
              f"  [{entry['parent_id']}]  {entry['char_count']}字符"
              f"  p.{entry['page_start']}")

    # 输出父块
    print(f"\n📁 父块列表:")
    for p in result["parents"]:
        summary_preview = p["summary"][:80].replace("\n", " ")
        print(f"  [{p['id']}] L{p['level']} {p['title'][:40] if p['title'] else '(无标题)'}"
              f"  子块数={p['sub_chunk_count']}  字符={p['char_count']}")
        print(f"       摘要: {summary_preview}...")

    # 输出前 10 个子块
    print(f"\n📄 前 10 个子块:")
    for sub in result["sub_chunks"][:10]:
        preview = sub["content"][:100].replace("\n", " ")
        print(f"  [{sub['id']}] 父={sub['parent_id']}  字符={sub['char_count']}  页={sub['page']}")
        print(f"       内容: {preview}...")

    # 测试展平
    flat = flatten_for_retrieval(result)
    print(f"\n📋 展平检索块: {len(flat)} 个")
    for f_chunk in flat[:5]:
        preview = f_chunk["content"][:80].replace("\n", " ")
        print(f"  [{f_chunk['id']}] 父={f_chunk['parent_id']}  L{f_chunk['level']}  字符={f_chunk['char_count']}")
        print(f"       内容: {preview}...")
