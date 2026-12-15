"""
semantic_chunker.py - 语义相关块组装器 v3

将 unstructured 解析出的零散元素（title/paragraph/list/table 等）
按语义关联度拼装成完整、连贯的内容块，而非单独一句。

v3 改进：
  - 语义相似度算法优化：TF-IDF 风格加权 + 标题上下文传播 + 3-gram 短语捕获
  - Q&A 生成：为每个语义块生成多组问答对（LLM 优先，规则提取回退）
  - filename 字段：每个 chunk 携带源文件名，便于向量化索引

v2 改进：
  - 预处理：合并被 PDF 排版拆断的连续短 title 元素（PDF fast 策略常见问题）
  - 区分"真标题"和"假标题"：只有匹配编号模式的 title 才作为硬边界
  - 强制合并：低于 min_chunk_chars 的块必须与邻居合并，不允许独立存在
  - 最终合并：输出前再次扫描，确保没有过小的碎片

用法：
  from rag.parse.semantic_chunker import semantic_chunk

  # 从 text_parser 的 elements 列表组装语义块
  chunks = semantic_chunk(elements, max_chars=2000, filename="report.pdf")

  # 也可以直接从文件路径一步完成
  chunks = semantic_chunk_from_file("report.pdf", strategy="fast")
"""

import re
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
from math import log

logger = logging.getLogger(__name__)

# ===================== 【路径配置】 =====================
_CATEGORY_CHUNK_DIR = Path(__file__).resolve().parent   # rag/category_chunk/
_RAG_DIR = _CATEGORY_CHUNK_DIR.parent                   # rag/

# ===================== 【配置】 =====================

# 语义块目标字符数（低于此值尽量合并，高于此值考虑切分）
DEFAULT_TARGET_CHARS = 1500

# 语义块最大字符数（超过此值强制切分）
DEFAULT_MAX_CHARS = 3000

# 最小块字符数（低于此值强制与邻居合并，不允许独立存在）
DEFAULT_MIN_CHUNK_CHARS = 100

# 相邻元素文本相似度阈值（低于此值时倾向切分）
SIMILARITY_THRESHOLD = 0.12

# 标题上下文传播权重加成（共享同一标题的相邻组获得额外相关性加成）
TITLE_CONTEXT_BONUS = 0.08

# 位置衰减系数：距离越远的组相关性越低（每间隔一个组衰减的比例）
POSITION_DECAY_FACTOR = 0.02

# Q&A 生成数量：每个语义块生成的问答对数量
QA_PER_CHUNK = 3

# Q&A LLM 最大 Token 数
QA_LLM_MAX_TOKENS = 2048

# 被视为"语义锚点"的元素类型（这些类型之间的边界更可能是语义分界）
STRONG_BOUNDARY_TYPES = {"table", "image", "equation"}

# 被视为"内容填充"的元素类型（这些类型倾向合并到同一块）
CONTENT_TYPES = {"paragraph", "list", "figure_caption", "page_header", "page_footer"}

# 可忽略的元素类型（不参与语义块构建）
SKIP_TYPES = {"page_number"}

# 真标题检测：匹配这些模式的 title 才视为真正的分界标题
REAL_TITLE_PATTERNS = [
    # "一、" "二、" "三、" 等中文编号
    r'^[一二三四五六七八九十]+[、．.]',
    # "1." "2." "1、" "（一）" "(一)" 等
    r'^\d+[\.、．]\s*\S',
    r'^[（\(][一二三四五六七八九十\d]+[）\)]',
    # "第一章" "第二节" "第1条" 等
    r'^第[一二三四五六七八九十\d]+[章节篇部条]',
    # "附则" "总则" "前言" 等独立短词
    r'^(附则|总则|前言|目录|引言|概述|摘要|结论|参考文献|致谢)$',
]

# 短 title 合并阈值：连续 title 元素中，长度低于此值的视为 PDF 断行，应合并
SHORT_TITLE_MERGE_CHARS = 40


# ===================== 【核心函数】 =====================

def semantic_chunk(
        elements: List[Dict[str, Any]],
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        summarize: bool = True,
        filename: str = "",
        generate_qa: bool = True,
) -> List[Dict[str, Any]]:
    """
    将元素列表按语义关联度组装成内容块

    Args:
        elements: text_parser 输出的元素列表，每个元素包含 type/content/metadata
        target_chars: 目标块字符数（软限制）
        max_chars: 最大块字符数（硬限制）
        min_chunk_chars: 最小块字符数（低于此值强制合并）
        similarity_threshold: 相似度阈值，低于此值倾向切分
        summarize: 是否为每个语义块生成 LLM 摘要（默认 True）
        filename: 源文件名，用于向量化索引
        generate_qa: 是否为每个语义块生成 Q&A 问答对（默认 True）

    Returns:
        语义块列表:
        [
            {
                "index": 0,
                "filename": "源文件名",
                "title": "所属标题（如果有）",
                "content": "组装后的完整文本",
                "summary": "LLM 生成的摘要",
                "qa_pairs": [{"question": "...", "answer": "..."}, ...],
                "element_types": ["paragraph", "paragraph", "list"],
                "element_count": 3,
                "char_count": 856,
                "start_page": 1,
                "end_page": 2,
            },
            ...
        ]
    """
    if not elements:
        return []

    # 第一步：过滤无用元素
    filtered = [e for e in elements if e.get("type") not in SKIP_TYPES and e.get("content", "").strip()]
    if not filtered:
        return []

    # 第二步：预处理 - 合并被 PDF 排版拆断的连续短 title
    merged_elements = _merge_broken_titles(filtered)

    # 第三步：标记真标题 vs 假标题
    marked_elements = _mark_real_titles(merged_elements)

    # 第四步：按真标题 + 强边界预分组（粗切）
    groups = _pre_group_by_boundaries(marked_elements)

    # 第五步：合并过小的相邻组
    groups = _merge_small_groups(groups, target_chars, min_chunk_chars)

    # 第六步：对过大的组进行智能切分
    groups = _split_large_groups(groups, max_chars, similarity_threshold)

    # 第七步：最终合并 - 确保没有小于 min_chunk_chars 的碎片
    groups = _merge_undersized_chunks(groups, min_chunk_chars)

    # 第八步：组装为最终输出格式
    chunks = _build_output_chunks(groups, filename=filename)

    # 第九步：为每个语义块生成 LLM 摘要
    if summarize:
        chunks = _add_chunk_summaries(chunks)

    # 第十步：为每个语义块生成 Q&A 问答对
    if generate_qa:
        chunks = _add_chunk_qa_pairs(chunks)

    logger.info(f"语义分块完成: {len(elements)} 个元素 → {len(chunks)} 个语义块")
    return chunks


def semantic_chunk_from_file(
        file_path: str,
        strategy: str = "fast",
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
) -> List[Dict[str, Any]]:
    """
    从文件直接生成语义块（便捷函数）

    Args:
        file_path: 文件路径
        strategy: unstructured 解析策略
        target_chars: 目标块字符数
        max_chars: 最大块字符数
        min_chunk_chars: 最小块字符数

    Returns:
        语义块列表
    """
    from rag.parse.text_parser import parse_document

    result = parse_document(file_path, strategy=strategy)
    elements = result["elements"]

    # 提取文件名
    filename = Path(file_path).name if '/' in file_path or '\\' in file_path else file_path

    return semantic_chunk(
        elements,
        target_chars=target_chars,
        max_chars=max_chars,
        min_chunk_chars=min_chunk_chars,
        filename=filename,
    )


# ===================== 【预处理：合并断行 title】 =====================

def _merge_broken_titles(elements: List[Dict]) -> List[Dict]:
    """
    合并被 PDF 排版拆断的连续短 title 元素

    PDF fast 策略经常把一行文字按视觉位置拆成多个 title 元素，例如：
      title: "控周例会，公司领导班子成员、事业部总经理、各职能部室"
      title: "负责人及相关中层干部参加会议。会议部署了近期合规风控"

    这些实际上是同一段落的内容，应合并为一个元素。

    合并条件（必须全部满足）：
    - 连续 title 元素
    - 每个都是短文本（< SHORT_TITLE_MERGE_CHARS）
    - 序列中没有任何一个匹配真标题模式（真标题是分界，不能被吞掉）
    - 页码相同或相邻
    """
    if len(elements) <= 1:
        return elements

    result = []
    i = 0

    while i < len(elements):
        elem = elements[i]

        # 收集连续的短 title 序列
        if elem.get("type") == "title" and _is_short_title(elem):
            seq = [elem]
            j = i + 1
            while j < len(elements):
                next_elem = elements[j]
                if (next_elem.get("type") == "title"
                        and _is_short_title(next_elem)
                        and _same_or_adjacent_page(seq[-1], next_elem)):
                    seq.append(next_elem)
                    j += 1
                else:
                    break

            if len(seq) > 1:
                # 关键检查：序列中不能包含真标题
                # 真标题是章节分界，必须保留，不能和相邻断行合并
                has_real_title = any(_is_real_title(e) for e in seq)
                if not has_real_title:
                    # 全部是假标题/断行，合并为一个元素
                    merged = _merge_elements(seq)
                    result.append(merged)
                    i = j
                    continue

            # 不满足合并条件（含真标题 或 只有1个元素），逐个处理
            # 但跳过序列中确定不是真标题的连续短 title 组（不含真标题的连续段仍可合并）
            result.append(elem)
            i += 1
        else:
            result.append(elem)
            i += 1

    return result


def _is_short_title(elem: Dict) -> bool:
    """判断是否为短 title（可能是 PDF 断行）"""
    content = elem.get("content", "").strip()
    return len(content) < SHORT_TITLE_MERGE_CHARS


def _same_or_adjacent_page(elem_a: Dict, elem_b: Dict) -> bool:
    """判断两个元素是否在同一页或相邻页"""
    page_a = elem_a.get("metadata", {}).get("page_number")
    page_b = elem_b.get("metadata", {}).get("page_number")
    if page_a is None or page_b is None:
        return True  # 无页码信息时默认认为相邻
    return abs(page_a - page_b) <= 1


def _merge_elements(elements: List[Dict]) -> Dict:
    """将多个元素合并为一个"""
    contents = [e.get("content", "").strip() for e in elements if e.get("content", "").strip()]
    pages = set()
    for e in elements:
        p = e.get("metadata", {}).get("page_number")
        if p:
            pages.add(p)

    # 判断合并后是否应视为 title 还是 paragraph
    # 如果第一个元素是真标题，保持 title；否则降级为 paragraph
    first = elements[0]
    merged_type = first.get("type", "paragraph")
    if merged_type == "title" and not _is_real_title(first):
        merged_type = "paragraph"

    merged_meta = first.get("metadata", {}).copy()
    if pages:
        merged_meta["page_number"] = min(pages)

    return {
        "index": first.get("index", 0),
        "type": merged_type,
        "raw_type": first.get("raw_type", "Text"),
        "content": "".join(contents),  # 直接拼接，不加换行（因为是断行合并）
        "metadata": merged_meta,
        "_merged_from": len(elements),
    }


# ===================== 【真标题检测】 =====================

def _mark_real_titles(elements: List[Dict]) -> List[Dict]:
    """
    为每个 title 元素标记是否为"真标题"

    真标题 = 匹配编号模式，或是独立的短标题词（如"附则""总则"）
    假标题 = 普通段落被 PDF 字体识别为 title
    """
    result = []
    for elem in elements:
        new_elem = dict(elem)
        if elem.get("type") == "title":
            new_elem["_is_real_title"] = _is_real_title(elem)
        result.append(new_elem)
    return result


def _is_real_title(elem: Dict) -> bool:
    """判断 title 元素是否为真正的标题"""
    content = elem.get("content", "").strip()

    # 太长的 title 不太可能是真标题（更可能是被误分类的段落）
    if len(content) > 60:
        return False

    # 匹配真标题模式
    for pattern in REAL_TITLE_PATTERNS:
        if re.match(pattern, content):
            return True

    # 独立的短文本（<=15字）且不含标点结尾，可能是真标题
    if len(content) <= 15 and not content[-1] in "，。、；：！？…,.":
        return True

    return False


# ===================== 【分组策略】 =====================

def _pre_group_by_boundaries(elements: List[Dict]) -> List[List[Dict]]:
    """
    按真标题 + 强边界预分组

    规则：
    - 只有"真标题"才开启新组
    - table / image 前后都是天然边界
    - 假标题（被误分类的段落）视为普通内容，追加到当前组
    - 连续 content_types 元素归为同一组
    """
    groups = []
    current_group = []

    for elem in elements:
        etype = elem.get("type", "paragraph")
        is_real = elem.get("_is_real_title", False)

        if etype == "title" and is_real:
            # 真标题：保存当前组，开启新组
            if current_group:
                groups.append(current_group)
            current_group = [elem]

        elif etype == "title" and not is_real:
            # 假标题：视为普通段落内容，追加到当前组
            current_group.append(elem)

        elif etype in STRONG_BOUNDARY_TYPES:
            # table/image 等强边界：保存当前组，自身单独成组
            if current_group:
                groups.append(current_group)
            groups.append([elem])
            current_group = []

        else:
            # paragraph/list/figure_caption 等：追加到当前组
            current_group.append(elem)

    if current_group:
        groups.append(current_group)

    return groups


# ===================== 【合并与切分】 =====================

def _merge_small_groups(
        groups: List[List[Dict]],
        target_chars: int,
        min_chunk_chars: int,
) -> List[List[Dict]]:
    """
    合并过小的相邻组

    合并条件（满足任一即合并）：
    1. 两组合并后 <= target_chars 且语义相关
    2. 当前组 < min_chunk_chars（太小，必须合并）
    """
    if len(groups) <= 1:
        return groups

    # 提取当前标题上下文（用于标题传播加成）
    shared_title = ""
    for g in groups:
        for e in g:
            if e.get("type") == "title" and e.get("_is_real_title", False):
                shared_title = e.get("content", "")
                break
        if shared_title:
            break

    merged = [groups[0]]

    for i in range(1, len(groups)):
        prev = merged[-1]
        curr = groups[i]

        prev_chars = sum(len(e.get("content", "")) for e in prev)
        curr_chars = sum(len(e.get("content", "")) for e in curr)

        # 强制合并条件：当前组太小
        if curr_chars < min_chunk_chars:
            merged[-1] = prev + curr
            continue

        # 强制合并条件：前一组太小
        if prev_chars < min_chunk_chars:
            merged[-1] = prev + curr
            continue

        # 正常合并：不超过 target 且语义相关（带标题上下文传播）
        if prev_chars + curr_chars <= target_chars and _groups_are_related(prev, curr, shared_title):
            merged[-1] = prev + curr
        else:
            merged.append(curr)

        # 更新标题上下文
        for e in curr:
            if e.get("type") == "title" and e.get("_is_real_title", False):
                shared_title = e.get("content", "")

    return merged


def _merge_undersized_chunks(
        groups: List[List[Dict]],
        min_chars: int,
) -> List[List[Dict]]:
    """
    最终合并：确保没有小于 min_chars 的碎片

    双向扫描：先左到右，再右到左，确保所有碎片都被吸收
    """
    if len(groups) <= 1:
        return groups

    # 第一遍：从左到右，小碎片合并到前一个组
    result = [groups[0]]
    for i in range(1, len(groups)):
        curr_chars = sum(len(e.get("content", "")) for e in groups[i])
        if curr_chars < min_chars:
            # 小碎片：合并到前一组
            result[-1] = result[-1] + groups[i]
        else:
            result.append(groups[i])

    # 第二遍：从右到左，检查第一组是否太小
    if len(result) > 1:
        first_chars = sum(len(e.get("content", "")) for e in result[0])
        if first_chars < min_chars:
            result[1] = result[0] + result[1]
            result = result[1:]

    return result


def _split_large_groups(
        groups: List[List[Dict]],
        max_chars: int,
        similarity_threshold: float,
) -> List[List[Dict]]:
    """
    对超过 max_chars 的组进行智能切分

    切分策略：在相邻元素文本相似度最低的位置切分
    """
    result = []

    for group in groups:
        total_chars = sum(len(e.get("content", "")) for e in group)

        if total_chars <= max_chars:
            result.append(group)
            continue

        # 需要切分：找到最佳切分点
        sub_groups = _smart_split(group, max_chars, similarity_threshold)
        result.extend(sub_groups)

    return result


def _smart_split(
        elements: List[Dict],
        max_chars: int,
        similarity_threshold: float,
) -> List[List[Dict]]:
    """
    智能切分：在语义最不相似的位置切分

    使用贪心策略：
    1. 从左到右扫描，累计字符数
    2. 达到 max_chars 的 50% 后，开始寻找最佳切分点
    3. 最佳切分点 = 相邻元素文本相似度最低的位置
    4. 在切分点切分，递归处理剩余部分
    """
    if not elements:
        return []

    total_chars = sum(len(e.get("content", "")) for e in elements)
    if total_chars <= max_chars:
        return [elements]

    # 无法再切分（只有1个元素但超长，只能保留）
    if len(elements) <= 1:
        return [elements]

    # 计算相邻元素之间的相似度
    split_scores = []
    for i in range(len(elements) - 1):
        sim = _text_similarity(
            elements[i].get("content", ""),
            elements[i + 1].get("content", ""),
        )
        split_scores.append((i, sim))

    # 找到累计字符数达到 max_chars 50% 之后的最低相似度位置
    cumulative = 0
    start_search = False
    best_split = None

    for i, (idx, sim) in enumerate(split_scores):
        cumulative += len(elements[idx].get("content", ""))
        if cumulative >= max_chars * 0.5:
            start_search = True

        if start_search:
            if best_split is None or sim < best_split[1]:
                best_split = (idx, sim)

            # 超过 max_chars 后不再等待，直接切
            if cumulative >= max_chars:
                break

    if best_split is None:
        # 没有好的切分点，在中间切
        mid = len(elements) // 2
        best_split = (mid, 1.0)

    split_idx = best_split[0] + 1  # 在 split_idx 之后切

    # 安全保护：防止 split_idx 导致死循环（左空或右空）
    if split_idx <= 0 or split_idx >= len(elements):
        split_idx = max(1, len(elements) // 2)

    left = elements[:split_idx]
    right = elements[split_idx:]

    # 递归处理
    result = []
    result.extend(_smart_split(left, max_chars, similarity_threshold))
    result.extend(_smart_split(right, max_chars, similarity_threshold))

    return result


# ===================== 【相似度判断】 =====================

def _groups_are_related(group_a: List[Dict], group_b: List[Dict],
                         shared_title: str = "") -> bool:
    """
    判断两个相邻组是否语义相关（应合并）

    综合多维度判断：
    1. 加权关键词重叠度（TF-IDF 风格）
    2. 类型连续性
    3. 标题上下文传播（共享同一标题时获得加成）
    """
    a_text = " ".join(e.get("content", "") for e in group_a)
    b_text = " ".join(e.get("content", "") for e in group_b)

    # 加权相似度（TF-IDF 风格，重要词权重更高）
    sim = _weighted_similarity(a_text, b_text)

    # 类型连续性检查
    a_last_type = group_a[-1].get("type", "") if group_a else ""
    b_first_type = group_b[0].get("type", "") if group_b else ""
    type_bonus = 0.08 if (a_last_type in CONTENT_TYPES and b_first_type in CONTENT_TYPES) else 0.0

    # 标题上下文传播：共享同一标题的组获得额外加成
    title_bonus = 0.0
    if shared_title:
        # 两组都包含共享标题关键词 → 说明在同一章节内，相关性更高
        a_has_title = any(shared_title[:6] in e.get("content", "") for e in group_a)
        b_has_title = any(shared_title[:6] in e.get("content", "") for e in group_b)
        if a_has_title and b_has_title:
            title_bonus = TITLE_CONTEXT_BONUS

    return (sim + type_bonus + title_bonus) >= SIMILARITY_THRESHOLD


def _text_similarity(text_a: str, text_b: str) -> float:
    """
    计算两段文本的语义相似度（轻量级，不依赖模型）

    使用关键词（中文分词 by 2-gram + 英文单词）重叠度（Jaccard）
    """
    tokens_a = set(_tokenize(text_a))
    tokens_b = set(_tokenize(text_b))

    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b

    return len(intersection) / len(union) if union else 0.0


def _weighted_similarity(text_a: str, text_b: str) -> float:
    """
    加权文本相似度（TF-IDF 风格）

    核心思路：
    - 在两段文本中都出现的词（交集）权重更高
    - 专业术语、数字、英文缩写等给予更高权重
    - 常见虚词降低权重

    相比简单 Jaccard，能更好区分"真正语义相关"和"只是用了相同的常用词"
    """
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)

    if not tokens_a or not tokens_b:
        return 0.0

    counter_a = Counter(tokens_a)
    counter_b = Counter(tokens_b)

    all_tokens = set(counter_a.keys()) | set(counter_b.keys())
    shared_tokens = set(counter_a.keys()) & set(counter_b.keys())

    if not shared_tokens:
        return 0.0

    # 计算加权得分
    total_weight = 0.0
    shared_weight = 0.0

    for token in all_tokens:
        # 基础权重：词频归一化
        freq_a = counter_a.get(token, 0) / max(len(tokens_a), 1)
        freq_b = counter_b.get(token, 0) / max(len(tokens_b), 1)
        tf_weight = freq_a + freq_b

        # 特殊词加权：数字、英文缩写、专业术语更有区分度
        idf_bonus = 1.0
        if re.match(r'^\d', token):
            idf_bonus = 1.5  # 数字更有区分度
        elif re.match(r'^[A-Z]', token) and len(token) >= 2:
            idf_bonus = 1.4  # 英文缩写/专有名词
        elif len(token) >= 4 and not _is_common_word(token):
            idf_bonus = 1.2  # 较长且不常见的词

        weight = tf_weight * idf_bonus
        total_weight += weight

        if token in shared_tokens:
            # 交集词：两边都有，贡献更高相似度
            shared_weight += weight * 1.3

    return min(shared_weight / max(total_weight, 1e-6), 1.0)


def _is_common_word(token: str) -> bool:
    """判断是否为常见虚词（低区分度）"""
    common = {
        "的", "了", "在", "是", "和", "与", "及", "等", "对", "为",
        "以", "从", "到", "由", "被", "把", "让", "给", "向", "于",
        "不", "也", "都", "就", "又", "还", "已", "将", "会", "能",
        "可以", "这个", "那个", "我们", "他们", "自己", "什么", "如何",
    }
    return token in common


def _tokenize(text: str) -> List[str]:
    """
    轻量级分词：中文用 2-gram + 3-gram 混合，英文用单词分割

    不依赖外部分词库，适合做相似度判断
    3-gram 能捕获更多中文短语特征
    """
    text = text.lower().strip()

    # 提取英文单词（含缩写和数字组合）
    english_words = re.findall(r'[a-zA-Z]{2,}', text)

    # 提取中文 2-gram + 3-gram（3-gram 捕获更多短语信息）
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    chinese_bigrams = [
        chinese_chars[i] + chinese_chars[i + 1]
        for i in range(len(chinese_chars) - 1)
    ]
    chinese_trigrams = [
        chinese_chars[i] + chinese_chars[i + 1] + chinese_chars[i + 2]
        for i in range(len(chinese_chars) - 2)
    ]

    # 提取数字（含百分比、金额等）
    numbers = re.findall(r'\d+\.?\d*%?', text)

    return english_words + chinese_bigrams + chinese_trigrams + numbers


# ===================== 【摘要生成】 =====================

def _add_chunk_summaries(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    为每个语义块生成 LLM 摘要

    复用 gen_chunk_utils 的摘要生成逻辑，根据块内容长度动态调整摘要字数。
    如果 LLM 不可用，则回退到提取前 N 个字符作为简单摘要。
    """
    try:
        sys.path.insert(0, str(_CATEGORY_CHUNK_DIR))
        sys.path.insert(0, str(_RAG_DIR))
        from gen_chunk_utils import gen_chunk_summary, count_tokens
        llm_available = True
    except ImportError:
        logger.warning("gen_chunk_utils 不可用，跳过摘要生成")
        llm_available = False

    if not llm_available:
        for chunk in chunks:
            chunk["summary"] = _fallback_summary(chunk["content"])
        return chunks

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        content = chunk["content"]
        if not content.strip():
            chunk["summary"] = ""
            continue

        token_count = count_tokens(content)
        try:
            summary = gen_chunk_summary(content, token_count)
            chunk["summary"] = summary
            logger.info(f"  摘要 [{idx + 1}/{total}]: {summary[:50]}...")
        except Exception as e:
            logger.warning(f"  摘要生成失败 [{idx + 1}/{total}]: {e}")
            chunk["summary"] = _fallback_summary(content)

    return chunks


def _fallback_summary(content: str, max_chars: int = 200) -> str:
    """
    回退摘要：提取内容前 N 个字符，尽量在句末截断
    """
    if len(content) <= max_chars:
        return content.strip()
    truncated = content[:max_chars]
    # 尝试在最后一个句末标点处截断
    for punct in "。！？；\n":
        last_pos = truncated.rfind(punct)
        if last_pos > max_chars * 0.5:
            return truncated[:last_pos + 1].strip()
    return truncated.rstrip() + "..."


# ===================== 【Q&A 生成】 =====================

# Q&A 生成 Prompt 模板
QA_GENERATION_PROMPT_TPL = """你是一个专业的文档问答生成专家。
请根据以下文档内容，生成 {qa_count} 组高质量的问答对。

要求：
1. 问题应该针对文档的核心内容，具有实际意义
2. 答案必须完全基于文档内容，不能编造
3. 问题应该覆盖文档的不同方面（如定义、流程、要求、数据等）
4. 答案应简洁明了，直接回答问题
5. 问题应该能独立理解，不依赖上下文

输出格式（严格按此格式，每行一组，用 TAB 分隔问题和答案）：
问题1\t答案1
问题2\t答案2
问题3\t答案3

文档内容：
##############
{content}
##############

请生成 {qa_count} 组问答对："""


def _add_chunk_qa_pairs(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    为每个语义块生成 Q&A 问答对

    优先使用 LLM 生成高质量问答，LLM 不可用时回退到规则提取。
    """
    try:
        sys.path.insert(0, str(_CATEGORY_CHUNK_DIR))
        sys.path.insert(0, str(_RAG_DIR))
        from gen_chunk_utils import count_tokens
        from llm_client import call_llm
        llm_available = True
    except ImportError:
        logger.warning("gen_chunk_utils/llm_client 不可用，Q&A 使用规则提取回退")
        llm_available = False

    if not llm_available:
        for chunk in chunks:
            chunk["qa_pairs"] = _fallback_qa_generation(chunk)
        return chunks

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        content = chunk["content"]
        if not content.strip():
            chunk["qa_pairs"] = []
            continue

        try:
            qa_pairs = _generate_chunk_qa_pairs(content, call_llm)
            chunk["qa_pairs"] = qa_pairs
            if qa_pairs:
                logger.info(f"  Q&A [{idx + 1}/{total}]: 生成 {len(qa_pairs)} 组问答")
            else:
                logger.warning(f"  Q&A [{idx + 1}/{total}]: LLM 返回空，回退规则提取")
                chunk["qa_pairs"] = _fallback_qa_generation(chunk)
        except Exception as e:
            logger.warning(f"  Q&A 生成失败 [{idx + 1}/{total}]: {e}")
            chunk["qa_pairs"] = _fallback_qa_generation(chunk)

    return chunks


def _generate_chunk_qa_pairs(content: str, call_llm_func, qa_count: int = QA_PER_CHUNK) -> List[Dict[str, str]]:
    """
    使用 LLM 为文档块生成多组问答对

    Args:
        content: 文档块内容
        call_llm_func: LLM 调用函数
        qa_count: 生成问答对数量

    Returns:
        [{"question": "...", "answer": "..."}, ...]
    """
    # 截断过长内容，避免超出 LLM 上下文
    truncated_content = content[:6000] if len(content) > 6000 else content

    prompt = QA_GENERATION_PROMPT_TPL.format(
        qa_count=qa_count,
        content=truncated_content,
    )

    response = call_llm_func(prompt=prompt, stream=False, max_tokens=QA_LLM_MAX_TOKENS)
    if not response:
        return []

    # 解析 LLM 返回的问答对
    qa_pairs = []
    for line in response.strip().split('\n'):
        line = line.strip()
        if not line:
            continue

        # 尝试多种分隔符解析
        parts = None
        for sep in ['\t', '：', ':']:
            if sep in line:
                # 取第一个分隔符作为分隔点
                idx = line.index(sep)
                q = line[:idx].strip()
                a = line[idx + len(sep):].strip()
                if q and a:
                    # 去除问题前的序号（如 "1." "问题1："）
                    q = re.sub(r'^[\d]+[\.\u3001\uff0e]\s*', '', q)
                    q = re.sub(r'^问题\d*[\uff1a:]?\s*', '', q)
                    if q and a:
                        qa_pairs.append({"question": q, "answer": a})
                        break

        if len(qa_pairs) >= qa_count:
            break

    return qa_pairs


def _fallback_qa_generation(chunk: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    规则提取回退方案：基于文档结构和内容特征生成简单问答对

    提取策略：
    1. 基于标题生成"本章节主要内容是什么"类问题
    2. 基于表格内容生成数据查询类问题
    3. 基于关键数字/日期生成事实类问题
    """
    qa_pairs = []
    content = chunk.get("content", "")
    title = chunk.get("title", "")

    if not content.strip():
        return []

    # 策略 1：基于标题生成问题
    if title:
        qa_pairs.append({
            "question": f"{title} 的主要内容是什么？",
            "answer": _fallback_summary(content, max_chars=300),
        })

    # 策略 2：提取关键数字/日期生成事实类问题
    numbers = re.findall(r'\d+\.?\d*%?', content[:2000])
    if numbers and len(qa_pairs) < QA_PER_CHUNK:
        # 取前几个有意义的数字
        for num in numbers[:2]:
            # 找到数字所在的句子
            pattern = re.escape(num)
            match = re.search(r'[^。！？]*' + pattern + r'[^。！？]*[。！？]', content)
            if match:
                sentence = match.group(0).strip()
                qa_pairs.append({
                    "question": f"文档中关于 {num} 的相关描述是什么？",
                    "answer": sentence,
                })
            if len(qa_pairs) >= QA_PER_CHUNK:
                break

    # 策略 3：基于内容开头生成概述性问题
    if len(qa_pairs) < QA_PER_CHUNK and content.strip():
        first_sentence = content.split('。')[0] if '。' in content else content[:100]
        if first_sentence.strip():
            qa_pairs.append({
                "question": "这段文档的开头内容讲了什么？",
                "answer": first_sentence.strip() + "。" if not first_sentence.endswith("。") else first_sentence.strip(),
            })

    return qa_pairs[:QA_PER_CHUNK]


# ===================== 【输出组装】 =====================

def _build_output_chunks(groups: List[List[Dict]], filename: str = "") -> List[Dict[str, Any]]:
    """将分组结果组装为最终输出格式"""
    chunks = []
    current_title = ""

    for idx, group in enumerate(groups):
        # 追踪当前标题（只取真标题）
        for elem in group:
            if elem.get("type") == "title" and elem.get("_is_real_title", False):
                current_title = elem["content"].strip()
                break

        content_parts = []
        element_types = []
        pages = set()

        for elem in group:
            text = elem.get("content", "").strip()
            if text:
                content_parts.append(text)
                element_types.append(elem.get("type", "paragraph"))
            page = elem.get("metadata", {}).get("page_number")
            if page:
                pages.add(page)

        # 用换行连接（断行合并的元素内部已经拼好，不会有额外换行）
        content = "\n".join(content_parts)

        chunks.append({
            "index": idx,
            "filename": filename,
            "title": current_title,
            "content": content,
            "summary": "",  # 占位，由 _add_chunk_summaries 填充
            "qa_pairs": [],  # 占位，由 _add_chunk_qa_pairs 填充
            "element_types": element_types,
            "element_count": len(group),
            "char_count": len(content),
            "start_page": min(pages) if pages else None,
            "end_page": max(pages) if pages else None,
        })

    return chunks


# ===================== 【命令行测试】 =====================

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("用法: python semantic_chunker.py <文件路径> [strategy] [target_chars] [max_chars]")
        sys.exit(0)

    file_path = sys.argv[1]
    strategy = sys.argv[2] if len(sys.argv) > 2 else "fast"
    target = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_TARGET_CHARS
    max_c = int(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_MAX_CHARS

    print(f"\n{'='*60}")
    print(f"语义分块测试 (v2)")
    print(f"{'='*60}")
    print(f"文件: {file_path}")
    print(f"策略: {strategy}, 目标字符数: {target}, 最大字符数: {max_c}")

    chunks = semantic_chunk_from_file(file_path, strategy=strategy, target_chars=target, max_chars=max_c)

    print(f"\n共生成 {len(chunks)} 个语义块:\n")

    # 统计小碎片
    tiny_count = sum(1 for c in chunks if c["char_count"] < DEFAULT_MIN_CHUNK_CHARS)
    print(f"  小碎片数（<{DEFAULT_MIN_CHUNK_CHARS}字符）: {tiny_count}")
    print()

    for chunk in chunks:
        print(f"  [{chunk['index']}] 文件={chunk.get('filename', '(无)')}"
              f"  标题={chunk['title'][:30] if chunk['title'] else '(无)'}"
              f"  元素数={chunk['element_count']}  字符数={chunk['char_count']}")
        preview = chunk['content'][:120].replace('\n', ' ')
        print(f"       内容预览: {preview}...")
        # 显示 Q&A 对
        qa_pairs = chunk.get('qa_pairs', [])
        if qa_pairs:
            for qi, qa in enumerate(qa_pairs[:2]):
                print(f"       Q{qi+1}: {qa['question'][:60]}")
                print(f"       A{qi+1}: {qa['answer'][:60]}...")
        print()
