"""
deepdoc_semantic_chunker.py - deepdoc 解析结果的语义分块工具

读取 rag/case/gen/parsed/deepdoc 目录下的 deepdoc 解析 JSON 文件，
基于 semantic_chunker.py 的语义相关性算法进行分块，
最大长度不超过 512 token，输出到 rag/case/gen/chunked/deepdoc_semantic/。

输入格式（deepdoc 解析 JSON）：
  {
    "file_name": "xxx.pdf",
    "elements": [
      {"type": "paragraph", "content": "..."},
      {"type": "table", "content": "..."},
      ...
    ]
  }

输出格式（每个源文件对应一个 JSON）：
  {
    "source_file": "xxx.pdf",
    "total_chunks": 5,
    "chunks": [
      {
        "index": 0,
        "filename": "xxx.pdf",
        "source_file": "xxx.pdf",
        "title": "所属标题",
        "content": "组装后的完整文本",
        "summary": "LLM 摘要 / 回退摘要",
        "qa_pairs": [{"question": "...", "answer": "..."}, ...],
        "element_types": ["paragraph", "table"],
        "element_count": 3,
        "char_count": 680,
        "token_count": 450
      },
      ...
    ]
  }

用法：
  python deepdoc_semantic_chunker.py                        # 批量处理全部文件
  python deepdoc_semantic_chunker.py --input <目录路径>      # 指定输入目录
  python deepdoc_semantic_chunker.py --output <目录路径>     # 指定输出目录
  python deepdoc_semantic_chunker.py --max-tokens 512       # 指定最大 token 数
"""

import json
import os
import sys
import re
import time
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter

# ★ 不再调用 basicConfig(force=True)，避免覆盖主应用的日志配置
# 日志由 main.py 的 _setup_app_logging() 统一配置
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ===================== 【路径配置】 =====================

# 项目根目录（自动检测）
_SCRIPT_DIR = Path(__file__).resolve().parent
_CATEGORY_CHUNK_DIR = _SCRIPT_DIR.parent
_RAG_DIR = _CATEGORY_CHUNK_DIR.parent
_PROJECT_ROOT = _RAG_DIR.parent

# 默认输入/输出路径
DEFAULT_INPUT_DIR = str(_RAG_DIR / "case" / "gen" / "parsed" / "deepdoc")
DEFAULT_OUTPUT_DIR = str(_RAG_DIR / "case" / "gen" / "chunked" / "deepdoc_semantic")

# ===================== 【分块参数】 =====================

# 最大 token 数（用户要求 512）
DEFAULT_MAX_TOKENS = 1024

# token 估算：中文约 1.5 token/字，英文约 0.25 token/word
# 保守估计：中文 1 token ≈ 1.5 字符 → 1024 token ≈ 1536 字符
TOKEN_TO_CHAR_RATIO = 1.5  # 1 token ≈ 1.5 中文字符
DEFAULT_TARGET_CHARS = int(DEFAULT_MAX_TOKENS * TOKEN_TO_CHAR_RATIO * 0.9)  # 1382
DEFAULT_MAX_CHARS = int(DEFAULT_MAX_TOKENS * TOKEN_TO_CHAR_RATIO)  # 1536

# 最终输出硬限制：任何 chunk 不得超过此值（= DEFAULT_MAX_TOKENS × 1.5 = 1536 字符 ≈ 1024 token）
HARD_MAX_CHUNK_CHARS = DEFAULT_MAX_CHARS

# 最小块字符数（低于此值强制合并）
DEFAULT_MIN_CHUNK_CHARS = 80

# 语义相似度阈值
SIMILARITY_THRESHOLD = 0.10

# 标题上下文传播权重加成
TITLE_CONTEXT_BONUS = 0.08

# Q&A 生成数量：动态阈值（中位数），长文本 2 个，短文本 1 个
QA_PER_CHUNK_LONG = 2    # 长文本生成 2 个问答对
QA_PER_CHUNK_SHORT = 1   # 短文本生成 1 个问答对

# Q&A LLM 最大 Token 数
QA_LLM_MAX_TOKENS = 2048

# ===================== 【真标题模式】 =====================

REAL_TITLE_PATTERNS = [
    r'^[一二三四五六七八九十]+[、．.]',
    r'^\d+[\.、．]\s*\S',
    r'^[（\(][一二三四五六七八九十\d]+[）\)]',
    r'^第[一二三四五六七八九十\d]+[章节篇部条]',
    r'^(附则|总则|前言|目录|引言|概述|摘要|结论|参考文献|致谢)$',
]

# 强边界元素类型
STRONG_BOUNDARY_TYPES = {"table", "image", "equation"}
CONTENT_TYPES = {"paragraph", "list", "figure_caption", "page_header", "page_footer"}
SKIP_TYPES = {"page_number"}
SHORT_TITLE_MERGE_CHARS = 40


# ===================== 【Token 计数】 =====================

def count_tokens(text: str) -> int:
    """
    估算 token 数（无需加载分词器）

    中文按 1 token/1.5字符 估算，英文按 1 token/4字符 估算
    """
    if not text:
        return 0
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_words = len(re.findall(r'[a-zA-Z]+', text))
    numbers = len(re.findall(r'\d+', text))
    other = len(text) - chinese_chars - len(re.findall(r'[a-zA-Z]+', text)) - numbers
    return int(chinese_chars / TOKEN_TO_CHAR_RATIO + english_words * 0.75 + numbers * 0.5 + other * 0.3)


# ===================== 【文本相似度】 =====================

def _tokenize(text: str) -> List[str]:
    """轻量级分词：中文 2-gram + 3-gram，英文单词"""
    text = text.lower().strip()
    english_words = re.findall(r'[a-zA-Z]{2,}', text)
    chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
    bigrams = [chinese_chars[i] + chinese_chars[i + 1] for i in range(len(chinese_chars) - 1)]
    trigrams = [chinese_chars[i] + chinese_chars[i + 1] + chinese_chars[i + 2] for i in range(len(chinese_chars) - 2)]
    numbers = re.findall(r'\d+\.?\d*%?', text)
    return english_words + bigrams + trigrams + numbers


def _is_common_word(token: str) -> bool:
    """判断是否为常见虚词（低区分度）"""
    common = {
        "的", "了", "在", "是", "和", "与", "及", "等", "对", "为",
        "以", "从", "到", "由", "被", "把", "让", "给", "向", "于",
        "不", "也", "都", "就", "又", "还", "已", "将", "会", "能",
        "可以", "这个", "那个", "我们", "他们", "自己", "什么", "如何",
    }
    return token in common


def _text_similarity(text_a: str, text_b: str) -> float:
    """Jaccard 相似度"""
    tokens_a = set(_tokenize(text_a))
    tokens_b = set(_tokenize(text_b))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _weighted_similarity(text_a: str, text_b: str) -> float:
    """加权相似度（TF-IDF 风格）"""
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
    total_weight = 0.0
    shared_weight = 0.0
    for token in all_tokens:
        freq_a = counter_a.get(token, 0) / max(len(tokens_a), 1)
        freq_b = counter_b.get(token, 0) / max(len(tokens_b), 1)
        tf_weight = freq_a + freq_b
        idf_bonus = 1.0
        if re.match(r'^\d', token):
            idf_bonus = 1.5
        elif re.match(r'^[A-Z]', token) and len(token) >= 2:
            idf_bonus = 1.4
        elif len(token) >= 4 and not _is_common_word(token):
            idf_bonus = 1.2  # 较长且不常见的词
        weight = tf_weight * idf_bonus
        total_weight += weight
        if token in shared_tokens:
            shared_weight += weight * 1.3
    return min(shared_weight / max(total_weight, 1e-6), 1.0)


def _groups_are_related(group_a: List[Dict], group_b: List[Dict], shared_title: str = "") -> bool:
    """判断两个相邻组是否语义相关"""
    a_text = " ".join(e.get("content", "") for e in group_a)
    b_text = " ".join(e.get("content", "") for e in group_b)
    sim = _weighted_similarity(a_text, b_text)
    a_last_type = group_a[-1].get("type", "") if group_a else ""
    b_first_type = group_b[0].get("type", "") if group_b else ""
    type_bonus = 0.08 if (a_last_type in CONTENT_TYPES and b_first_type in CONTENT_TYPES) else 0.0
    title_bonus = 0.0
    if shared_title:
        a_has = any(shared_title[:6] in e.get("content", "") for e in group_a)
        b_has = any(shared_title[:6] in e.get("content", "") for e in group_b)
        if a_has and b_has:
            title_bonus = TITLE_CONTEXT_BONUS
    return (sim + type_bonus + title_bonus) >= SIMILARITY_THRESHOLD


# ===================== 【标题检测】 =====================

def _is_real_title(elem: Dict) -> bool:
    """判断 title 元素是否为真标题"""
    content = elem.get("content", "").strip()
    if len(content) > 60:
        return False
    for pattern in REAL_TITLE_PATTERNS:
        if re.match(pattern, content):
            return True
    if len(content) <= 15 and content and content[-1] not in "，。、；：！？…,.":
        return True
    return False


def _mark_real_titles(elements: List[Dict]) -> List[Dict]:
    """为每个 title 元素预标记是否为真标题（避免重复检测）"""
    result = []
    for elem in elements:
        new_elem = dict(elem)
        if elem.get("type") == "title":
            new_elem["_is_real_title"] = _is_real_title(elem)
        result.append(new_elem)
    return result


def _is_short_title(elem: Dict) -> bool:
    return len(elem.get("content", "").strip()) < SHORT_TITLE_MERGE_CHARS


def _merge_elements(elements: List[Dict]) -> Dict:
    """合并多个元素为一个"""
    contents = [e.get("content", "").strip() for e in elements if e.get("content", "").strip()]
    first = elements[0]
    merged_type = first.get("type", "paragraph")
    if merged_type == "title" and not first.get("_is_real_title", False):
        merged_type = "paragraph"
    return {
        "index": first.get("index", 0),
        "type": merged_type,
        "content": "".join(contents),
        "metadata": first.get("metadata", {}),
    }


# ===================== 【分块核心逻辑】 =====================

def _merge_broken_titles(elements: List[Dict]) -> List[Dict]:
    """合并被 PDF 排版拆断的连续短 title"""
    if len(elements) <= 1:
        return elements
    result = []
    i = 0
    while i < len(elements):
        elem = elements[i]
        if elem.get("type") == "title" and _is_short_title(elem):
            seq = [elem]
            j = i + 1
            while j < len(elements):
                nxt = elements[j]
                if nxt.get("type") == "title" and _is_short_title(nxt):
                    seq.append(nxt)
                    j += 1
                else:
                    break
            if len(seq) > 1 and not any(e.get("_is_real_title", False) for e in seq):
                result.append(_merge_elements(seq))
                i = j
                continue
            result.append(elem)
            i += 1
        else:
            result.append(elem)
            i += 1
    return result


def _is_trivial_table(elem: Dict) -> bool:
    """判断是否为空/无意义 table（deepdoc 解析 PPT/PDF 时产生的排版产物）"""
    if elem.get("type") != "table":
        return False
    content = elem.get("content", "").strip()
    # 内容极短（如只有 | 或空白）视为空 table
    if len(content) <= 20:
        return True
    # 只有分隔符字符，没有实际内容
    stripped = re.sub(r'[|\-\s\n\r]', '', content)
    return len(stripped) < 5


def _extract_inline_title(text: str) -> tuple:
    """从 paragraph 内容开头提取内联标题
    
    Returns:
        (title, remaining_text) 或 (None, original_text)
    """
    text = text.strip()
    if not text:
        return None, text
    first_line = text.split('\n')[0].strip()
    # 匹配常见标题模式
    for pattern in REAL_TITLE_PATTERNS:
        m = re.match(pattern, first_line)
        if m:
            # 标题是第一行，剩余是后面的内容
            remaining = text[len(first_line):].strip()
            return first_line, remaining if remaining else text
    # 短文本且不以标点结尾，可能是标题
    if len(first_line) <= 30 and first_line and first_line[-1] not in "，。、；：！？…,.：；":
        # 只有当后面还有其他内容时才算
        remaining = text[len(first_line):].strip()
        if remaining:
            return first_line, remaining
    return None, text


def _pre_group_by_boundaries(elements: List[Dict]) -> List[List[Dict]]:
    """按真标题 + 强边界预分组（使用预标记的 _is_real_title）
    
    空/无意义的 table 不作为强边界，直接合并到当前组。
    紧跟 paragraph 的 table（即使是有意义的）也合并到当前段落组，
    因为表格通常是前文段落的数据补充。
    """
    groups = []
    current = []
    prev_type = ""
    for elem in elements:
        etype = elem.get("type", "paragraph")
        if etype == "title" and elem.get("_is_real_title", False):
            if current:
                groups.append(current)
            current = [elem]
        elif etype == "title":
            current.append(elem)
        elif etype in STRONG_BOUNDARY_TYPES:
            if _is_trivial_table(elem):
                # 空 table 不作为边界，标记为跳过
                current.append(elem)
            elif prev_type == "paragraph" and current:
                # 紧跟段落的 table：合并到段落组（表格是段落的数据补充）
                current.append(elem)
            else:
                if current:
                    groups.append(current)
                groups.append([elem])
                current = []
        else:
            current.append(elem)
        prev_type = etype
    if current:
        groups.append(current)
    return groups


def _merge_small_groups(groups: List[List[Dict]], target_chars: int, min_chars: int) -> List[List[Dict]]:
    """合并过小的相邻组
    
    合并策略（保守合并，保留语义边界）：
    只合并真正的碎片（< 30 chars），不强制合并正常小组。
    正常小组如果合计 <= target_chars 且两者都较小，可以合并。
    
    这样 PPT 等“大量小组”文件能保留语义边界，
    而“少量大组”文件（如 docx/pdf）不受影响。
    """
    if len(groups) <= 1:
        return groups
    # 碎片阈值：只合并真正的微小碎片
    fragment_threshold = 30
    # 记录每个组的原始大小
    orig_sizes = [sum(len(e.get("content", "")) for e in g) for g in groups]
    merged = [groups[0]]
    prev_orig = orig_sizes[0]
    for i in range(1, len(groups)):
        curr = groups[i]
        curr_size = orig_sizes[i]
        merged_chars = sum(len(e.get("content", "")) for e in merged[-1])
        # 策略 1：当前组是碎片 → 强制合并到前组
        if curr_size < fragment_threshold:
            merged[-1] = merged[-1] + curr
            continue  # 不更新 prev_orig
        # 策略 2：前组是碎片 → 吸收当前组
        if prev_orig < fragment_threshold:
            merged[-1] = merged[-1] + curr
            prev_orig = curr_size
            continue
        # 策略 3：两者都较小且合计未达 target → 合并
        if (prev_orig <= target_chars // 3 and curr_size <= target_chars // 3
                and merged_chars + curr_size <= target_chars):
            merged[-1] = merged[-1] + curr
            prev_orig = curr_size
            continue
        # 否则不合并（保留语义边界）
        merged.append(curr)
        prev_orig = curr_size
    return merged


def _split_text_by_sentences(text: str, max_chars: int) -> List[str]:
    """将超长文本按句子/段落切分为不超过 max_chars 的片段
    
    切分策略（按优先级）：
    1. 按换行符切分（段落级别）
    2. 按中文句号/叹号/问号切分（句子级别）
    3. 按分号切分（表格行/子句级别）
    4. 按逗号切分（子句级别）
    5. 强制按字符数截断（最后手段）
    """
    if len(text) <= max_chars:
        return [text]
    # 第一层：按换行符切分
    paragraphs = text.split('\n')
    raw_chunks = []
    current = ""
    for para in paragraphs:
        if not para.strip():
            continue
        if current and len(current) + len(para) + 1 > max_chars:
            if current:
                raw_chunks.append(current.strip())
            current = para
        else:
            current = current + "\n" + para if current else para
    if current.strip():
        raw_chunks.append(current.strip())
    # 第二层：对超长片段按标点切分
    result = []
    for chunk in raw_chunks:
        if len(chunk) <= max_chars:
            result.append(chunk)
            continue
        # 尝试多种分隔符
        for sep_pattern in [r'(?<=[。！？])', r'(?<=[；;])', r'(?<=[，,])']:
            if len(chunk) <= max_chars:
                break
            sub_parts = re.split(sep_pattern, chunk)
            sub_parts = [p for p in sub_parts if p.strip()]
            if len(sub_parts) <= 1:
                continue  # 这个分隔符无效，尝试下一个
            # 用这个分隔符的结果重新组装
            temp = ""
            for part in sub_parts:
                if temp and len(temp) + len(part) + 1 > max_chars:
                    if temp:
                        result.append(temp.strip())
                    temp = part
                else:
                    temp = temp + part if not temp else temp + part
            if temp.strip():
                # 如果最后一段仍超长，继续用下一个分隔符处理
                if len(temp) > max_chars:
                    chunk = temp
                else:
                    result.append(temp.strip())
                    chunk = ""
            else:
                chunk = ""
        # 最后手段：强制截断
        if len(chunk) > max_chars:
            while chunk:
                if len(chunk) <= max_chars:
                    result.append(chunk.strip())
                    break
                # 在 max_chars 位置附近找空格或任意断点
                cut_pos = max_chars
                for sep in [' ', '\n', '，', '。', '；', '、']:
                    pos = chunk.rfind(sep, max_chars // 2, max_chars)
                    if pos > 0:
                        cut_pos = pos + 1
                        break
                result.append(chunk[:cut_pos].strip())
                chunk = chunk[cut_pos:]
    return result if result else [text]


def _split_table_by_rows(text: str, max_chars: int) -> List[str]:
    """将大表格内容按行切分，保持每行完整
    
    表格行不做标点切分，只按换行符分组。
    如果单行超过 max_chars，则强制截断。
    """
    lines = text.split('\n')
    non_empty = [l for l in lines if l.strip()]
    if not non_empty:
        return [text]
    chunks = []
    current = ""
    for line in non_empty:
        if len(line) > max_chars:
            # 单行超限：先保存当前累积，再强制截断该行
            if current:
                chunks.append(current.strip())
                current = ""
            # 强制截断超长行
            start = 0
            while start < len(line):
                end = min(start + max_chars, len(line))
                chunks.append(line[start:end].strip())
                start = end
        elif current and len(current) + len(line) + 1 > max_chars:
            # 当前累积加新行超限：保存累积，开始新累积
            chunks.append(current.strip())
            current = line
        else:
            current = current + "\n" + line if current else line
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text]


def _smart_split(elements: List[Dict], max_chars: int, similarity_threshold: float = SIMILARITY_THRESHOLD) -> List[List[Dict]]:
    """智能切分：在语义最不相似的位置切分（从30%处开始搜索最佳切分点）
    
    支持单元素超大时的强制切分。
    """
    if not elements:
        return []
    total_chars = sum(len(e.get("content", "")) for e in elements)
    if total_chars <= max_chars:
        return [elements]
    # 单元素超大：根据类型选择切分策略
    if len(elements) == 1:
        elem = elements[0]
        text = elem.get("content", "")
        etype = elem.get("type", "paragraph")
        # 表格元素按行切分，保持行完整；其他按句子/标点切分
        if etype == "table":
            parts = _split_table_by_rows(text, max_chars)
        else:
            parts = _split_text_by_sentences(text, max_chars)
        if len(parts) <= 1:
            return [elements]
        result = []
        for part in parts:
            new_elem = dict(elem)
            new_elem["content"] = part
            result.append([new_elem])
        return result
    # 多元素：计算相邻元素之间的相似度
    split_scores = []
    for i in range(len(elements) - 1):
        sim = _text_similarity(elements[i].get("content", ""), elements[i + 1].get("content", ""))
        split_scores.append((i, sim))
    # 从30%处开始搜索最低相似度位置（更早开始搜索以找到更好的切分点）
    cumulative = 0
    best_split = None
    for idx, sim in split_scores:
        cumulative += len(elements[idx].get("content", ""))
        if cumulative >= max_chars * 0.3:
            if best_split is None or sim < best_split[1]:
                best_split = (idx, sim)
        if cumulative >= max_chars:
            break
    if best_split is None:
        mid = len(elements) // 2
        best_split = (mid, 1.0)
    split_idx = best_split[0] + 1
    # 安全保护：防止死循环
    if split_idx <= 0 or split_idx >= len(elements):
        split_idx = max(1, len(elements) // 2)
    left = elements[:split_idx]
    right = elements[split_idx:]
    result = []
    result.extend(_smart_split(left, max_chars, similarity_threshold))
    result.extend(_smart_split(right, max_chars, similarity_threshold))
    return result


def _split_large_groups(groups: List[List[Dict]], max_chars: int, similarity_threshold: float = SIMILARITY_THRESHOLD) -> List[List[Dict]]:
    """对超过 max_chars 的组进行智能切分"""
    result = []
    for group in groups:
        total_chars = sum(len(e.get("content", "")) for e in group)
        if total_chars <= max_chars:
            result.append(group)
        else:
            result.extend(_smart_split(group, max_chars, similarity_threshold))
    return result


def _merge_undersized(groups: List[List[Dict]], min_chars: int, max_chars: int = None) -> List[List[Dict]]:
    """确保没有小于 min_chars 的碎片
    
    合并碎片时检查是否会导致超限，若超限则不合并。
    """
    if len(groups) <= 1:
        return groups
    result = [groups[0]]
    for i in range(1, len(groups)):
        curr_chars = sum(len(e.get("content", "")) for e in groups[i])
        prev_chars = sum(len(e.get("content", "")) for e in result[-1])
        if curr_chars < min_chars:
            # 碎片需要合并，但检查是否会超限
            if max_chars and prev_chars + curr_chars > max_chars:
                # 合并会超限，不合并，保留碎片
                result.append(groups[i])
            else:
                result[-1] = result[-1] + groups[i]
        else:
            result.append(groups[i])
    if len(result) > 1:
        first_chars = sum(len(e.get("content", "")) for e in result[0])
        second_chars = sum(len(e.get("content", "")) for e in result[1])
        if first_chars < min_chars:
            if max_chars and first_chars + second_chars > max_chars:
                pass  # 不合并
            else:
                result[1] = result[0] + result[1]
                result = result[1:]
    return result


# ===================== 【摘要生成】 =====================

def _fallback_summary(content: str, max_chars: int = 200) -> str:
    """回退摘要：提取前 N 字符，在句末截断"""
    if len(content) <= max_chars:
        return content.strip()
    truncated = content[:max_chars]
    for punct in "。！？；\n":
        last_pos = truncated.rfind(punct)
        if last_pos > max_chars * 0.5:
            return truncated[:last_pos + 1].strip()
    return truncated.rstrip() + "..."


def _add_chunk_summaries(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    批量为语义块生成 LLM 摘要（优先 LLM，回退截取）

    统一检测 LLM 可用性，避免每个 chunk 重复 import。
    """
    llm_available = False
    gen_chunk_summary_func = None
    try:
        sys.path.insert(0, str(_CATEGORY_CHUNK_DIR))
        sys.path.insert(0, str(_RAG_DIR))
        from gen_chunk_utils import gen_chunk_summary
        gen_chunk_summary_func = gen_chunk_summary
        llm_available = True
        print(f"✅ 摘要生成: gen_chunk_utils 导入成功，使用 LLM 生成摘要")
    except ImportError as e:
        logger.warning("gen_chunk_utils 不可用，使用回退摘要")
        print(f"⚠️ 摘要生成: gen_chunk_utils 导入失败，使用回退摘要: {e}")

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        content = chunk["content"]
        if not content.strip():
            chunk["summary"] = ""
            continue
        if llm_available and gen_chunk_summary_func:
            try:
                token_count = count_tokens(content)
                summary = gen_chunk_summary_func(content, token_count)
                if summary:
                    chunk["summary"] = summary
                    logger.info(f"  摘要 [{idx + 1}/{total}]: {summary[:50]}...")
                    print(f"  ✅ 摘要 [{idx + 1}/{total}]: {summary[:50]}...")
                    continue
            except Exception as e:
                logger.warning(f"  摘要生成失败 [{idx + 1}/{total}]: {e}")
                print(f"  ❌ 摘要生成失败 [{idx + 1}/{total}]: {e}")
        chunk["summary"] = _fallback_summary(content)
        logger.info(f"  摘要(回退) [{idx + 1}/{total}]: {chunk['summary'][:50]}...")
        print(f"  🔄 摘要(回退) [{idx + 1}/{total}]: {chunk['summary'][:50]}...")
    return chunks


# ===================== 【Q&A 生成】 =====================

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


def _fallback_qa_generation(chunk: Dict[str, Any], qa_count: int = QA_PER_CHUNK_SHORT) -> List[Dict[str, str]]:
    """规则提取回退方案：基于文档结构和内容特征生成简单问答对"""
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
    if numbers and len(qa_pairs) < qa_count:
        for num in numbers[:2]:
            pattern = re.escape(num)
            match = re.search(r'[^。！？]*' + pattern + r'[^。！？]*[。！？]', content)
            if match:
                sentence = match.group(0).strip()
                qa_pairs.append({
                    "question": f"文档中关于 {num} 的相关描述是什么？",
                    "answer": sentence,
                })
            if len(qa_pairs) >= qa_count:
                break
    # 策略 3：基于内容开头生成概述性问题
    if len(qa_pairs) < qa_count and content.strip():
        first_sentence = content.split('。')[0] if '。' in content else content[:100]
        if first_sentence.strip():
            qa_pairs.append({
                "question": "这段文档的开头内容讲了什么？",
                "answer": first_sentence.strip() + "。" if not first_sentence.endswith("。") else first_sentence.strip(),
            })
    return qa_pairs[:qa_count]


def _generate_chunk_qa_pairs(content: str, call_llm_func, qa_count: int = QA_PER_CHUNK_SHORT) -> List[Dict[str, str]]:
    """使用 LLM 为文档块生成多组问答对"""
    truncated_content = content[:6000] if len(content) > 6000 else content
    prompt = QA_GENERATION_PROMPT_TPL.format(qa_count=qa_count, content=truncated_content)
    response = call_llm_func(prompt=prompt, stream=False, max_tokens=QA_LLM_MAX_TOKENS)
    if not response:
        return []
    qa_pairs = []
    for line in response.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        for sep in ['\t', '：', ':']:
            if sep in line:
                idx = line.index(sep)
                q = line[:idx].strip()
                a = line[idx + len(sep):].strip()
                if q and a:
                    q = re.sub(r'^[\d]+[\.\u3001\uff0e]\s*', '', q)
                    q = re.sub(r'^问题\d*[\uff1a:]?\s*', '', q)
                    if q and a:
                        qa_pairs.append({"question": q, "answer": a})
                        break
        if len(qa_pairs) >= qa_count:
            break
    return qa_pairs


def _add_chunk_qa_pairs(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """批量为语义块生成 Q&A 问答对（LLM 优先，规则回退）

    使用动态阈值（当前批次内容长度的中位数）区分长/短文本：
    超过中位数的为长文本，生成 QA_PER_CHUNK_LONG 个问答对；
    低于中位数的为短文本，生成 QA_PER_CHUNK_SHORT 个问答对。
    """
    llm_available = False
    call_llm_func = None
    try:
        sys.path.insert(0, str(_RAG_DIR))
        from llm_client import call_llm
        call_llm_func = call_llm
        llm_available = True
        print(f"✅ Q&A 生成: llm_client 导入成功，使用 LLM 生成问答对")
    except ImportError as e:
        print(f"⚠️ Q&A 生成: llm_client 导入失败，使用规则提取回退: {e}")
        pass

    # 动态阈值：计算当前批次内容长度的中位数
    content_lengths = sorted(len(c.get("content", "")) for c in chunks if c.get("content", "").strip())
    if content_lengths:
        mid = len(content_lengths) // 2
        dynamic_threshold = content_lengths[mid] if len(content_lengths) % 2 == 1 \
            else (content_lengths[mid - 1] + content_lengths[mid]) / 2
    else:
        dynamic_threshold = 0
    logger.info(f"  Q&A 动态阈值: {dynamic_threshold:.0f} 字符 (范围: {min(content_lengths) if content_lengths else 0}~{max(content_lengths) if content_lengths else 0})")

    if not llm_available:
        logger.warning("llm_client 不可用，Q&A 全部使用规则提取回退")
        print("⚠️ llm_client 不可用，Q&A 全部使用规则提取回退")
        for idx, chunk in enumerate(chunks):
            qa_count = QA_PER_CHUNK_LONG if len(chunk.get("content", "")) > dynamic_threshold else QA_PER_CHUNK_SHORT
            chunk["qa_pairs"] = _fallback_qa_generation(chunk, qa_count=qa_count) if qa_count > 0 else []
            text_type = "长文本" if qa_count > QA_PER_CHUNK_SHORT else "短文本"
            logger.info(f"  Q&A(回退) [{idx + 1}/{len(chunks)}]: {text_type}, len={len(chunk.get('content', ''))} chars, 生成 {len(chunk['qa_pairs'])} 组问答")
        return chunks

    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        content = chunk["content"]
        if not content.strip():
            chunk["qa_pairs"] = []
            continue
        qa_count = QA_PER_CHUNK_LONG if len(content) > dynamic_threshold else QA_PER_CHUNK_SHORT
        text_type = "长文本" if qa_count > QA_PER_CHUNK_SHORT else "短文本"
        if qa_count == 0:
            chunk["qa_pairs"] = []
            continue
        try:
            qa_pairs = _generate_chunk_qa_pairs(content, call_llm_func, qa_count=qa_count)
            chunk["qa_pairs"] = qa_pairs
            if qa_pairs:
                logger.info(f"  Q&A [{idx + 1}/{total}]: 生成 {len(qa_pairs)} 组问答（{text_type}, len={len(content)}）")
                print(f"  ✅ Q&A [{idx + 1}/{total}]: 生成 {len(qa_pairs)} 组问答（{text_type}, len={len(content)}）")
            else:
                logger.warning(f"  Q&A [{idx + 1}/{total}]: LLM 返回空，回退规则提取（{text_type}）")
                print(f"  ⚠️ Q&A [{idx + 1}/{total}]: LLM 返回空，回退规则提取（{text_type}）")
                chunk["qa_pairs"] = _fallback_qa_generation(chunk, qa_count=qa_count)
                logger.info(f"  Q&A(回退) [{idx + 1}/{total}]: 规则提取 {len(chunk['qa_pairs'])} 组问答")
                print(f"  🔄 Q&A(回退) [{idx + 1}/{total}]: 规则提取 {len(chunk['qa_pairs'])} 组问答")
        except Exception as e:
            logger.warning(f"  Q&A 生成失败 [{idx + 1}/{total}]: {e}")
            print(f"  ❌ Q&A 生成失败 [{idx + 1}/{total}]: {e}")
            chunk["qa_pairs"] = _fallback_qa_generation(chunk, qa_count=qa_count)
            logger.info(f"  Q&A(回退) [{idx + 1}/{total}]: 规则提取 {len(chunk['qa_pairs'])} 组问答")
            print(f"  🔄 Q&A(回退) [{idx + 1}/{total}]: 规则提取 {len(chunk['qa_pairs'])} 组问答")
    return chunks


# ===================== 【超长块二次切分（1024 字符硬限制）】 =====================

def _split_table_aware(text: str, max_chars: int) -> List[str]:
    """表格感知切分：尽量在表格行边界断开

    策略：
    1. 按 \n 分行，累积行直到接近 max_chars
    2. 遇到表格行（含 |）时，优先在表格边界断开
    3. 单行超过 max_chars 时，在标点处柔性截断
    """
    lines = text.split('\n')
    non_empty = [l for l in lines if l.strip()]
    if not non_empty:
        return [text]

    chunks, current = [], ""
    for line in non_empty:
        # 单行超限：先保存累积，再柔性截断该行
        if len(line) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            # 在标点处柔性截断
            remaining = line
            while len(remaining) > max_chars:
                cut = max_chars
                for sep in [' ', '|', '，', '。', '；', '、', ',']:
                    pos = remaining.rfind(sep, max_chars // 2, max_chars)
                    if pos > 0:
                        cut = pos + 1
                        break
                chunks.append(remaining[:cut].strip())
                remaining = remaining[cut:]
            if remaining.strip():
                current = remaining.strip()
        elif '|' in line and current and len(current) + len(line) + 1 > max_chars * 0.85:
            # 当前行是表格行，且累积已接近 85% 上限 → 提前切一刀保持表格行完整
            chunks.append(current.strip())
            current = line
        elif current and len(current) + len(line) + 1 > max_chars:
            chunks.append(current.strip())
            current = line
        else:
            current = current + "\n" + line if current else line

    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text]


def _split_oversized_chunk(content: str, element_types: List[str], max_chars: int) -> List[str]:
    """将超过 max_chars 的块按类型选择切分策略"""
    if len(content) <= max_chars:
        return [content]
    has_table = "table" in element_types
    if has_table:
        parts = _split_table_aware(content, max_chars)
    else:
        parts = _split_text_by_sentences(content, max_chars)
    # 兜底：仍有超限片段则硬截断
    result = []
    for p in parts:
        if len(p) <= max_chars:
            result.append(p)
        else:
            for i in range(0, len(p), max_chars):
                seg = p[i:i + max_chars].strip()
                if seg:
                    result.append(seg)
    return result if result else [content]


# ===================== 【输出组装】 =====================

def _build_output_chunks(groups: List[List[Dict]], filename: str = "") -> List[Dict[str, Any]]:
    """将分组结果组装为最终输出格式（使用预标记的 _is_real_title，含页码追踪 + 1024 字符硬限制）"""
    chunks = []
    current_title = ""
    for idx, group in enumerate(groups):
        # 追踪当前标题（使用预标记字段）
        for elem in group:
            if elem.get("type") == "title" and elem.get("_is_real_title", False):
                current_title = elem["content"].strip()
                break
        content_parts = []
        element_types = []
        pages = set()
        for elem in group:
            # 跳过空/无意义 table 的内容
            if _is_trivial_table(elem):
                continue
            text = elem.get("content", "").strip()
            if text:
                content_parts.append(text)
                element_types.append(elem.get("type", "paragraph"))
            page = elem.get("metadata", {}).get("page_number")
            if page:
                pages.add(page)
        content = "\n".join(content_parts)
        # 如果没有 title 元素，尝试从 paragraph 内容提取内联标题
        if not current_title and content_parts:
            inline_title, _ = _extract_inline_title(content_parts[0])
            if inline_title:
                current_title = inline_title
        chunks.append({
            "index": idx,
            "source_file": filename,
            "title": current_title,
            "content": content,
            "summary": "",  # 占位，由 _add_chunk_summaries 填充
            "qa_pairs": [],  # 占位，由 _add_chunk_qa_pairs 填充
            "element_types": element_types,
            "element_count": len([e for e in group if not _is_trivial_table(e)]),
            "char_count": len(content),
            "start_page": min(pages) if pages else None,
            "end_page": max(pages) if pages else None,
        })

    # ── 最终长度兜底：超过 HARD_MAX_CHUNK_CHARS 的块进行二次切分 ──
    final_chunks = []
    split_count = 0
    for chunk in chunks:
        if chunk["char_count"] <= HARD_MAX_CHUNK_CHARS:
            final_chunks.append(chunk)
        else:
            # 超长块：根据元素类型选择切分策略
            parts = _split_oversized_chunk(
                chunk["content"], chunk["element_types"], HARD_MAX_CHUNK_CHARS
            )
            split_count += len(parts) - 1
            for p_idx, part in enumerate(parts):
                new_chunk = dict(chunk)
                new_chunk["content"] = part
                new_chunk["char_count"] = len(part)
                new_chunk["element_count"] = 1 if len(parts) > 1 else chunk["element_count"]
                final_chunks.append(new_chunk)
    if split_count > 0:
        logger.info(f"[输出组装] 超长块二次切分: {len(chunks)} → {len(final_chunks)} 块（拆分 {split_count} 个超长块，限制 {HARD_MAX_CHUNK_CHARS} 字符）")

    return final_chunks


# ===================== 【主入口：单文件分块】 =====================

def semantic_chunk_deepdoc(
    elements: List[Dict],
    filename: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    target_chars: int = DEFAULT_TARGET_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    summarize: bool = True,
    generate_qa: bool = True,
) -> List[Dict[str, Any]]:
    """
    对 deepdoc 解析的元素列表进行语义分块

    Args:
        elements: deepdoc 解析的元素列表
        filename: 源文件名
        max_tokens: 最大 token 数（默认 512）
        target_chars: 目标字符数
        max_chars: 最大字符数
        min_chunk_chars: 最小块字符数
        summarize: 是否为每个语义块生成 LLM 摘要
        generate_qa: 是否为每个语义块生成 Q&A 问答对

    Returns:
        语义块列表
    """
    if not elements:
        return []

    # 1. 过滤无用元素
    filtered = [e for e in elements
                if e.get("type") not in SKIP_TYPES
                and e.get("content", "").strip()]
    if not filtered:
        return []

    # 2. 合并断行 title
    merged = _merge_broken_titles(filtered)

    # 3. 预标记真标题（避免后续重复检测）
    marked = _mark_real_titles(merged)

    # 4. 按真标题 + 强边界预分组
    groups = _pre_group_by_boundaries(marked)

    # 5. 合并过小的相邻组
    groups = _merge_small_groups(groups, target_chars, min_chunk_chars)

    # 6. 切分过大的组（确保不超过 max_chars ≈ 1024 token）
    groups = _split_large_groups(groups, max_chars, SIMILARITY_THRESHOLD)

    # 7. 最终合并确保无碎片（但不超过 max_chars）
    groups = _merge_undersized(groups, min_chunk_chars, max_chars)

    # 8. 组装输出
    chunks = _build_output_chunks(groups, filename=filename)

    # 9. 批量生成 LLM 摘要
    if summarize:
        print(f"\n{'='*40}")
        print(f"📝 开始生成 LLM 摘要 ({len(chunks)} 个语义块)")
        print(f"{'='*40}")
        chunks = _add_chunk_summaries(chunks)
        print(f"✅ 摘要生成完成")

    # 10. 批量生成 Q&A 问答对
    if generate_qa:
        print(f"\n{'='*40}")
        print(f"❓ 开始生成 Q&A 问答对 ({len(chunks)} 个语义块)")
        print(f"{'='*40}")
        chunks = _add_chunk_qa_pairs(chunks)
        print(f"✅ Q&A 生成完成")

    logger.info(f"语义分块完成: {len(elements)} 个元素 → {len(chunks)} 个语义块")
    return chunks


# ===================== 【批量处理】 =====================

def batch_chunk(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    max_tokens: int = DEFAULT_MAX_TOKENS,
):
    """
    批量处理 deepdoc 解析结果
    """
    os.makedirs(output_dir, exist_ok=True)

    json_files = sorted([
        f for f in os.listdir(input_dir)
        if f.endswith(".json") and not f.startswith("_")
    ])

    if not json_files:
        logger.warning(f"输入目录无 JSON 文件: {input_dir}")
        return

    logger.info("=" * 60)
    logger.info("deepdoc 语义分块")
    logger.info("=" * 60)
    logger.info(f"  输入目录: {input_dir}")
    logger.info(f"  输出目录: {output_dir}")
    logger.info(f"  文件数量: {len(json_files)}")
    logger.info(f"  最大 token: {max_tokens}")
    logger.info(f"  目标字符: {DEFAULT_TARGET_CHARS}, 最大字符: {DEFAULT_MAX_CHARS}")
    logger.info("=" * 60)

    total_chunks = 0
    total_files = 0
    failed_files = 0
    all_stats = []

    for idx, fname in enumerate(json_files):
        fpath = os.path.join(input_dir, fname)

        # 预计算输出路径，用于判断是否已处理过
        # 需要先读取文件获取 source_name 才能计算输出文件名，
        # 因此用 fname 的 hash 作为预判断依据（与后续实际输出文件名一致）
        _pre_hash = hashlib.md5(fname.encode()).hexdigest()[:8]
        # 先尝试快速判断：扫描已有输出文件中是否有匹配此 hash 的
        # （避免重复读取和解析大 JSON）
        _already_done = any(
            f.endswith(f"_{_pre_hash}.json")
            for f in os.listdir(output_dir)
            if f.endswith(".json")
        ) if os.path.isdir(output_dir) else False
        if _already_done:
            logger.info(f"[{idx + 1}/{len(json_files)}] 跳过（已存在输出）: {fname}")
            total_files += 1
            continue

        logger.info(f"\n[{idx + 1}/{len(json_files)}] 处理: {fname}")

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 提取元素列表
            if isinstance(data, list):
                elements = data
                source_name = fname
            elif isinstance(data, dict):
                elements = data.get("elements", [])
                source_name = data.get("file_name", fname)
            else:
                logger.warning(f"  跳过: 未知格式")
                failed_files += 1
                continue

            if not elements:
                logger.warning(f"  跳过: 无有效元素")
                failed_files += 1
                continue

            # 语义分块
            t0 = time.time()
            chunks = semantic_chunk_deepdoc(
                elements,
                filename=source_name,
                max_tokens=max_tokens,
            )
            elapsed = (time.time() - t0) * 1000

            # 为每个 chunk 补充 token_count（分块阶段不计算，统一在此统计）
            for c in chunks:
                c["token_count"] = count_tokens(c["content"])

            # 统计
            total_chars = sum(c["char_count"] for c in chunks)
            total_toks = sum(c["token_count"] for c in chunks)
            over_limit = sum(1 for c in chunks if c["token_count"] > max_tokens)

            logger.info(f"  -> {len(elements)} 元素 → {len(chunks)} 语义块"
                        f"  总字符={total_chars}  总token≈{total_toks}"
                        f"  超限={over_limit}  耗时={elapsed:.0f}ms")

            # 输出文件
            output_data = {
                "source_file": source_name,
                "parse_json": fname,
                "total_chunks": len(chunks),
                "max_tokens_limit": max_tokens,
                "total_chars": total_chars,
                "total_tokens": total_toks,
                "chunks": chunks,
            }

            # 输出文件名：deepdoc_semantic_<源文件名去扩展>_<源文件类型>_<hash>.json
            name_stem = Path(source_name).stem
            name_ext = Path(source_name).suffix.lstrip('.')  # 源文件类型（如 pdf、docx、pptx）
            name_hash = hashlib.md5(fname.encode()).hexdigest()[:8]
            out_fname = f"deepdoc_semantic_{name_stem}_{name_ext}_{name_hash}.json"
            out_path = os.path.join(output_dir, out_fname)

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            logger.info(f"  -> 已保存: {out_fname}")

            total_chunks += len(chunks)
            total_files += 1

            all_stats.append({
                "source_file": source_name,
                "parse_json": fname,
                "output_file": out_fname,
                "elements": len(elements),
                "chunks": len(chunks),
                "total_chars": total_chars,
                "total_tokens": total_toks,
                "over_limit": over_limit,
                "elapsed_ms": round(elapsed, 1),
            })

        except Exception as e:
            logger.error(f"  处理失败: {e}")
            failed_files += 1
            continue

    # 输出统计摘要
    summary_path = os.path.join(output_dir, "_chunk_summary.json")
    summary_data = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "max_tokens_limit": max_tokens,
        "total_files": total_files,
        "failed_files": failed_files,
        "total_chunks": total_chunks,
        "files": all_stats,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("批量分块完成")
    logger.info(f"  成功: {total_files}/{len(json_files)}")
    logger.info(f"  失败: {failed_files}/{len(json_files)}")
    logger.info(f"  总分块数: {total_chunks}")
    logger.info(f"  统计摘要: {summary_path}")
    logger.info("=" * 60)


# ===================== 【命令行入口】 =====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="deepdoc 语义分块工具")
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT_DIR, help="输入目录路径")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT_DIR, help="输出目录路径")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="最大 token 数")
    args = parser.parse_args()

    batch_chunk(
        input_dir=args.input,
        output_dir=args.output,
        max_tokens=args.max_tokens,
    )
