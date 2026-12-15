"""
分块算法（PIPELINE.md 步骤 6 + 步骤 8 的核心）
==============================================

三个主要函数：
1. split_by_exist_title: 按标题切成「准父块」（PIPELINE 6a）
2. merge_small_chunks:   把碎块合并到阈值（PIPELINE 6b）
3. fine_grained_chunk:   细粒度切分（PIPELINE 8），内部调 split_overlength_elem

注意：
- 父块阶段用「字符数」衡量长度（get_chunk_char_length）
- 细粒度阶段用「token 数」衡量长度（get_elem_token_length）
"""
from typing import List, Dict, Any, Optional

from core.token_utils import split_text_by_sentences, split_text_by_tokens, count_tokens
from core.element_parser import get_chunk_char_length, get_elem_token_length, _extract_elem_text
from config import MIN_TAIL_RATIO, LOG_DETAIL_CHUNK
from utils.logger import logger


# ====================================================================================
# PIPELINE 步骤 6a：按标题切成「准父块」
# ====================================================================================
def split_by_exist_title(elements: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """
    遇到 title 就开新块。
    特殊处理：第一个 title 出现之前的元素（如封面、目录前的简介）单独归到首块。
    """
    chunks = []
    if not elements:
        return chunks
    current = []
    first_title_seen = False
    for elem in elements:
        is_title = elem.get("type") == "title"
        if is_title:
            # 当前 buffer 有内容 → 封箱，新块从该 title 开始
            if current:
                chunks.append(current)
            current = [elem]
            first_title_seen = True
        else:
            # 第一个 title 之前的元素归到首块；之后的正常累积
            if current or not first_title_seen:
                current.append(elem)
    if current:
        chunks.append(current)
    return chunks


# ====================================================================================
# PIPELINE 步骤 6b：合并碎块到阈值
# ====================================================================================
def merge_small_chunks(
    chunks: List[List[Dict[str, Any]]],
    min_threshold: int,
    max_chars: Optional[int] = None,
) -> List[List[Dict[str, Any]]]:
    """
    从左到右把 title_chunk 整块往 buffer 里塞，达到封箱条件就真正封一个父块。

    封箱条件（满足任一即封）：
        1. 字符累计 ≥ min_threshold（原有「下限」逻辑，避免碎块）
        2. max_chars 非空 且 buffer + 当前 title_chunk 会超过 max_chars

    当某个 title_chunk 整块会让 buffer 超上限时，**只对这一个 title_chunk 退化为按元素粒度**：
    把能塞下的元素塞当前 buffer（塞满即封箱），剩下的元素进新 buffer。
    其他 title_chunk 仍然按整块塞，保留 title 边界语义。

    注意：
    - 全程用字符数（不依赖 tokenizer），跟 min_threshold 一致
    - 单个 title_chunk 自身超 max_chars 时会被切成多块（从第二块起无 title，merge_type=no_title_prefix）
    - 最后一个 buffer 不满阈值也会被封箱（不丢数据）
    """
    if not chunks:
        return []
    result = []
    buffer: List[Dict[str, Any]] = []
    buffer_len = 0

    for chunk in chunks:
        chunk_len = get_chunk_char_length(chunk)
        will_overflow = bool(max_chars) and buffer_len + chunk_len > max_chars

        if will_overflow:
            # 整块塞会超上限 → 退化为按元素塞，过程中触发封箱
            for elem in chunk:
                elem_len = len(_extract_elem_text(elem, elem.get("type", "")))

                # 塞前预测：buffer 非空 且 加上这个元素会超 max_chars → 先封箱
                if buffer and buffer_len + elem_len > max_chars:
                    result.append(buffer)
                    buffer = []
                    buffer_len = 0

                buffer.append(elem)
                buffer_len += elem_len
        else:
            # 整块塞不超上限 → 直接 extend（保留原语义）
            buffer.extend(chunk)
            buffer_len += chunk_len

        # 塞后判断：达字符下限 → 封箱（原逻辑保留）
        if buffer_len >= min_threshold:
            result.append(buffer)
            buffer = []
            buffer_len = 0

    # 尾部兜底：最后不满阈值也保留
    if buffer:
        # 碎尾优化：如果前面已有父块且当前 buffer 太小（< min_threshold），
        # 直接并入上一个父块，避免尾部"谢谢观看"/"THANKS"等小尾巴独立成块
        if result and buffer_len < min_threshold:
            result[-1].extend(buffer)
        else:
            result.append(buffer)
    return result


# ====================================================================================
# PIPELINE 步骤 8a：拆超长单个元素
# ====================================================================================
def split_overlength_elem(elem: Dict[str, Any], max_tokens: int) -> List[Dict[str, Any]]:
    """
    单个元素 token 超过 max_tokens 就拆。每种 type 拆法不同：
        - 文本类（title/paragraph/list/equation...）→ 按句子拆
        - table → html 按配额切（caption/footnote 固定保留）
        - image → image_summary 按配额切（caption/footnote 固定保留）
        - chart → content 和 summary 按比例分配配额，再配对切片（最复杂）
        - code/algorithm → 按 token 切

    每个子片段打 is_split / split_index / split_total 标记，下游能识别这是被拆出来的。
    """
    elem_type = elem.get("type", "")
    if not elem_type:
        return [elem]

    # 不超长 → 原样返回
    full_len = get_elem_token_length(elem)
    if full_len <= max_tokens:
        return [elem]

    result = []

    # ---------- 文本类：按句子拆 ----------
    if elem_type in ("title", "paragraph", "list", "index", "page_footnote", "page_aside_text", "equation_interline"):
        content = elem.get("content", "")
        if not content.strip():
            return [elem]
        sub_chunks = split_text_by_sentences(content, max_tokens)
        for idx, ck in enumerate(sub_chunks):
            new_e = elem.copy()
            new_e["content"] = ck
            new_e["is_split"] = True
            new_e["split_index"] = idx
            new_e["split_total"] = len(sub_chunks)
            result.append(new_e)
        return result

    # ---------- 表格：先切 html 再切 summary，caption/footnote 跟随 content ----------
    elif elem_type == "table":
        cap = elem.get("table_caption", "")
        foot = elem.get("table_footnote", "")
        html = elem.get("html", "")
        summary = elem.get("table_summary", "")

        fragments = []   # 每项 = (html片, summary片, caption片, footnote片)

        # 阶段 1：切 html（content）
        # caption 跟第 0 片，footnote 跟最后一片，中间片不带
        if html.strip():
            html_subs = split_text_by_tokens(html, max_tokens)
            n_html = len(html_subs)
            for i, sub in enumerate(html_subs):
                c = cap if i == 0 else ""
                f = foot if i == n_html - 1 else ""
                fragments.append((sub, "", c, f))

        # 阶段 2：切 summary（按句子打包，保句子完整）
        # summary 子片段完全独立，不带 caption/footnote
        if summary.strip():
            sum_subs = split_text_by_sentences(summary, max_tokens)
            for sub in sum_subs:
                fragments.append(("", sub, "", ""))

        # 极端兜底：没切出任何片段（理论上 full_len > max_tokens 不会走到这）
        if not fragments or len(fragments) == 1:
            return [elem]

        total = len(fragments)
        for idx, (h, s, c, f) in enumerate(fragments):
            new_e = elem.copy()
            new_e["html"] = h
            new_e["table_summary"] = s
            new_e["table_caption"] = c
            new_e["table_footnote"] = f
            new_e["is_split"] = True
            new_e["split_index"] = idx
            new_e["split_total"] = total
            result.append(new_e)
        return result

    # ---------- 图片：caption/footnote 固定保留，summary 按配额切 ----------
    elif elem_type == "image":
        summary = elem.get("image_summary", "")
        if not summary:
            return [elem]
        cap = elem.get("image_caption", "")
        foot = elem.get("image_footnote", "")
        fixed_parts = []
        if cap: fixed_parts.append(f"图片说明：{cap}")
        fixed_parts.append("图片摘要：")
        if foot: fixed_parts.append(f"图片注释：{foot}")
        fixed_tok = count_tokens("\n".join(fixed_parts))
        if fixed_tok >= max_tokens:
            return [elem]
        avail = max_tokens - fixed_tok
        sum_sub = split_text_by_tokens(summary, avail)
        for idx, ck in enumerate(sum_sub):
            new_e = elem.copy()
            new_e["image_summary"] = ck
            new_e["is_split"] = True
            new_e["split_index"] = idx
            new_e["split_total"] = len(sum_sub)
            result.append(new_e)
        return result

    # ---------- 图表：先切 content 再切 summary，caption/footnote 跟随 content ----------
    elif elem_type == "chart":
        cap = elem.get("chart_caption", "")
        foot = elem.get("chart_footnote", "")
        content_text = elem.get("content", "")
        summary_text = elem.get("chart_summary", "")

        fragments = []   # 每项 = (content片, summary片, caption片, footnote片)

        # 阶段 1：切 content（图表数据 JSON/CSV）
        # caption 跟第 0 片，footnote 跟最后一片
        if content_text.strip():
            c_subs = split_text_by_tokens(content_text, max_tokens)
            n_c = len(c_subs)
            for i, sub in enumerate(c_subs):
                c_str = cap if i == 0 else ""
                f_str = foot if i == n_c - 1 else ""
                fragments.append((sub, "", c_str, f_str))

        # 阶段 2：切 summary（按句子打包，保句子完整）
        if summary_text.strip():
            s_subs = split_text_by_sentences(summary_text, max_tokens)
            for sub in s_subs:
                fragments.append(("", sub, "", ""))

        if not fragments or len(fragments) == 1:
            return [elem]

        total = len(fragments)
        for idx, (c, s, cap_s, foot_s) in enumerate(fragments):
            new_e = elem.copy()
            new_e["content"] = c
            new_e["chart_summary"] = s
            new_e["chart_caption"] = cap_s
            new_e["chart_footnote"] = foot_s
            new_e["is_split"] = True
            new_e["split_index"] = idx
            new_e["split_total"] = total
            result.append(new_e)
        return result

    # ---------- 代码 / 算法：caption 固定保留，content 按 token 切 ----------
    elif elem_type in ("code", "algorithm"):
        cap = elem.get("caption", "")
        code = elem.get("content", "")
        if not code:
            return [elem]
        prefix = "代码标题：" if elem_type == "code" else "算法标题："
        content_prefix = "代码内容：" if elem_type == "code" else "算法内容："
        fixed_parts = []
        if cap: fixed_parts.append(f"{prefix}{cap}")
        fixed_parts.append(content_prefix)
        fixed_tok = count_tokens("\n".join(fixed_parts))
        if fixed_tok >= max_tokens:
            return [elem]
        avail = max_tokens - fixed_tok
        code_sub = split_text_by_tokens(code, avail)
        for idx, ck in enumerate(code_sub):
            new_e = elem.copy()
            new_e["content"] = ck
            new_e["is_split"] = True
            new_e["split_index"] = idx
            new_e["split_total"] = len(code_sub)
            result.append(new_e)
        return result

    # ---------- 其他类型不拆 ----------
    else:
        return [elem]


# ====================================================================================
# PIPELINE 步骤 8b：按 512 token 装箱 + 尾块合并 + 中间小块合并
# ====================================================================================
def fine_grained_chunk(
    elements: List[Dict[str, Any]],
    target_tokens: int,
    father_chunk_id: str = "",
) -> List[List[Dict[str, Any]]]:
    """
    把一个父块的元素拆成多个细粒度块，每块 ≈ target_tokens。

    流程：
    1. 先 split_overlength_elem 把超长单个元素拆开（拿到所有 fragments）
    2. 顺序装箱：累加 token 超 target 就封一块
    3. 尾块合并：最后一块 < target × MIN_TAIL_RATIO(0.4) 时并入倒数第二块
    4. 中间小块合并：扫描所有 chunk，把 < min_tail 的中间小块并入相邻块（优先往上）

    father_chunk_id 仅用于日志追溯，不影响算法逻辑。
    """
    if not elements:
        return []

    # 步骤 1：拆超长元素，拿到所有 fragments
    all_frags = []
    for elem in elements:
        all_frags.extend(split_overlength_elem(elem, target_tokens))

    # 步骤 2：顺序装箱
    chunks = []
    current = []
    current_len = 0
    for frag in all_frags:
        flen = get_elem_token_length(frag)
        if current_len == 0:
            # 空箱：直接放（哪怕单个 frag 就超 target，也只能独立成块）
            current.append(frag)
            current_len = flen
        elif current_len + flen <= target_tokens:
            current.append(frag)
            current_len += flen
        else:
            # 装不下：封箱，开新块
            chunks.append(current)
            current = [frag]
            current_len = flen
    if current:
        chunks.append(current)

    min_tail = int(target_tokens * MIN_TAIL_RATIO)

    # 步骤 2 日志：装箱完成后每个块的 token 数
    if LOG_DETAIL_CHUNK and chunks:
        chunk_lens = [sum(get_elem_token_length(e) for e in c) for c in chunks]
        logger.info(f"父块 {father_chunk_id} 装箱完成 {len(chunks)} 块: {chunk_lens}")

    # 步骤 3：尾块合并（避免最后一块太小）
    if len(chunks) >= 2:
        last_len = sum(get_elem_token_length(e) for e in chunks[-1])
        if last_len < min_tail:
            if LOG_DETAIL_CHUNK:
                logger.info(f"父块 {father_chunk_id} 尾块合并: 最后一块 {last_len} < {min_tail}，并入倒数第二块")
            chunks[-2].extend(chunks[-1])
            chunks.pop()

    # 步骤 4：中间小块合并（处理被夹在大块之间的碎屑）
    # 扫描所有 chunk，遇到 < min_tail 的小块就并入相邻块（优先往上，往上不行往下）
    # 合并后不递增 i，下一轮重新评估新 chunks[i]（可能是另一个小块）
    i = 0
    merge_count = 0
    while i < len(chunks):
        cur_len = sum(get_elem_token_length(e) for e in chunks[i])
        if cur_len >= min_tail:
            i += 1
            continue

        # 当前是小块，尝试合并
        merged = False
        if i > 0:
            # 优先往上合
            prev_len = sum(get_elem_token_length(e) for e in chunks[i-1])
            chunks[i-1].extend(chunks[i])
            chunks.pop(i)
            merged = True
            merge_count += 1
            if LOG_DETAIL_CHUNK:
                logger.info(f"父块 {father_chunk_id} 中间小块合并: 第 {i} 块 {cur_len} token → 前一块 {prev_len} → {prev_len + cur_len}")
        elif i < len(chunks) - 1:
            # 没有上一个块（i == 0），往下合
            next_len = sum(get_elem_token_length(e) for e in chunks[i+1])
            chunks[i+1] = chunks[i] + chunks[i+1]
            chunks.pop(i)
            merged = True
            merge_count += 1
            if LOG_DETAIL_CHUNK:
                logger.info(f"父块 {father_chunk_id} 中间小块合并: 第 {i} 块 {cur_len} token → 后一块 {next_len} → {next_len + cur_len}")

        if not merged:
            # 既没上一个也没下一个 → 整个父块只有这一个 chunk，无法合并
            i += 1
        # 合并了就不递增 i，下一轮重新评估新 chunks[i]

    if LOG_DETAIL_CHUNK and merge_count > 0:
        final_lens = [sum(get_elem_token_length(e) for e in c) for c in chunks]
        logger.info(f"父块 {father_chunk_id} 中间小块合并完成: {merge_count} 次合并，最终 {len(chunks)} 块: {final_lens}")

    return chunks
