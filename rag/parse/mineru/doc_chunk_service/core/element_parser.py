"""
元素标准化 + 文本拼接
=====================

职责：
1. convert_single_element: 把 MinerU 复杂嵌套结构 → 扁平统一的元素 dict
2. _extract_elem_text / _extract_plain_text: 从元素拼出文本（前者带「标题：」等前缀给 LLM 看，
   后者纯文本给检索/token 计数用）
3. build_father_chunk_text / build_fine_chunk_content: 整块拼接

调用关系：
    main.py → convert_single_element() 处理每个元素
            → build_father_chunk_text() 拼父块纯文本（写 summary 节点的 content_text）
            → build_fine_chunk_content() 拼细粒度块文本（写 fine chunk 的 content 字段）
"""
import os
from typing import Optional, List, Dict, Any

from utils.common import safe_strip, join_span_text, strip_html_tags
from dependencies.llm_wrapper import gen_image_summary, gen_table_summary
from core.token_utils import count_tokens
from config import MAX_CHUNK_TEXT_LENGTH, ELEM_TRUNCATE_LENGTH, ENABLE_IMAGE_SUMMARY, ENABLE_CHART_SUMMARY


# ====================================================================================
# 图片摘要缓存
# ====================================================================================
# 同一张图片可能在文档里出现多次（pptx 的 logo、页眉页脚的装饰图等），
# 不缓存会导致同一张图多次调 LLM 看图说话，浪费时间和成本，且每次 summary 还可能不一样。
# 按 image_source 绝对路径做 key 缓存，相同路径直接复用。
# 缓存生命周期 = FastAPI 进程内（模块只加载一次），跨请求累积复用。
_IMAGE_SUMMARY_CACHE: Dict[str, str] = {}


def _get_image_summary_with_cache(img_path: str, enabled: bool) -> str:
    """
    带缓存的看图说话：同一张图（按绝对路径）只调一次 LLM，后续直接返回缓存。
    被 image 和 chart 元素共用（都走看图说话）。
    """
    if not img_path or not os.path.exists(img_path):
        return ""
    if img_path in _IMAGE_SUMMARY_CACHE:
        return _IMAGE_SUMMARY_CACHE[img_path]
    summary = gen_image_summary(img_path, enabled=enabled)
    _IMAGE_SUMMARY_CACHE[img_path] = summary
    return summary


# ====================================================================================
# 文本拼接：给 LLM 看的版本（带「表格标题：」「图片说明：」等前缀，table 保留 html 标签）
# 用于 extract_chunk_all_text → gen_chunk_summary（让 LLM 知道每段是什么类型）
# ====================================================================================
def _extract_elem_text(elem: Dict[str, Any], elem_type: str) -> str:
    """带类型前缀的文本（给 LLM 看摘要用）"""
    if elem_type in ("title", "paragraph", "list", "index", "page_footnote", "page_aside_text"):
        return safe_strip(elem.get("content"))
    if elem_type == "table":
        # table 这里保留 html 原文（带标签），让 LLM 看到结构
        parts = []
        cap = safe_strip(elem.get("table_caption"))
        html = safe_strip(elem.get("html"))
        summary = safe_strip(elem.get("table_summary"))
        foot = safe_strip(elem.get("table_footnote"))
        if cap: parts.append(f"表格标题：{cap}")
        if html: parts.append(f"表格内容：{html}")
        if summary: parts.append(f"表格摘要：{summary}")
        if foot: parts.append(f"表格注释：{foot}")
        return "\n".join(parts)
    if elem_type == "image":
        parts = []
        cap = safe_strip(elem.get("image_caption"))
        summary = safe_strip(elem.get("image_summary"))
        foot = safe_strip(elem.get("image_footnote"))
        if cap: parts.append(f"图片说明：{cap}")
        if summary: parts.append(f"图片摘要：{summary}")
        if foot: parts.append(f"图片注释：{foot}")
        return "\n".join(parts)
    if elem_type == "chart":
        parts = []
        cap = safe_strip(elem.get("chart_caption"))
        data = safe_strip(elem.get("content"))
        summary = safe_strip(elem.get("chart_summary"))
        foot = safe_strip(elem.get("chart_footnote"))
        if cap: parts.append(f"图表标题：{cap}")
        if data: parts.append(f"图表数据：{data}")
        if summary: parts.append(f"图表摘要：{summary}")
        if foot: parts.append(f"图表注释：{foot}")
        return "\n".join(parts)
    if elem_type == "equation_interline":
        eq = safe_strip(elem.get("content"))
        return f"公式：{eq}" if eq else ""
    if elem_type in ("code", "algorithm"):
        parts = []
        cap = safe_strip(elem.get("caption"))
        code = safe_strip(elem.get("content"))
        if cap: parts.append(f"代码标题：{cap}")
        if code: parts.append(f"代码内容：{code}")
        return "\n".join(parts)
    return ""


def extract_chunk_all_text(chunk: List[Dict[str, Any]]) -> str:
    """
    拼出整块文本送 LLM 摘要，带字符上限保护。
    超过 MAX_CHUNK_TEXT_LENGTH 时按元素级截断（每个元素保留 ELEM_TRUNCATE_LENGTH 字符）。
    """
    pieces = []
    for elem in chunk:
        text = _extract_elem_text(elem, elem.get("type", ""))
        if text:
            pieces.append(text)
    total = sum(len(p) for p in pieces)
    if total <= MAX_CHUNK_TEXT_LENGTH:
        return "\n".join(pieces)
    # 超长：按元素级截断，避免某个超大表格吃光配额
    truncated = []
    for p in pieces:
        if len(p) > ELEM_TRUNCATE_LENGTH:
            truncated.append(p[:ELEM_TRUNCATE_LENGTH] + "...")
        else:
            truncated.append(p)
    return "\n".join(truncated)


def get_chunk_char_length(chunk: List[Dict[str, Any]]) -> int:
    """整块的纯字符数（用于 merge_small_chunks 的累计判断）"""
    total = 0
    for elem in chunk:
        text = _extract_elem_text(elem, elem.get("type", ""))
        if text:
            total += len(text)
    return total


# ====================================================================================
# 文本拼接：纯文本版本（无前缀，table 用 strip_html_tags 去标签）
# 用于 build_father_chunk_text → summary.content_text（给检索用）
#      build_fine_chunk_content → fine_chunk.content
#      get_elem_token_length → token 计数
# ====================================================================================
def _extract_plain_text(elem: Dict[str, Any], elem_type: str) -> str:
    """纯文本（无前缀，给检索/token 计数用，table 去 html 标签）"""
    if elem_type in ("title", "paragraph", "list", "index", "page_footnote", "page_aside_text"):
        return safe_strip(elem.get("content"))
    if elem_type == "table":
        # table 这里去 html 标签，只留纯文字
        parts = []
        cap = safe_strip(elem.get("table_caption"))
        html = strip_html_tags(safe_strip(elem.get("html")))
        summary = safe_strip(elem.get("table_summary"))
        foot = safe_strip(elem.get("table_footnote"))
        if cap: parts.append(cap)
        if html: parts.append(html)
        if summary: parts.append(summary)
        if foot: parts.append(foot)
        return "\n".join(parts)
    if elem_type == "image":
        parts = []
        cap = safe_strip(elem.get("image_caption"))
        summary = safe_strip(elem.get("image_summary"))
        foot = safe_strip(elem.get("image_footnote"))
        if cap: parts.append(cap)
        if summary: parts.append(summary)
        if foot: parts.append(foot)
        return "\n".join(parts)
    if elem_type == "chart":
        parts = []
        cap = safe_strip(elem.get("chart_caption"))
        data = safe_strip(elem.get("content"))
        summary = safe_strip(elem.get("chart_summary"))
        foot = safe_strip(elem.get("chart_footnote"))
        if cap: parts.append(cap)
        if data: parts.append(data)
        if summary: parts.append(summary)
        if foot: parts.append(foot)
        return "\n".join(parts)
    if elem_type == "equation_interline":
        return safe_strip(elem.get("content"))
    if elem_type in ("code", "algorithm"):
        parts = []
        cap = safe_strip(elem.get("caption"))
        code = safe_strip(elem.get("content"))
        if cap: parts.append(cap)
        if code: parts.append(code)
        return "\n".join(parts)
    return ""


def get_elem_token_length(elem: Dict[str, Any]) -> int:
    """单个元素的 token 数（用于 fine_grained_chunk 装箱）"""
    text = _extract_plain_text(elem, elem.get("type", ""))
    return count_tokens(text) if text else 0


# ====================================================================================
# 图片路径处理
# ====================================================================================
def _resolve_img_path(base_dir: str, img_rel_path: str) -> str:
    """
    图片路径兜底：MinerU 给的相对路径可能不存在，先找顶层 images，再回退原路径。
    MinerU 输出结构不稳定，图片可能在 hybrid_auto/images/ 也可能在顶层 images/。
    """
    if not img_rel_path:
        return ""
    top_img = os.path.join(base_dir, "images", os.path.basename(img_rel_path))
    if os.path.exists(top_img):
        return top_img
    return os.path.join(base_dir, img_rel_path)


def process_image(ori_img: Dict[str, Any], base_dir: str) -> Dict[str, Any]:
    """
    处理 image 元素：MinerU 的 image 结构比较复杂，可能有两种形态：
        1. {content: {image_source, image_caption, image_footnote}}
        2. {content: "path/to/img.png", image_caption, image_footnote}
    这里统一拍平，并调 LLM 看图说话生成 image_summary。
    """
    ori_content = ori_img.get("content", {})
    caption = ""
    footnote = ""
    img_rel_path = ""

    if isinstance(ori_content, dict):
        # 形态 1：嵌套结构
        img_source = ori_content.get("image_source", {})
        if isinstance(img_source, dict):
            img_rel_path = img_source.get("path", "")
        elif isinstance(img_source, str):
            img_rel_path = img_source
        caption = join_span_text(ori_content.get("image_caption", []))
        footnote = join_span_text(ori_content.get("image_footnote", []))
    elif isinstance(ori_content, str):
        # 形态 2：直接是路径字符串
        img_rel_path = ori_content
        caption = join_span_text(ori_img.get("image_caption", []))
        footnote = join_span_text(ori_img.get("image_footnote", []))

    # 解析绝对路径（带兜底）
    img_path = _resolve_img_path(base_dir, img_rel_path)
    # 调 LLM 看图说话（带缓存：同一张图多次出现只调一次 LLM）
    summary = _get_image_summary_with_cache(img_path, enabled=ENABLE_IMAGE_SUMMARY)

    res = {
        "type": "image",
        "image_caption": caption,
        "image_summary": summary,
        "image_source": img_path,         # 绝对路径，下游 query 脚本直接读
        "image_rel_path": img_rel_path,   # MinerU 给的原始相对路径，留作回溯
    }
    if footnote:
        res["image_footnote"] = footnote
    return res


# ====================================================================================
# 元素标准化：MinerU 元素 → 统一格式
# ====================================================================================
def convert_single_element(ori_block: Dict[str, Any], base_dir: str) -> Optional[Dict[str, Any]]:
    """
    MinerU 元素 → 扁平统一格式。每种 type 一个分支。

    输出字段说明：
        type: 元素类型（title/paragraph/table/image/chart/...）
        content: 纯文本类（title/paragraph/list/...）的文本内容
        image_source: 图片类（image/chart/table）的图片绝对路径
        其他类型专属字段（如 table 的 html、image 的 image_summary）
    """
    block_type = ori_block.get("type", "")
    if not block_type:
        return None
    c = ori_block.get("content", {})
    if not isinstance(c, dict):
        c = {}

    # ---------- 纯文本类 ----------
    if block_type == "title":
        return {"type": "title", "content": join_span_text(c.get("title_content", []))}
    elif block_type == "paragraph":
        return {"type": "paragraph", "content": join_span_text(c.get("paragraph_content", []))}

    # ---------- 表格（保留 html + 生成 table_summary） ----------
    elif block_type == "table":
        img_source = c.get("image_source", {})
        if isinstance(img_source, dict):
            img_rel_path = img_source.get("path", "")
        elif isinstance(img_source, str):
            img_rel_path = img_source
        else:
            img_rel_path = ""
        img_path = _resolve_img_path(base_dir, img_rel_path)
        html = c.get("html", "")
        cap = join_span_text(c.get("table_caption", []))
        foot = join_span_text(c.get("table_footnote", []))
        summary = gen_table_summary(html, cap, foot)
        return {
            "type": "table",
            "html": html,
            "table_caption": cap,
            "table_footnote": foot,
            "table_summary": summary,
            "image_source": img_path,
            "image_rel_path": img_rel_path,
        }

    # ---------- 图片（调 LLM 看图说话） ----------
    elif block_type == "image":
        return process_image(ori_block, base_dir)

    # ---------- 图表（数据 + LLM 看图说话） ----------
    elif block_type == "chart":
        img_source = c.get("image_source", {})
        if isinstance(img_source, dict):
            img_rel_path = img_source.get("path", "")
        elif isinstance(img_source, str):
            img_rel_path = img_source
        else:
            img_rel_path = ""
        img_path = _resolve_img_path(base_dir, img_rel_path)
        summary = _get_image_summary_with_cache(img_path, enabled=ENABLE_CHART_SUMMARY)
        return {
            "type": "chart",
            "content": c.get("content", ""),
            "chart_caption": join_span_text(c.get("chart_caption", [])),
            "chart_footnote": join_span_text(c.get("chart_footnote", [])),
            "chart_summary": summary,
            "image_source": img_path,
            "image_rel_path": img_rel_path,
        }

    # ---------- 公式 ----------
    elif block_type == "equation_interline":
        return {"type": "equation_interline", "content": c.get("math_content", "")}

    # ---------- 列表 / 目录 ----------
    elif block_type == "list":
        items = [join_span_text(item.get("item_content", [])) for item in c.get("list_items", [])]
        return {"type": "list", "content": "\n".join(items)}
    elif block_type == "index":
        # 目录比 list 多个 prefix（章节号）
        lines = [f"{item.get('prefix','')}{join_span_text(item.get('item_content', []))}"
                 for item in c.get("list_items", [])]
        return {"type": "index", "content": "\n".join(lines)}

    # ---------- 代码 / 算法 ----------
    elif block_type == "code":
        return {
            "type": "code",
            "content": join_span_text(c.get("code_content", [])),
            "caption": join_span_text(c.get("code_caption", []))
        }
    elif block_type == "algorithm":
        return {
            "type": "algorithm",
            "content": join_span_text(c.get("algorithm_content", [])),
            "caption": join_span_text(c.get("algorithm_caption", []))
        }

    # ---------- 页眉/页脚/页码/脚注/旁注（理论上前面已被过滤，这里兜底转换） ----------
    elif block_type == "page_header":
        return {"type": "page_header", "content": join_span_text(c.get("page_header_content", []))}
    elif block_type in ("footer", "page_footer"):
        return {"type": "page_footer", "content": join_span_text(c.get("page_footer_content", []))}
    elif block_type == "page_number":
        text = join_span_text(c.get("page_number_content", [])) if isinstance(c, dict) else str(c)
        return {"type": "page_number", "content": text}
    elif block_type == "page_footnote":
        return {"type": "page_footnote", "content": join_span_text(c.get("page_footnote_content", []))}
    elif block_type == "aside_text":
        return {"type": "page_aside_text", "content": join_span_text(c.get("page_aside_text_content", []))}
    elif block_type == "ref_text":
        # 引用文本，原数据可能直接是字符串，统一当 list 类型存
        text = ori_block.get("content", "") or ori_block.get("text", "")
        return {"type": "list", "list_type": "reference_list", "content": str(text)}
    return None


# ====================================================================================
# 整块文本拼接（用 _extract_plain_text 纯文本版本，跳过 summary 节点）
# ====================================================================================
def build_father_chunk_text(chunk: List[Dict[str, Any]]) -> str:
    """父块的纯文本（写入 summary.content_text，给检索用）"""
    pieces = []
    for elem in chunk:
        if elem.get("type") == "summary":
            continue   # summary 节点不算正文
        text = _extract_plain_text(elem, elem.get("type", ""))
        if text:
            pieces.append(text)
    return "\n".join(pieces)


def build_fine_chunk_content(elements: List[Dict[str, Any]]) -> str:
    """细粒度块的纯文本（写入 fine_chunk.content，给检索用）"""
    parts = []
    for elem in elements:
        if elem.get("type") == "summary":
            continue
        text = _extract_plain_text(elem, elem.get("type", ""))
        if text:
            parts.append(text)
    return "\n".join(parts)
