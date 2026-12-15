"""
doc_parser.py - 基于 Unstructured 的文档解析模块

支持文档类型：
  - PDF (.pdf)
  - Word (.doc, .docx)
  - Excel (.xls, .xlsx, .csv)
  - PPT (.ppt, .pptx)
  - 纯文本 (.txt, .md)
  - HTML (.html, .htm)
  - 图片 (.jpg, .png, .tif, .tiff) - 需 OCR

核心功能：
  1. 文件解析 → 结构化元素列表（标题、段落、表格、图片等）
  2. 纯文本提取 → 拼接全文纯文本
  3. 分块预览 → 按段落/标题自动分块

依赖：
  pip install unstructured==0.16.10
  # PDF 解析还需: pip install pdf2image pytesseract
  # Office 文档还需: pip install python-docx python-pptx openpyxl
"""

# Windows DLL 兼容性修复：必须在 torch/opencv/numba 等库之前预加载 onnxruntime
# 否则 unstructured 解析 PDF 时，onnxruntime 的 DLL 会因冲突加载失败
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass  # onnxruntime 未安装时静默跳过

import os
import re
import json
import uuid
import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# case 目录：解析结果 JSON 保存目录
CASE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "case")
os.makedirs(CASE_DIR, exist_ok=True)

# ===================== 【配置】 =====================
# 支持的文件扩展名映射到 unstructured partition 策略
SUPPORTED_EXTENSIONS = {
    # PDF
    ".pdf": "pdf",
    # Word
    ".doc": "doc",
    ".docx": "docx",
    # PowerPoint
    ".ppt": "ppt",
    ".pptx": "pptx",
    # Excel / 表格
    ".xls": "xls",
    ".xlsx": "xlsx",
    ".csv": "csv",
    ".tsv": "csv",
    # E-mail
    ".eml": "email",
    ".msg": "email",
    ".p7s": "email",
    # 纯文本类
    ".txt": "txt",
    ".md": "md",
    ".rst": "rst",
    ".org": "org",
    ".xml": "xml",
    # HTML
    ".html": "html",
    ".htm": "html",
    # 图片
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".tif": "image",
    ".tiff": "image",
    ".bmp": "image",
    ".heic": "image",
    # 电子书 / 富文本
    ".epub": "epub",
    ".rtf": "rtf",
    # Open Office
    ".odt": "odt",
    ".ods": "ods",
}

# 元素类型中文映射
ELEMENT_TYPE_MAP = {
    "Title": "title",
    "NarrativeText": "paragraph",
    "Text": "paragraph",
    "ListItem": "list",
    "Table": "table",
    "Image": "image",
    "FigureCaption": "figure_caption",
    "Header": "page_header",
    "Footer": "page_footer",
    "PageNumber": "page_number",
    "Formula": "equation",
    "CodeSnippet": "code",
    "EmailAddress": "paragraph",
    "Link": "paragraph",
}

# ===================== 【解析策略优化配置】 =====================

# 默认语言：中文 + 英文，提升中文文档识别率
DEFAULT_LANGUAGES = ["chi_sim", "eng"]

# 各文件类型推荐策略
# - hi_res: PDF/图片等需要布局检测的格式，能识别表格结构、图片位置
# - fast: DOCX/PPTX/XLSX 等已有结构信息的格式，速度快且准确
FILE_TYPE_STRATEGY = {
    ".pdf": "hi_res",      # PDF 需要布局分析，hi_res 能识别表格和图片
    ".doc": "fast",        # .doc 需 LibreOffice 转换，fast 即可
    ".docx": "fast",       # DOCX XML 中已有结构信息
    ".ppt": "fast",
    ".pptx": "fast",       # PPTX 幻灯片结构清晰
    ".xls": "fast",
    ".xlsx": "fast",       # 表格数据直接提取
    ".csv": "fast",
    ".tsv": "fast",
    ".jpg": "hi_res",      # 图片必须 OCR
    ".jpeg": "hi_res",
    ".png": "hi_res",
    ".tif": "hi_res",
    ".tiff": "hi_res",
    ".bmp": "hi_res",
    ".heic": "hi_res",
}

# 页眉页脚去重：收集前 N 个元素的文本作为候选页眉页脚
HEADER_FOOTER_SAMPLE_SIZE = 10
# 页眉页脚判定：同一文本在超过此比例的页面中出现则视为页眉/页脚
HEADER_FOOTER_REPEAT_RATIO = 0.5
# 断行合并：短段落阈值（字符数），低于此值的连续 paragraph 尝试合并
MERGE_SHORT_PARA_CHARS = 60


# ===================== 【解析参数构建】 =====================

def _build_partition_kwargs(
    ext: str,
    strategy: str = "auto",
    hi_res_model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    按文件类型构建最优 partition 参数

    策略选择逻辑：
      - 用户显式指定 strategy 时优先使用用户值
      - strategy="auto" 时根据文件类型自动选择最优策略
      - PDF/图片 → hi_res（布局检测 + 表格识别）
      - DOCX/PPTX/XLSX → fast（结构已在 XML 中）
    """
    # 确定实际策略
    if strategy == "auto":
        actual_strategy = FILE_TYPE_STRATEGY.get(ext, "fast")
    else:
        actual_strategy = strategy

    kwargs = {
        "strategy": actual_strategy,
    }

    # hi_res 模型
    if hi_res_model_name and actual_strategy == "hi_res":
        kwargs["hi_res_model_name"] = hi_res_model_name

    # 语言设置：中文 + 英文，提升中文文档识别率
    kwargs["languages"] = DEFAULT_LANGUAGES

    # 表格结构推断（hi_res 模式下自动启用）
    if actual_strategy == "hi_res":
        kwargs["infer_table_structure"] = True

    return kwargs


# ===================== 【后处理】 =====================

def _post_process_elements(
    elements: List[Dict[str, Any]],
) -> tuple:
    """
    对解析结果进行后处理，提升元素质量

    处理步骤：
      1. 移除完全空的元素（content 为空白）
      2. 重新编号 index
      3. 检测并标记重复页眉/页脚（同一文本在多页重复出现）
      4. 合并被 PDF 排版拆断的连续短段落

    Args:
        elements: 原始元素列表

    Returns:
        (处理后元素列表, 移除数量)
    """
    if not elements:
        return elements, 0

    removed_count = 0

    # Step 1: 移除完全空的元素
    elements = [e for e in elements if e.get("content", "").strip()]
    removed_count += len(elements)  # 先记录过滤后的数量

    # Step 2: 检测重复页眉/页脚
    hf_texts = _detect_repeated_headers_footers(elements)
    if hf_texts:
        before = len(elements)
        elements = [
            e for e in elements
            if e.get("content", "").strip() not in hf_texts
        ]
        removed_count = before - len(elements)

    # Step 3: 合并被拆断的连续短段落
    elements = _merge_short_broken_paragraphs(elements)

    # Step 4: 重新编号 index
    for idx, elem in enumerate(elements):
        elem["index"] = idx

    return elements, removed_count


def _detect_repeated_headers_footers(
    elements: List[Dict[str, Any]],
) -> set:
    """
    检测在多个页面重复出现的文本，判定为页眉/页脚

    算法：
      1. 统计每个文本在不同页面出现的次数
      2. 如果同一文本在超过 HEADER_FOOTER_REPEAT_RATIO 比例的页面中出现，则视为页眉/页脚
      3. 只考虑短文本（<100 字符），长文本不太可能是页眉/页脚
    """
    # 收集所有页面编号
    all_pages = set()
    for e in elements:
        p = e.get("metadata", {}).get("page_number")
        if p:
            all_pages.add(p)

    if len(all_pages) < 3:
        # 页面太少不做去重（可能是单页文档）
        return set()

    # 统计每个短文本出现在哪些页面
    text_pages = {}  # text -> set of pages
    for e in elements:
        content = e.get("content", "").strip()
        if not content or len(content) > 100:
            continue
        p = e.get("metadata", {}).get("page_number")
        if not p:
            continue
        if content not in text_pages:
            text_pages[content] = set()
        text_pages[content].add(p)

    # 判定页眉/页脚
    threshold = len(all_pages) * HEADER_FOOTER_REPEAT_RATIO
    hf_texts = set()
    for text, pages in text_pages.items():
        if len(pages) >= threshold:
            hf_texts.add(text)

    return hf_texts


def _merge_short_broken_paragraphs(
    elements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    合并被 PDF 排版拆断的连续短段落

    场景：PDF fast/hi_res 策略有时把一个完整段落按行拆成多个短 paragraph，
    这些短段落应合并为一个完整段落。

    合并条件：
      - 连续的同类型元素（paragraph 或 list）
      - 每个都短于 MERGE_SHORT_PARA_CHARS
      - 页码相同
      - 合并后不超过 MERGE_SHORT_PARA_CHARS * 3
    """
    if len(elements) <= 1:
        return elements

    result = []
    i = 0

    while i < len(elements):
        elem = elements[i]
        content = elem.get("content", "").strip()
        elem_type = elem.get("type", "")
        elem_page = elem.get("metadata", {}).get("page_number")

        # 只处理短段落
        if elem_type not in ("paragraph", "list") or len(content) >= MERGE_SHORT_PARA_CHARS:
            result.append(elem)
            i += 1
            continue

        # 收集可合并的后续元素
        merged_parts = [content]
        merged_len = len(content)
        j = i + 1

        while j < len(elements):
            next_elem = elements[j]
            next_content = next_elem.get("content", "").strip()
            next_type = next_elem.get("type", "")
            next_page = next_elem.get("metadata", {}).get("page_number")

            # 停止条件：类型不同、太长、不同页、合并后超长
            if (next_type != elem_type
                    or len(next_content) >= MERGE_SHORT_PARA_CHARS
                    or next_page != elem_page
                    or merged_len + len(next_content) > MERGE_SHORT_PARA_CHARS * 3):
                break

            merged_parts.append(next_content)
            merged_len += len(next_content)
            j += 1

        if len(merged_parts) > 1:
            # 合并为一个元素
            merged_elem = elem.copy()
            merged_elem["content"] = "".join(merged_parts)
            result.append(merged_elem)
            i = j
        else:
            result.append(elem)
            i += 1

    return result


# ===================== 【核心解析函数】 =====================

def parse_document(
    file_path: str,
    strategy: str = "auto",
    hi_res_model_name: Optional[str] = None,
    extract_images: bool = False,
    extract_image_folder: Optional[str] = None,
) -> Dict[str, Any]:
    """
    使用 unstructured 解析文档，返回结构化元素列表

    Args:
        file_path: 文件绝对路径
        strategy: 解析策略 (auto / fast / hi_res / ocr_only)
                  - auto: 自动选择最佳策略
                  - fast: 快速模式，仅提取文本（适合纯文本类文档）
                  - hi_res: 高精度模式，支持表格/图片/布局检测（较慢）
                  - ocr_only: 仅 OCR（适合扫描件）
        hi_res_model_name: hi_res 模式使用的模型名称（可选）
        extract_images: 是否提取图片到本地
        extract_image_folder: 图片提取保存目录

    Returns:
        {
            "file_name": "文件名",
            "file_type": "文件类型",
            "total_elements": 元素总数,
            "elements": [
                {
                    "index": 0,
                    "type": "title",          # 标准化类型
                    "raw_type": "Title",      # unstructured 原始类型
                    "content": "元素文本内容",
                    "metadata": {
                        "page_number": 1,
                        "coordinates": {...},
                        ...
                    }
                },
                ...
            ],
            "plain_text": "全文纯文本",
            "parse_time_ms": 解析耗时毫秒,
        }
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型: {ext}，支持: {list(SUPPORTED_EXTENSIONS.keys())}")

    file_name = os.path.basename(file_path)
    file_type = SUPPORTED_EXTENSIONS[ext]

    t0 = time.time()
    logger.info(f"📄 开始解析文档: {file_name} (策略: {strategy})")

    try:
        from unstructured.partition.auto import partition

        # 按文件类型构建最优解析参数
        partition_kwargs = _build_partition_kwargs(ext, strategy, hi_res_model_name)
        partition_kwargs["filename"] = file_path

        # 图片提取
        if extract_images and extract_image_folder:
            os.makedirs(extract_image_folder, exist_ok=True)
            partition_kwargs["extract_image_block_types"] = ["Image"]
            partition_kwargs["extract_image_block_output_dir"] = extract_image_folder

        # 执行解析
        elements = partition(**partition_kwargs)

        t1 = time.time()
        parse_time_ms = round((t1 - t0) * 1000, 1)
        logger.info(f"✅ 解析完成: {len(elements)} 个元素, 耗时 {parse_time_ms}ms")

        # 转换为结构化字典列表
        parsed_elements = []
        plain_text_parts = []

        for idx, elem in enumerate(elements):
            # 获取原始类型和标准化类型
            raw_type = type(elem).__name__
            std_type = ELEMENT_TYPE_MAP.get(raw_type, "paragraph")

            # 提取文本内容
            text = str(elem)

            # 提取元数据
            metadata = _extract_metadata(elem)

            # 表格类型特殊处理：提取 HTML 表示
            if raw_type == "Table":
                meta_obj = getattr(elem, "metadata", None)
                if meta_obj and hasattr(meta_obj, "text_as_html") and meta_obj.text_as_html:
                    metadata["text_as_html"] = meta_obj.text_as_html

            parsed_elements.append({
                "index": idx,
                "type": std_type,
                "raw_type": raw_type,
                "content": text,
                "metadata": _metadata_to_dict(metadata),
            })

            if text.strip():
                plain_text_parts.append(text)

        plain_text = "\n".join(plain_text_parts)

        # 后处理：清理空元素、合并断行、去重页眉页脚
        parsed_elements, removed_count = _post_process_elements(parsed_elements)
        if removed_count > 0:
            logger.info(f"后处理移除 {removed_count} 个重复页眉/页脚/空元素")

        result = {
            "file_name": file_name,
            "file_type": file_type,
            "total_elements": len(parsed_elements),
            "elements": parsed_elements,
            "plain_text": plain_text,
            "parse_time_ms": parse_time_ms,
        }

        # 保存 JSON 到 case 目录
        saved_path = _save_to_case(result, file_name, file_type)
        result["saved_file"] = saved_path

        return result

    except ImportError as e:
        raise ImportError(
            f"文档解析依赖缺失: {e}\n"
            "请安装: pip install unstructured\n"
            "PDF 解析: pip install \"unstructured[pdf]\"\n"
            "Office 文档: pip install python-docx python-pptx openpyxl"
        )
    except Exception as e:
        logger.error(f"❌ 文档解析失败: {file_name}, 错误: {e}")
        raise


def parse_to_plain_text(file_path: str, strategy: str = "auto") -> str:
    """
    解析文档并返回纯文本（便捷函数）

    Args:
        file_path: 文件路径
        strategy: 解析策略

    Returns:
        文档纯文本
    """
    result = parse_document(file_path, strategy=strategy)
    return result["plain_text"]


def parse_to_full_article(
    file_path: str,
    strategy: str = "auto",
    output_format: str = "markdown",
) -> Dict[str, Any]:
    """
    将文件解析为一篇结构完整的文章。

    与 parse_to_plain_text 的区别：
      - 保留标题层级（转为 Markdown # 标记）
      - 保留表格结构（HTML 或 Markdown 表格）
      - 保留列表格式（带缩进和序号）
      - 过滤页眉/页脚/页码等噪音
      - 段落之间有清晰分隔

    Args:
        file_path: 文件绝对路径
        strategy: 解析策略 (auto / fast / hi_res)
        output_format: 输出格式 (markdown / plain)
                       - markdown: 保留标题层级、表格HTML等富文本
                       - plain: 纯文本但保留段落分隔和标题标记

    Returns:
        {
            "file_name": "文件名",
            "article": "完整文章文本（可直接喂给 LLM）",
            "total_chars": 文章字符数,
            "title_count": 标题数量,
            "paragraph_count": 段落数量,
            "table_count": 表格数量,
            "parse_time_ms": 解析耗时,
        }
    """
    result = parse_document(file_path, strategy=strategy)
    elements = result["elements"]

    if not elements:
        return {
            "file_name": result["file_name"],
            "article": "",
            "total_chars": 0,
            "title_count": 0,
            "paragraph_count": 0,
            "table_count": 0,
            "parse_time_ms": result["parse_time_ms"],
        }

    # 需要过滤的噪音类型
    _NOISE_TYPES = {"page_header", "page_footer", "page_number"}

    article_parts = []
    title_count = 0
    paragraph_count = 0
    table_count = 0
    # 用于追踪当前标题层级，生成合适的 # 数量
    heading_level = 0

    for elem in elements:
        elem_type = elem.get("type", "paragraph")
        content = elem.get("content", "").strip()

        if not content:
            continue

        # 过滤噪音
        if elem_type in _NOISE_TYPES:
            continue

        if elem_type == "title":
            # 标题：转为 Markdown 格式
            heading_level += 1
            # 限制最大层级为 6
            level = min(heading_level, 6)
            # 简单启发式：如果标题很短且没有层级信息，用 ## 而非更深层级
            if len(content) < 30:
                level = min(level, 3)
            prefix = "#" * level
            article_parts.append(f"\n{prefix} {content}\n")
            title_count += 1

        elif elem_type == "table":
            # 表格：优先使用 HTML 表示
            html = elem.get("metadata", {}).get("text_as_html", "")
            if html and html.strip():
                article_parts.append(f"\n{html.strip()}\n")
            else:
                article_parts.append(f"\n{content}\n")
            table_count += 1

        elif elem_type == "list":
            # 列表：保持原样，确保前后有空行
            article_parts.append(f"\n{content}\n")
            paragraph_count += 1

        elif elem_type == "image":
            # 图片：用占位符标记
            article_parts.append(f"\n[图片: {content}]\n")

        elif elem_type == "equation":
            # 公式：用代码块包裹
            article_parts.append(f"\n```\n{content}\n```\n")

        elif elem_type == "code":
            # 代码：用代码块包裹
            article_parts.append(f"\n```\n{content}\n```\n")

        elif elem_type == "figure_caption":
            # 图片说明
            article_parts.append(f"\n*{content}*\n")

        else:
            # 普通段落
            article_parts.append(f"\n{content}\n")
            paragraph_count += 1

    # 拼接文章，清理多余空行
    article = "".join(article_parts)
    # 将连续 3 个以上换行压缩为 2 个
    article = re.sub(r"\n{3,}", "\n\n", article).strip()

    # plain 模式下，去除 Markdown 表格 HTML 标签（保留文本）
    if output_format == "plain":
        article = re.sub(r"<[^>]+>", "", article)

    return {
        "file_name": result["file_name"],
        "article": article,
        "total_chars": len(article),
        "title_count": title_count,
        "paragraph_count": paragraph_count,
        "table_count": table_count,
        "parse_time_ms": result["parse_time_ms"],
    }


def parse_to_chunks(
    file_path: str,
    strategy: str = "auto",
    chunk_by: str = "title",
    max_chunk_chars: int = 2000,
) -> List[Dict[str, Any]]:
    """
    解析文档并按标题/段落分块

    Args:
        file_path: 文件路径
        strategy: 解析策略
        chunk_by: 分块方式 (title / paragraph / fixed)
                  - title: 按标题拆分，每个标题下的内容为一个块
                  - paragraph: 按段落拆分
                  - fixed: 固定长度拆分
        max_chunk_chars: 固定分块时的最大字符数

    Returns:
        分块列表: [{"index": 0, "title": "标题", "content": "内容", "element_count": 3}, ...]
    """
    result = parse_document(file_path, strategy=strategy)
    elements = result["elements"]

    if not elements:
        return []

    chunks = []

    if chunk_by == "title":
        chunks = _chunk_by_title(elements)
    elif chunk_by == "paragraph":
        chunks = _chunk_by_paragraph(elements)
    elif chunk_by == "fixed":
        chunks = _chunk_by_fixed_length(elements, max_chunk_chars)
    else:
        chunks = _chunk_by_title(elements)

    # 为每个块生成纯文本内容
    for chunk in chunks:
        chunk["content"] = "\n".join(
            e["content"] for e in chunk["elements"] if e["content"].strip()
        )
        chunk["element_count"] = len(chunk["elements"])
        # 移除内部 elements 列表，减少返回数据量
        del chunk["elements"]

    return chunks


# ===================== 【保存函数】 =====================

def _save_to_case(result: dict, file_name: str, file_type: str) -> str:
    """
    将解析结果保存为 JSON 到 case 目录

    命名规则: text_{文件名}_{类型}_{随机编码}.json
    示例: text_report_pdf_a3f1b2c4.json
    """
    base_name = os.path.splitext(file_name)[0] if file_name else "parsed"
    # 清理文件名中的非法字符
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in base_name)
    # 清理 file_type 中的非法字符
    safe_type = "".join(c if c.isalnum() or c in "._-" else "_" for c in file_type)
    # 生成 8 位随机编码
    random_code = uuid.uuid4().hex[:8]
    output_name = f"text_{safe_name}_{safe_type}_{random_code}.json"
    output_path = os.path.join(CASE_DIR, output_name)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    logger.info(f"解析结果已保存到: {output_path}")
    return output_path


# ===================== 【分块策略】 =====================

def _chunk_by_title(elements: List[Dict]) -> List[Dict]:
    """按标题拆分：每个标题及其后续内容组成一个块"""
    chunks = []
    current_title = ""
    current_elements = []

    for elem in elements:
        if elem["type"] == "title":
            # 保存前一个块
            if current_elements:
                chunks.append({
                    "index": len(chunks),
                    "title": current_title,
                    "elements": current_elements,
                })
            current_title = elem["content"]
            current_elements = [elem]
        else:
            current_elements.append(elem)

    # 最后一个块
    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": current_title,
            "elements": current_elements,
        })

    return chunks


def _chunk_by_paragraph(elements: List[Dict]) -> List[Dict]:
    """按段落拆分：每个段落/列表/表格为一个块"""
    chunks = []
    current_elements = []

    for elem in elements:
        if elem["type"] in ("paragraph", "table", "list") and current_elements:
            chunks.append({
                "index": len(chunks),
                "title": "",
                "elements": current_elements,
            })
            current_elements = [elem]
        else:
            current_elements.append(elem)

    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": "",
            "elements": current_elements,
        })

    return chunks


def _chunk_by_fixed_length(elements: List[Dict], max_chars: int) -> List[Dict]:
    """固定长度分块"""
    chunks = []
    current_elements = []
    current_len = 0

    for elem in elements:
        elem_len = len(elem.get("content", ""))
        if current_len + elem_len > max_chars and current_elements:
            chunks.append({
                "index": len(chunks),
                "title": "",
                "elements": current_elements,
            })
            current_elements = []
            current_len = 0

        current_elements.append(elem)
        current_len += elem_len

    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": "",
            "elements": current_elements,
        })

    return chunks


# ===================== 【工具函数】 =====================

def _extract_metadata(elem) -> Dict[str, Any]:
    """从 unstructured 元素中提取元数据"""
    metadata = {}
    meta = getattr(elem, "metadata", None)
    if not meta:
        return metadata

    # 页码
    if hasattr(meta, "page_number") and meta.page_number is not None:
        metadata["page_number"] = meta.page_number

    # 坐标信息
    if hasattr(meta, "coordinates") and meta.coordinates:
        coords = meta.coordinates
        # CoordinatesMetadata 对象，需通过属性访问
        coord_dict = {}
        for attr in ("layout_width", "layout_height", "points", "system"):
            val = getattr(coords, attr, None)
            if val is not None:
                coord_dict[attr] = val
        if coord_dict:
            metadata["coordinates"] = coord_dict

    # 文件名
    if hasattr(meta, "filename") and meta.filename:
        metadata["filename"] = meta.filename

    # 文件类型
    if hasattr(meta, "filetype") and meta.filetype:
        metadata["filetype"] = meta.filetype

    # 表格 HTML
    if hasattr(meta, "text_as_html") and meta.text_as_html:
        metadata["text_as_html"] = meta.text_as_html

    # 链接
    if hasattr(meta, "links") and meta.links:
        metadata["links"] = [
            {"text": link.get("text", ""), "url": link.get("url", "")}
            for link in meta.links
        ]

    # 父元素 ID
    if hasattr(meta, "parent_id") and meta.parent_id:
        metadata["parent_id"] = meta.parent_id

    # 语言
    if hasattr(meta, "languages") and meta.languages:
        metadata["languages"] = meta.languages

    return metadata


def _make_json_safe(value):
    """递归确保值可 JSON 序列化"""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items() if v is not None}
    # PixelSpace、Enum 等对象转为字符串
    return str(value)


def _metadata_to_dict(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """确保元数据中所有值都是 JSON 可序列化的"""
    result = {}
    for key, value in metadata.items():
        if value is None:
            continue
        result[key] = _make_json_safe(value)
    return result


def get_supported_extensions() -> List[str]:
    """获取所有支持的文件扩展名"""
    return sorted(SUPPORTED_EXTENSIONS.keys())


def check_dependencies() -> Dict[str, bool]:
    """
    检查各文件类型所需的依赖是否已安装

    Returns:
        {依赖名: 是否可用}
    """
    deps = {
        "unstructured": False,
        "python-docx": False,
        "python-pptx": False,
        "openpyxl": False,
        "pdf2image": False,
        "pytesseract": False,
        "pandas": False,
    }

    try:
        import unstructured
        deps["unstructured"] = True
    except ImportError:
        pass

    try:
        import docx
        deps["python-docx"] = True
    except ImportError:
        pass

    try:
        import pptx
        deps["python-pptx"] = True
    except ImportError:
        pass

    try:
        import openpyxl
        deps["openpyxl"] = True
    except ImportError:
        pass

    try:
        import pdf2image
        deps["pdf2image"] = True
    except ImportError:
        pass

    try:
        import pytesseract
        deps["pytesseract"] = True
    except ImportError:
        pass

    try:
        import pandas
        deps["pandas"] = True
    except ImportError:
        pass

    return deps


# ===================== 【入口 - 命令行测试】 =====================
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python doc_parser.py <文件路径> [strategy]")
        print(f"支持的格式: {', '.join(get_supported_extensions())}")
        print("\n检查依赖安装状态:")
        deps = check_dependencies()
        for name, available in deps.items():
            status = "✅" if available else "❌"
            print(f"  {status} {name}")
        sys.exit(0)

    file_path = sys.argv[1]
    strategy = sys.argv[2] if len(sys.argv) > 2 else "auto"

    print(f"\n{'='*60}")
    print(f"📄 文档解析测试")
    print(f"{'='*60}")
    print(f"文件: {file_path}")
    print(f"策略: {strategy}")

    # 检查依赖
    print(f"\n📦 依赖检查:")
    deps = check_dependencies()
    for name, available in deps.items():
        status = "✅" if available else "❌"
        print(f"  {status} {name}")

    # 解析
    print(f"\n🔍 开始解析...")
    result = parse_document(file_path, strategy=strategy)

    print(f"\n📊 解析结果:")
    print(f"  文件名: {result['file_name']}")
    print(f"  文件类型: {result['file_type']}")
    print(f"  元素总数: {result['total_elements']}")
    print(f"  解析耗时: {result['parse_time_ms']}ms")
    print(f"  纯文本长度: {len(result['plain_text'])} 字符")

    # 按类型统计
    type_counts = {}
    for elem in result["elements"]:
        t = elem["raw_type"]
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"\n📋 元素类型统计:")
    for t, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t}: {count}")

    # 打印前 10 个元素
    print(f"\n📝 前 10 个元素:")
    for elem in result["elements"][:10]:
        content_preview = elem["content"][:100].replace("\n", " ")
        print(f"  [{elem['index']}] {elem['raw_type']}: {content_preview}")
