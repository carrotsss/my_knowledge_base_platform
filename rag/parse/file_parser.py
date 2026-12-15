"""
file_parser.py - 文档解析并生成 MinerU content_list v2 格式 JSON

将实际文档文件（pdf/doc/docx/xlsx/csv/ppt/pptx/text 等）解析为 MinerU content_list v2 格式的 JSON 文件。

MinerU content_list v2 JSON 格式说明：
  - 顶层为二维数组：pages[page_index][element_index]
  - 每个元素包含：
    - type: 元素类型 (title/paragraph/image/table/list/equation_interline/page_header/page_footer/page_number/page_aside_text)
    - content: 类型特定的内容对象
    - bbox: 可选，边界框 [x1, y1, x2, y2]
    - anchor: 可选，锚点 ID
    - sub_type: 可选，子类型

核心功能：
  1. 解析文档 → 生成 MinerU content_list v2 格式 JSON 文件
  2. JSON 自动保存到 rag/case/ 目录

依赖：
  pip install unstructured==0.16.10
  pip install python-docx python-pptx openpyxl
"""

# Windows DLL 兼容性修复：必须在 torch/opencv/numba 等库之前预加载 onnxruntime
# 否则 unstructured 解析 PDF 时，onnxruntime 的 DLL 会因冲突加载失败
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass  # onnxruntime 未安装时静默跳过

import os
import json
import time
import logging
from datetime import datetime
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


# ===================== 【核心解析函数】 =====================

def parse_document(
    file_path: str,
    strategy: str = "auto",
    hi_res_model_name: Optional[str] = None,
    extract_images: bool = False,
    extract_image_folder: Optional[str] = None,
) -> Dict[str, Any]:
    """
    解析文档，生成 MinerU content_list v2 格式 JSON 并保存到 case 目录

    Args:
        file_path: 文档文件绝对路径
        strategy: 解析策略 (auto / fast / hi_res / ocr_only)
        hi_res_model_name: hi_res 模式使用的模型名称（可选）
        extract_images: 是否提取图片到本地
        extract_image_folder: 图片提取保存目录

    Returns:
        {
            "file_name": "文件名",
            "file_type": "文件类型",
            "total_elements": 元素总数,
            "content_list": [[...page0_elements...], [...page1_elements...]],
            "plain_text": "全文纯文本",
            "parse_time_ms": 解析耗时毫秒,
            "saved_file": "保存的 JSON 文件路径",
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

        # 构建 partition 参数
        partition_kwargs = {
            "filename": file_path,
            "strategy": strategy,
        }

        if hi_res_model_name and strategy == "hi_res":
            partition_kwargs["hi_res_model_name"] = hi_res_model_name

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

        # 转换为 MinerU content_list v2 格式
        content_list, plain_text, total_elements = _convert_to_mineru_v2(elements)

        result = {
            "file_name": file_name,
            "file_type": file_type,
            "total_elements": total_elements,
            "content_list": content_list,
            "plain_text": plain_text,
            "parse_time_ms": parse_time_ms,
        }

        # 保存 JSON 到 case 目录
        saved_path = _save_content_list_to_case(result, file_name)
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
        max_chunk_chars: 固定分块时的最大字符数

    Returns:
        分块列表
    """
    result = parse_document(file_path, strategy=strategy)
    content_list = result["content_list"]

    # 将所有页面的元素展平为一维列表
    flat_elements = []
    for page_elements in content_list:
        flat_elements.extend(page_elements)

    if not flat_elements:
        return []

    # 将 MinerU v2 元素转换为简易格式用于分块
    simple_elements = []
    for elem in flat_elements:
        text = _extract_text_from_mineru_elem(elem)
        elem_type = elem.get("type", "paragraph")
        simple_elements.append({"type": elem_type, "content": text})

    if chunk_by == "title":
        chunks = _chunk_by_title(simple_elements)
    elif chunk_by == "paragraph":
        chunks = _chunk_by_paragraph(simple_elements)
    elif chunk_by == "fixed":
        chunks = _chunk_by_fixed_length(simple_elements, max_chunk_chars)
    else:
        chunks = _chunk_by_title(simple_elements)

    return chunks


# ===================== 【unstructured → MinerU v2 转换】 =====================

def _convert_to_mineru_v2(elements) -> tuple:
    """
    将 unstructured 解析的元素列表转换为 MinerU content_list v2 格式

    Returns:
        (content_list, plain_text, total_elements)
        - content_list: 二维数组 pages[page_idx][elem_idx]
        - plain_text: 全文纯文本
        - total_elements: 元素总数
    """
    # 按页码分组
    pages_dict: Dict[int, list] = {}
    plain_text_parts = []
    total_elements = 0

    for elem in elements:
        raw_type = type(elem).__name__
        meta = getattr(elem, "metadata", None)

        # 获取页码（默认第 1 页）
        page_num = 1
        if meta and hasattr(meta, "page_number") and meta.page_number is not None:
            page_num = meta.page_number

        # 转换为 MinerU v2 元素
        mineru_elem = _convert_element(elem, raw_type, meta)
        if mineru_elem is None:
            continue

        if page_num not in pages_dict:
            pages_dict[page_num] = []
        pages_dict[page_num].append(mineru_elem)
        total_elements += 1

        # 提取纯文本
        text = _extract_text_from_mineru_elem(mineru_elem)
        if text.strip():
            plain_text_parts.append(text)

    # 按页码排序生成二维数组
    if not pages_dict:
        return [[]], "", 0

    max_page = max(pages_dict.keys())
    content_list = []
    for page_idx in range(1, max_page + 1):
        content_list.append(pages_dict.get(page_idx, []))

    plain_text = "\n".join(plain_text_parts)
    return content_list, plain_text, total_elements


def _convert_element(elem, raw_type: str, meta) -> Optional[Dict]:
    """
    将单个 unstructured 元素转换为 MinerU v2 格式元素

    unstructured 类型 → MinerU v2 类型映射：
      Title → title
      NarrativeText / Text → paragraph
      ListItem → list
      Table → table
      Image → image
      FigureCaption → paragraph (作为图片标题)
      Header → page_header
      Footer → page_footer
      PageNumber → page_number
      Formula → equation_interline
      CodeSnippet → paragraph
    """
    text = str(elem)
    bbox = _extract_bbox(meta)

    if raw_type == "Title":
        return _make_title(text, bbox)
    elif raw_type in ("NarrativeText", "Text", "FigureCaption", "CodeSnippet",
                       "EmailAddress", "Link"):
        return _make_paragraph(text, bbox)
    elif raw_type == "ListItem":
        return _make_list_item(text, meta, bbox)
    elif raw_type == "Table":
        return _make_table(elem, meta, bbox)
    elif raw_type == "Image":
        return _make_image(elem, meta, bbox)
    elif raw_type == "Header":
        return _make_page_header(text, bbox)
    elif raw_type == "Footer":
        return _make_page_footer(text, bbox)
    elif raw_type == "PageNumber":
        return _make_page_number(text, bbox)
    elif raw_type == "Formula":
        return _make_equation(text, bbox)
    else:
        # 未知类型默认作为段落处理
        if text.strip():
            return _make_paragraph(text, bbox)
        return None


# ===================== 【MinerU v2 元素构造器】 =====================

def _make_title(text: str, bbox: Optional[list]) -> Dict:
    """构造 title 元素"""
    elem = {
        "type": "title",
        "content": {
            "title_content": [{"type": "text", "content": text}],
            "level": 1,
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_paragraph(text: str, bbox: Optional[list]) -> Dict:
    """构造 paragraph 元素"""
    elem = {
        "type": "paragraph",
        "content": {
            "paragraph_content": [{"type": "text", "content": text}],
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_list_item(text: str, meta, bbox: Optional[list]) -> Dict:
    """构造 list 元素（单个列表项包装为 list）"""
    elem = {
        "type": "list",
        "content": {
            "list_type": "text_list",
            "list_items": [
                {
                    "item_type": "text",
                    "ilevel": 0,
                    "prefix": "-",
                    "item_content": [{"type": "text", "content": text}],
                }
            ],
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_table(elem, meta, bbox: Optional[list]) -> Dict:
    """构造 table 元素"""
    html = ""
    if meta and hasattr(meta, "text_as_html") and meta.text_as_html:
        html = meta.text_as_html

    # 判断表格类型
    table_type = "simple_table"
    if html:
        if html.count("<table") > 1:
            table_type = "complex_table"

    elem_dict = {
        "type": "table",
        "content": {
            "table_caption": [],
            "html": html,
            "table_type": table_type,
        },
    }
    if bbox:
        elem_dict["bbox"] = bbox
    return elem_dict


def _make_image(elem, meta, bbox: Optional[list]) -> Dict:
    """构造 image 元素"""
    image_path = ""
    if meta:
        # unstructured 提取的图片路径在 image_path 属性
        img_path = getattr(meta, "image_path", None)
        if img_path:
            image_path = img_path

    elem_dict = {
        "type": "image",
        "content": {
            "image_source": {"path": image_path},
            "image_caption": [],
        },
    }
    if bbox:
        elem_dict["bbox"] = bbox
    return elem_dict


def _make_page_header(text: str, bbox: Optional[list]) -> Dict:
    """构造 page_header 元素"""
    elem = {
        "type": "page_header",
        "content": {
            "page_header_content": [{"type": "text", "content": text}],
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_page_footer(text: str, bbox: Optional[list]) -> Dict:
    """构造 page_footer 元素"""
    elem = {
        "type": "page_footer",
        "content": {
            "page_footer_content": [{"type": "text", "content": text}],
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_page_number(text: str, bbox: Optional[list]) -> Dict:
    """构造 page_number 元素"""
    elem = {
        "type": "page_number",
        "content": {
            "page_number_content": [{"type": "text", "content": text}],
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


def _make_equation(text: str, bbox: Optional[list]) -> Dict:
    """构造 equation_interline 元素"""
    elem = {
        "type": "equation_interline",
        "content": {
            "math_content": text,
            "math_type": "latex",
        },
    }
    if bbox:
        elem["bbox"] = bbox
    return elem


# ===================== 【工具函数】 =====================

def _extract_bbox(meta) -> Optional[list]:
    """从 unstructured 元数据中提取 bbox [x1, y1, x2, y2]"""
    if not meta:
        return None
    coords = getattr(meta, "coordinates", None)
    if not coords:
        return None
    points = getattr(coords, "points", None)
    if not points or len(points) < 2:
        return None
    # points 格式: [(x1, y1), (x2, y2), (x3, y3), (x4, y4)] 或 ((x1, y1), (x2, y2))
    try:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return [min(xs), min(ys), max(xs), max(ys)]
    except (TypeError, IndexError):
        return None


def _extract_text_from_mineru_elem(elem: Dict) -> str:
    """从 MinerU v2 元素中提取纯文本"""
    content = elem.get("content", {})
    elem_type = elem.get("type", "")

    if elem_type == "title":
        items = content.get("title_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    elif elem_type == "paragraph":
        items = content.get("paragraph_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    elif elem_type == "table":
        return content.get("html", "")
    elif elem_type == "image":
        captions = content.get("image_caption", [])
        return "".join(item.get("content", "") for item in captions if isinstance(item, dict))
    elif elem_type == "list":
        parts = []
        for item in content.get("list_items", []):
            item_content = item.get("item_content", [])
            parts.append("".join(ic.get("content", "") for ic in item_content if isinstance(ic, dict)))
        return "\n".join(parts)
    elif elem_type == "equation_interline":
        return content.get("math_content", "")
    elif elem_type == "page_header":
        items = content.get("page_header_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    elif elem_type == "page_footer":
        items = content.get("page_footer_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    elif elem_type == "page_number":
        items = content.get("page_number_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    elif elem_type == "page_aside_text":
        items = content.get("page_aside_text_content", [])
        return "".join(item.get("content", "") for item in items if isinstance(item, dict))
    return ""


def _save_content_list_to_case(result: dict, original_filename: str) -> str:
    """将解析结果保存为 MinerU content_list v2 格式 JSON 到 case 目录"""
    base_name = os.path.splitext(original_filename)[0] if original_filename else "parsed"
    # 清理文件名中的非法字符
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in base_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"{safe_name}_content_list_v2.json"
    output_path = os.path.join(CASE_DIR, output_name)

    # 只保存 content_list 部分（与 MinerU 输出格式一致）
    content_list = result.get("content_list", [])
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(content_list, f, ensure_ascii=False, indent=4)

    logger.info(f"MinerU v2 JSON 已保存到: {output_path}")
    return output_path


# ===================== 【分块策略】 =====================

def _chunk_by_title(elements: List[Dict]) -> List[Dict]:
    """按标题拆分：每个标题及其后续内容组成一个块"""
    chunks = []
    current_title = ""
    current_elements = []

    for elem in elements:
        if elem["type"] == "title":
            if current_elements:
                chunks.append({
                    "index": len(chunks),
                    "title": current_title,
                    "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
                    "element_count": len(current_elements),
                })
            current_title = elem["content"]
            current_elements = [elem]
        else:
            current_elements.append(elem)

    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": current_title,
            "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
            "element_count": len(current_elements),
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
                "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
                "element_count": len(current_elements),
            })
            current_elements = [elem]
        else:
            current_elements.append(elem)

    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": "",
            "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
            "element_count": len(current_elements),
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
                "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
                "element_count": len(current_elements),
            })
            current_elements = []
            current_len = 0

        current_elements.append(elem)
        current_len += elem_len

    if current_elements:
        chunks.append({
            "index": len(chunks),
            "title": "",
            "content": "\n".join(e["content"] for e in current_elements if e["content"].strip()),
            "element_count": len(current_elements),
        })

    return chunks


# ===================== 【公开工具函数】 =====================

def get_supported_extensions() -> List[str]:
    """获取所有支持的文件扩展名"""
    return sorted(SUPPORTED_EXTENSIONS.keys())


def check_dependencies() -> Dict[str, bool]:
    """检查各文件类型所需的依赖是否已安装"""
    deps = {
        "unstructured": False,
        "python-docx": False,
        "python-pptx": False,
        "openpyxl": False,
        "pdf2image": False,
        "pytesseract": False,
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

    return deps


# ===================== 【入口 - 命令行测试】 =====================
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python file_parser.py <文件路径> [strategy]")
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
    print(f"📄 文档解析 → MinerU content_list v2 JSON")
    print(f"{'='*60}")
    print(f"文件: {file_path}")
    print(f"策略: {strategy}")

    print(f"\n🔍 开始解析...")
    result = parse_document(file_path, strategy=strategy)

    print(f"\n📊 解析结果:")
    print(f"  文件名: {result['file_name']}")
    print(f"  文件类型: {result['file_type']}")
    print(f"  元素总数: {result['total_elements']}")
    print(f"  解析耗时: {result['parse_time_ms']}ms")
    print(f"  纯文本长度: {len(result['plain_text'])} 字符")
    print(f"  JSON 保存: {result['saved_file']}")

    # 按类型统计
    type_counts = {}
    for page in result["content_list"]:
        for elem in page:
            t = elem.get("type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
    print(f"\n📋 元素类型统计:")
    for t, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t}: {count}")
