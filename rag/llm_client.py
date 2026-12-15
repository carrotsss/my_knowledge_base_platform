"""
llm_client.py - LLM 统一调用客户端（OpenAI 兼容协议）

支持：
  1. 文本生成（call_llm）
  2. 文本向量化（get_embeddings）- 依赖 vLLM embedding 端点或 OpenAI API
  3. 多模态图片理解（call_llm + image_path_list）
  4. 多模态文件解析（parse_file_with_vlm）- 用 VL 模型直接识别各类型文件

配置说明：
  - LLM_BASE_URL:  vLLM / OpenAI 兼容服务地址
  - LLM_MODEL:     生成模型名称
  - VLM_BASE_URL:  多模态 VL 模型服务地址（可与 LLM 相同，也可独立）
  - VLM_MODEL:     多模态模型名称（如 Qwen2.5-VL-72B）
  - EMB_BASE_URL:  Embedding 服务地址（可与 LLM 相同，也可独立）
  - EMB_MODEL:     Embedding 模型名称
"""

import base64
import json
import os
import re
import time
import logging
from typing import List, Optional, Dict, Any

import openai

logger = logging.getLogger(__name__)

# ===================== 【配置区 - 从 service_config 统一导入】 =====================
from config.service_config import (
    # LLM 生成模型
    LLM_BASE_URL,
    LLM_MODEL_NAME as LLM_MODEL,
    LLM_API_KEY,
    # 多模态 VL 模型
    VLM_BASE_URL,
    VLM_MODEL_NAME as VLM_MODEL,
    VLM_API_KEY,
    VLM_IMAGE_DPI,
    VLM_MAX_PAGES,
    # Embedding 模型
    EMB_BASE_URL,
    EMB_MODEL,
    EMB_API_KEY,
    EMB_DIM,
)

# ===================== 【客户端初始化】 =====================
_llm_client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
_emb_client = openai.OpenAI(base_url=EMB_BASE_URL, api_key=EMB_API_KEY)
_vlm_client = openai.OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY, timeout=600)


# ===================== 【文本生成】 =====================
def call_llm(
        prompt: str,
        image_path_list: Optional[List[str]] = None,
        stream: bool = False,
        max_tokens: int = 4096,
        temperature: float = 0.1,
        system_prompt: Optional[str] = None,
) -> str:
    """
    调用 LLM 生成文本

    Args:
        prompt: 用户提示词
        image_path_list: 图片路径列表（多模态输入）
        stream: 是否流式输出
        max_tokens: 最大输出 Token 数
        temperature: 采样温度
        system_prompt: 系统提示词

    Returns:
        生成的文本字符串
    """
    has_images = bool(image_path_list)
    logger.info(f"[llm_client] call_llm 入口: model={LLM_MODEL}, "
                f"prompt_len={len(prompt)}, max_tokens={max_tokens}, "
                f"temperature={temperature}, stream={stream}, "
                f"has_images={has_images}, "
                f"has_system_prompt={bool(system_prompt)}")

    # 构建消息内容
    if image_path_list:
        # 多模态消息格式
        content_parts = [{"type": "text", "text": prompt}]
        for img_path in image_path_list:
            if img_path and os.path.exists(img_path):
                b64 = encode_image_to_base64(img_path)
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"}
                })
        messages = [{"role": "user", "content": content_parts}]
    else:
        messages = [{"role": "user", "content": prompt}]

    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})

    try:
        t_call = time.time()
        if stream:
            result = _stream_generate(messages, max_tokens, temperature)
        else:
            response = _llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            result = response.choices[0].message.content or ""
        call_ms = round((time.time() - t_call) * 1000, 1)
        if result:
            logger.info(f"[llm_client] call_llm 成功: model={LLM_MODEL}, "
                        f"response_len={len(result)}, "
                        f"call_time={call_ms}ms")
        else:
            logger.warning(f"[llm_client] call_llm 返回空结果: "
                           f"model={LLM_MODEL}, call_time={call_ms}ms")
        return result
    except Exception as e:
        logger.error(f"[llm_client] LLM 调用失败 (model={LLM_MODEL}, "
                     f"url={LLM_BASE_URL}): {e}", exc_info=True)
        return ""


def _stream_generate(messages: list, max_tokens: int, temperature: float) -> str:
    """流式生成并拼接完整结果"""
    stream = _llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    parts = []
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    return "".join(parts)


# ===================== 【文本向量化】 =====================
def get_embeddings(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """
    批量获取文本向量

    Args:
        texts: 文本列表
        batch_size: 每批处理数量（避免单次请求过大）

    Returns:
        向量列表，与输入 texts 一一对应
    """
    if not texts:
        return []

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # 过滤空文本，用占位符替代
        clean_batch = [t if t.strip() else " " for t in batch]
        try:
            response = _emb_client.embeddings.create(
                model=EMB_MODEL,
                input=clean_batch,
            )
            # 按 index 排序保证顺序一致
            sorted_data = sorted(response.data, key=lambda x: x.index)
            all_embeddings.extend([item.embedding for item in sorted_data])
        except Exception as e:
            logger.warning(f"[llm_client] Embedding 批次 {i // batch_size} 失败: {e}，"
                           f"回退零向量 (dim=1536)")
            dim = 1536  # 常见维度，实际取决于模型
            all_embeddings.extend([[0.0] * dim] * len(batch))

    return all_embeddings


def get_embedding_single(text: str) -> List[float]:
    """获取单条文本向量"""
    result = get_embeddings([text])
    return result[0] if result else []


# ===================== 【工具函数】 =====================
def encode_image_to_base64(image_path: str) -> str:
    """将图片文件编码为 base64 字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _encode_image_bytes_to_base64(image_bytes: bytes) -> str:
    """将图片字节数据编码为 base64 字符串"""
    return base64.b64encode(image_bytes).decode("utf-8")


# ===================== 【多模态文件解析（VL 模型直接识别）】 =====================

# VL 模型解析系统提示词
_VLM_PARSE_SYSTEM_PROMPT = """你是一个专业的文档解析引擎。请仔细查看提供的文档页面图片，将文档内容解析为结构化 JSON 格式输出。

要求：
1. 严格按照图片中可见的内容提取，不要编造不存在的信息
2. 保留文档的原始结构（标题、段落、表格、列表等）
3. 表格内容用 HTML 格式表示
4. 图片用描述性文字替代
5. 公式用 LaTeX 格式表示
6. 输出必须是合法的 JSON，不要包含任何其他文本

输出 JSON 格式：
{
  "file_type": "文档类型(pdf/docx/pptx/image/...)",
  "total_pages": 总页数,
  "elements": [
    {
      "type": "title",        // 类型: title/paragraph/table/list/image/equation/code
      "content": "元素内容",
      "page": 1,              // 所在页码
      "level": 1              // 标题层级（仅 title 类型）
    }
  ],
  "plain_text": "全文纯文本拼接结果"
}
"""

# 支持的文件扩展名分类
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
_PDF_EXTS = {".pdf"}
_OFFICE_EXTS = {".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}
_TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".rst", ".rtf", ".odt", ".ods", ".epub"}
_VLM_SUPPORTED_EXTS = _IMAGE_EXTS | _PDF_EXTS | _OFFICE_EXTS | _TEXT_EXTS


def _pdf_to_page_images_b64(pdf_path: str, dpi: int = 150, max_pages: int = 30) -> List[str]:
    """
    将 PDF 文件的每一页渲染为 PNG 图片并返回 base64 列表。

    使用 PyMuPDF (pymupdf) 进行渲染，无需外部依赖。

    Args:
        pdf_path: PDF 文件绝对路径
        dpi: 渲染 DPI（越高越清晰，但 token 消耗越大）
        max_pages: 最大转换页数

    Returns:
        base64 编码的 PNG 图片列表
    """
    import pymupdf

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    pages_to_convert = min(total_pages, max_pages)

    if total_pages > max_pages:
        logger.warning(f"[vlm_parse] PDF 共 {total_pages} 页，"
                       f"超过限制 {max_pages}，只转换前 {max_pages} 页")

    logger.info(f"[vlm_parse] PDF 转图片: {os.path.basename(pdf_path)}, "
                f"pages={pages_to_convert}/{total_pages}, dpi={dpi}")

    images_b64 = []
    for page_idx in range(pages_to_convert):
        page = doc[page_idx]
        mat = pymupdf.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        png_bytes = pix.tobytes("png")
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        images_b64.append(b64)

    doc.close()
    return images_b64


def _image_file_to_b64(image_path: str) -> List[str]:
    """将单个图片文件转为 base64 列表（单元素）"""
    with open(image_path, "rb") as f:
        return [base64.b64encode(f.read()).decode("utf-8")]


def _file_to_page_images(
    file_path: str,
    dpi: int = VLM_IMAGE_DPI,
    max_pages: int = VLM_MAX_PAGES,
) -> List[str]:
    """
    将各类型文件统一转换为页面图片的 base64 列表。

    路由策略：
      - 图片 → 直接读取
      - PDF  → PyMuPDF 逐页渲染
      - Office 文档 → LibreOffice 转 PDF → PyMuPDF 渲染（回退文本渲染）
      - 文本文件 → PyMuPDF 文本渲染为图片

    Args:
        file_path: 文件绝对路径
        dpi: 渲染 DPI
        max_pages: 最大页数

    Returns:
        base64 PNG 图片列表

    Raises:
        ValueError: 不支持的格式
        RuntimeError: 转换失败
    """
    from pathlib import Path
    ext = Path(file_path).suffix.lower()
    file_name = os.path.basename(file_path)

    # 1. 图片直接读取
    if ext in _IMAGE_EXTS:
        logger.info(f"[vlm_parse] 路由: 图片文件 → 直接读取: {file_name}")
        return _image_file_to_b64(file_path)

    # 2. PDF 逐页渲染
    if ext in _PDF_EXTS:
        logger.info(f"[vlm_parse] 路由: PDF → PyMuPDF 渲染: {file_name}")
        return _pdf_to_page_images_b64(file_path, dpi=dpi, max_pages=max_pages)

    # 3. Office 文档：先尝试 LibreOffice 转 PDF
    if ext in _OFFICE_EXTS:
        logger.info(f"[vlm_parse] 路由: Office({ext}) → 检查 LibreOffice: {file_name}")
        pdf_path = _office_to_pdf(file_path)
        if pdf_path:
            try:
                logger.info(f"[vlm_parse] 路由: Office → PDF 成功 → PyMuPDF 渲染: {file_name}")
                return _pdf_to_page_images_b64(pdf_path, dpi=dpi, max_pages=max_pages)
            finally:
                try:
                    os.remove(pdf_path)
                    # 也清理临时目录
                    os.rmdir(os.path.dirname(pdf_path))
                except OSError:
                    pass
        else:
            logger.warning(f"[vlm_parse] 路由: LibreOffice 不可用，Office 文档回退为文本提取: "
                           f"{file_name}")
        return _text_to_single_image(file_path, ext)

    # 4. 文本类文件：渲染为图片
    if ext in _TEXT_EXTS:
        logger.info(f"[vlm_parse] 路由: 文本文件({ext}) → 文本渲染为图片: {file_name}")
        return _text_to_single_image(file_path, ext)

    raise ValueError(f"不支持的文件格式: {ext}，支持: {sorted(_VLM_SUPPORTED_EXTS)}")


def _find_soffice() -> Optional[str]:
    """
    查找 LibreOffice 可执行文件路径。

    搜索顺序：
      1. PATH 环境变量 (shutil.which)
      2. Windows 常见安装目录 (C:\\Program Files\\LibreOffice 等)
      3. Linux 常见安装目录 (/usr/bin, /snap/bin 等)

    Returns:
        soffice 可执行文件路径，未找到返回 None
    """
    import shutil

    # 1. PATH 中查找
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        return soffice

    # 2. 常见安装目录查找
    candidates = []
    if os.name == "nt":
        for prog_dir in [os.environ.get("ProgramFiles", r"C:\Program Files"),
                         os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")]:
            if prog_dir:
                candidates.append(os.path.join(prog_dir, "LibreOffice", "program", "soffice.exe"))
    else:
        candidates.extend([
            "/usr/bin/soffice",
            "/usr/lib/libreoffice/program/soffice",
            "/snap/bin/libreoffice",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        ])

    for path in candidates:
        if path and os.path.isfile(path):
            logger.info(f"[vlm_parse] LibreOffice 在常见安装目录找到: {path}")
            return path

    return None


def _office_to_pdf(office_path: str) -> Optional[str]:
    """
    使用 LibreOffice 将 Office 文档转换为 PDF。

    Args:
        office_path: Office 文件路径

    Returns:
        转换后的 PDF 路径，失败返回 None
    """
    import subprocess
    import tempfile

    soffice = _find_soffice()
    if not soffice:
        logger.warning("[vlm_parse] LibreOffice 未安装 (soffice/libreoffice not found in PATH or common paths)")
        return None

    output_dir = tempfile.mkdtemp(prefix="vlm_office_")
    try:
        result = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf",
             "--outdir", output_dir, office_path],
            capture_output=True, text=True, timeout=120,
            encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            logger.error(f"[vlm_parse] LibreOffice 转换失败: {result.stderr}")
            return None

        # 查找生成的 PDF
        from pathlib import Path
        pdf_name = Path(office_path).stem + ".pdf"
        pdf_path = os.path.join(output_dir, pdf_name)
        if os.path.exists(pdf_path):
            logger.info(f"[vlm_parse] Office→PDF 成功: {Path(office_path).name} → {pdf_name}")
            return pdf_path

        # 查找目录下任意 PDF
        for f in os.listdir(output_dir):
            if f.endswith(".pdf"):
                return os.path.join(output_dir, f)

        logger.error("[vlm_parse] 转换后未找到 PDF 文件")
        return None
    except subprocess.TimeoutExpired:
        logger.error("[vlm_parse] LibreOffice 转换超时 (120s)")
        return None
    except Exception as e:
        logger.error(f"[vlm_parse] LibreOffice 转换异常: {e}")
        return None


def _extract_raw_text(file_path: str, ext: str) -> str:
    """
    从文本类文件或 Office 回退路径中提取原始文本。

    适用于 txt/md/csv/html 等文本格式，或 Office 文档无法用 LibreOffice 转换时的回退。

    Returns:
        提取的文本内容，失败返回空字符串
    """
    content = ""
    if ext in {".html", ".htm"}:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            content = re.sub(r"<[^>]+>", " ", raw)
            content = re.sub(r"\s+", " ", content).strip()
        except Exception:
            return ""
    else:
        for enc in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    content = f.read()
                break
            except UnicodeDecodeError:
                continue
        else:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
    return content


def _extract_office_text(file_path: str, ext: str) -> str:
    """
    从 Office 文件中提取文本。

    新 XML 格式（.docx/.xlsx/.pptx）使用 python-docx / openpyxl / python-pptx；
    旧二进制格式（.doc/.xls/.ppt）使用 xlrd 或二进制文本片段提取；
    对 DOCX 额外做 XML 层级兜底，覆盖文本框、内容控件等 python-docx 遗漏的内容。

    当 LibreOffice 不可用时，作为 VLM 图片识别的回退方案。

    Returns:
        提取的文本内容，失败返回空字符串
    """
    file_name = os.path.basename(file_path)
    logger.info(f"[vlm_parse] _extract_office_text: 开始提取 "
                f"file={file_name}, ext={ext}")
    t0 = time.time()
    parts = []

    try:
        # ── 新 XML 格式 ──
        if ext == ".pptx":
            _extract_pptx(file_path, parts)
        elif ext == ".docx":
            _extract_docx(file_path, parts)
        elif ext == ".xlsx":
            _extract_xlsx(file_path, parts)

        # ── 旧二进制格式 ──
        elif ext == ".xls":
            _extract_xls(file_path, parts)
        elif ext == ".doc":
            _extract_doc(file_path, parts)
        elif ext == ".ppt":
            _extract_ppt(file_path, parts)

    except Exception as e:
        elapsed = round((time.time() - t0) * 1000, 1)
        logger.error(f"[vlm_parse] Office 文本提取失败 ({ext}): {e}, "
                     f"耗时={elapsed}ms", exc_info=True)
        return ""

    result = "\n".join(parts)
    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[vlm_parse] _extract_office_text: 完成 "
                f"file={file_name}, ext={ext}, "
                f"parts={len(parts)}, text_len={len(result)}, "
                f"耗时={elapsed}ms")
    return result


def _extract_pptx(file_path: str, parts: list):
    """使用 python-pptx 提取 .pptx 文本"""
    from pptx import Presentation
    prs = Presentation(file_path)
    for slide_idx, slide in enumerate(prs.slides, 1):
        slide_texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        slide_texts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    row_texts = [
                        cell.text.strip()
                        for cell in row.cells
                        if cell.text.strip()
                    ]
                    if row_texts:
                        slide_texts.append(" | ".join(row_texts))
        if slide_texts:
            parts.append(f"[幻灯片 {slide_idx}]")
            parts.extend(slide_texts)


def _extract_docx(file_path: str, parts: list):
    """使用 python-docx 提取 .docx 文本，含 XML 兜底"""
    from docx import Document
    doc = Document(file_path)
    # 标准段落提取
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
    # 表格提取
    for table in doc.tables:
        for row in table.rows:
            row_texts = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]
            if row_texts:
                parts.append(" | ".join(row_texts))
    # XML 兜底：文本框 (w:txbxContent)、内容控件 (w:sdt) 等
    if not parts:
        logger.info(f"[vlm_parse] DOCX 标准提取为空，尝试 XML 兜底: "
                    f"{os.path.basename(file_path)}")
        try:
            from lxml import etree
            xml_content = doc.element.xml
            root = etree.fromstring(xml_content.encode("utf-8")
                                    if isinstance(xml_content, str)
                                    else xml_content)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            for p in root.xpath("//w:p", namespaces=ns):
                texts = [t.text for t in p.xpath(".//w:t", namespaces=ns) if t.text]
                line = "".join(texts).strip()
                if line and line not in parts:
                    parts.append(line)
        except Exception as e:
            logger.warning(f"[vlm_parse] DOCX XML 兜底失败: {e}")


def _extract_xlsx(file_path: str, parts: list):
    """使用 openpyxl 提取 .xlsx 文本"""
    from openpyxl import load_workbook
    wb = load_workbook(file_path, read_only=True, data_only=True)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        sheet_rows = []
        for row in ws.iter_rows():
            row_texts = [
                str(cell.value).strip()
                for cell in row
                if cell.value is not None and str(cell.value).strip()
            ]
            if row_texts:
                sheet_rows.append(" | ".join(row_texts))
        if sheet_rows:
            parts.append(f"[工作表: {sheet_name}]")
            parts.extend(sheet_rows)
    wb.close()


def _extract_xls(file_path: str, parts: list):
    """使用 xlrd 提取 .xls（旧二进制格式）文本"""
    try:
        import xlrd
        wb = xlrd.open_workbook(file_path)
        for sheet in wb.sheets():
            sheet_rows = []
            for row_idx in range(sheet.nrows):
                row_texts = [
                    str(sheet.cell_value(row_idx, col_idx)).strip()
                    for col_idx in range(sheet.ncols)
                    if sheet.cell_value(row_idx, col_idx)
                ]
                if row_texts:
                    sheet_rows.append(" | ".join(row_texts))
            if sheet_rows:
                parts.append(f"[工作表: {sheet.name}]")
                parts.extend(sheet_rows)
    except ImportError:
        logger.warning("[vlm_parse] xlrd 未安装，无法解析 .xls 文件，"
                       "请安装: pip install xlrd")
        _extract_ole_text_fallback(file_path, parts)


def _extract_doc(file_path: str, parts: list):
    """
    提取 .doc（旧二进制 OLE2 格式）文本。

    python-docx 不支持 .doc，尝试从二进制中提取可读文本片段。
    """
    _extract_ole_text_fallback(file_path, parts)


def _extract_ppt(file_path: str, parts: list):
    """
    提取 .ppt（旧二进制 OLE2 格式）文本。

    python-pptx 不支持 .ppt，尝试从二进制中提取可读文本片段。
    """
    _extract_ole_text_fallback(file_path, parts)


def _extract_ole_text_fallback(file_path: str, parts: list):
    """
    旧二进制 Office 格式（.doc/.xls/.ppt）的通用文本提取兜底。

    从二进制文件中提取连续的可读文本片段（≥4 字符），
    过滤掉控制字符和乱码。虽不如 LibreOffice 转换精确，
    但能提取到大部分嵌入的文本内容。
    """
    try:
        with open(file_path, "rb") as f:
            raw = f.read()

        # 提取连续的可打印文本片段（UTF-16LE 和 ASCII 混合）
        # Office OLE2 内部常用 UTF-16LE 编码存储文本
        text_fragments = []

        # 方式1: 尝试 UTF-16LE 解码（Office 二进制内部编码）
        try:
            decoded = raw.decode("utf-16-le", errors="ignore")
            # 提取连续中文字符和 ASCII 文本（≥4 字符）
            for m in re.finditer(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffefa-zA-Z0-9\s,.;:!?，。；：！？、（）()\-]{4,}', decoded):
                fragment = m.group().strip()
                if fragment and not fragment.isspace():
                    text_fragments.append(fragment)
        except Exception:
            pass

        # 方式2: ASCII/UTF-8 解码（补充 UTF-16LE 遗漏的纯 ASCII 内容）
        try:
            decoded = raw.decode("utf-8", errors="ignore")
            for m in re.finditer(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffefa-zA-Z0-9\s,.;:!?，。；：！？、（）()\-]{4,}', decoded):
                fragment = m.group().strip()
                if fragment and fragment not in text_fragments:
                    text_fragments.append(fragment)
        except Exception:
            pass

        if text_fragments:
            # 去重并保持顺序
            seen = set()
            unique = []
            for frag in text_fragments:
                if frag not in seen:
                    seen.add(frag)
                    unique.append(frag)
            parts.extend(unique)
            logger.info(f"[vlm_parse] OLE 二进制兜底提取: {os.path.basename(file_path)}, "
                        f"{len(unique)} 个文本片段")
        else:
            logger.warning(f"[vlm_parse] OLE 二进制兜底未提取到文本: {os.path.basename(file_path)}")

    except Exception as e:
        logger.warning(f"[vlm_parse] OLE 文本提取失败: {e}")


def _is_text_quality_ok(text: str) -> bool:
    """
    检查提取的文本质量是否可接受。

    用于旧二进制格式（.doc/.ppt）的 OLE 提取结果评估。
    如果"可读字符"比例低于阈值，说明提取结果以乱码为主。

    Returns:
        True = 质量可接受，False = 乱码过多
    """
    if not text or not text.strip():
        return False

    # 取前 2000 字符采样（避免大文件性能问题）
    sample = text[:2000]
    total = len(sample.strip())
    if total < 20:
        return False

    readable = 0
    for ch in sample:
        if ch in (' ', '\n', '\r', '\t'):
            readable += 1
        elif '\u4e00' <= ch <= '\u9fff':   # CJK 汉字
            readable += 1
        elif ch.isascii() and ch.isalpha():  # 英文字母
            readable += 1
        elif ch in '0123456789.,;:!?，。；：！？、（）()\"\'-/\\@#$%&*+=<>[]{}|~^`_ ':
            readable += 1
        elif '\u3000' <= ch <= '\u303f':     # CJK 符号
            readable += 1
        elif '\uff00' <= ch <= '\uffef':     # 全角字符
            readable += 1

    ratio = readable / total
    logger.info(f"[vlm_parse] 文本质量检查: 可读比例={ratio:.1%} ({readable}/{total})")
    return ratio >= 0.50


def _text_to_single_image(file_path: str, ext: str) -> List[str]:
    """
    读取文本类文件内容，使用 PyMuPDF 渲染为单张纯文本图片。

    适用于 txt/md/csv/html 等文本格式，或 Office 文档无法用 LibreOffice 转换时的回退。

    Args:
        file_path: 文件路径
        ext: 文件扩展名

    Returns:
        单元素 base64 PNG 图片列表
    """
    import pymupdf

    # Office 文件用专用提取器，其他用通用文本读取
    if ext in _OFFICE_EXTS:
        content = _extract_office_text(file_path, ext)
    else:
        content = _extract_raw_text(file_path, ext)

    if not content.strip():
        content = "[文件内容为空]"

    # 截断过长内容
    max_chars = 15000
    if len(content) > max_chars:
        content = content[:max_chars] + "\n\n... [内容过长，已截断]"

    # PyMuPDF 渲染文本为 A4 图片
    page_width, page_height = 595, 842  # A4 at 72 DPI
    doc = pymupdf.open()
    page = doc.new_page(width=page_width, height=page_height)
    rect = pymupdf.Rect(40, 40, page_width - 40, page_height - 40)
    page.insert_textbox(
        rect, content, fontsize=10, fontname="helv",
        color=(0, 0, 0), align=0,
    )
    pix = page.get_pixmap()
    png_bytes = pix.tobytes("png")
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    doc.close()

    logger.info(f"[vlm_parse] 文本→图片: {os.path.basename(file_path)}, "
                f"{len(content)} chars → {pix.width}x{pix.height}px")
    return [b64]


def _build_vlm_messages(images_b64: List[str], file_name: str) -> List[Dict]:
    """
    构建发送给 VL 模型的多模态消息。

    每页图片作为一个 image_url 元素，加上解析指令。
    """
    user_content = []

    # 添加每页图片
    for i, b64 in enumerate(images_b64):
        user_content.append({
            "type": "text",
            "text": f"[第 {i + 1} 页]",
        })
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    # 最后加上解析指令
    user_content.append({
        "type": "text",
        "text": (f"\n以上是文件《{file_name}》的共 {len(images_b64)} 页图片。"
                 f"请解析每一页的内容，输出结构化 JSON。"),
    })

    messages = [
        {"role": "system", "content": _VLM_PARSE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return messages


def _parse_vlm_response(response_text: str) -> Dict[str, Any]:
    """
    解析 VL 模型返回的 JSON 字符串。

    处理 VL 模型可能在 JSON 前后包含额外文本的情况。
    """
    text = response_text.strip()

    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试提取 ```json ... ``` 代码块
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 尝试提取第一个 { ... } 块
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # 解析失败，返回原始文本作为 plain_text
    logger.warning(f"[vlm_parse] VL 模型返回内容无法解析为 JSON，"
                   f"返回原始文本 (len={len(text)})")
    return {
        "file_type": "unknown",
        "total_pages": 0,
        "elements": [{"type": "paragraph", "content": text, "page": 1}],
        "plain_text": text,
        "parse_warning": "VL 模型返回内容无法解析为 JSON，已作为纯文本处理",
    }


# ── VLM 分批处理的单批次大小上限 ──
_VLM_BATCH_PAGES = 20


def _call_vlm_single_batch(
    images_b64: List[str],
    file_name: str,
    page_offset: int,
    max_tokens: int = 8192,
    temperature: float = 0.1,
) -> Dict[str, Any]:
    """
    对一批页面图片调用 VL 模型解析，返回解析后的结构化结果。

    Args:
        images_b64: 当前批次的 base64 图片列表
        file_name: 文件名（用于提示词）
        page_offset: 当前批次在全文中的页码偏移量（0-based），
                     用于修正返回结果中的 page 字段
        max_tokens: 最大输出 token
        temperature: 采样温度

    Returns:
        _parse_vlm_response 的结果，其中 elements 的 page 已加上偏移量
    """
    messages = _build_vlm_messages(images_b64, file_name)
    batch_start_page = page_offset + 1
    logger.info(f"[vlm_parse] 调用 VL 模型: batch pages "
                f"{batch_start_page}-{batch_start_page + len(images_b64) - 1}, "
                f"{len(images_b64)} 页 (model={VLM_MODEL})")

    try:
        response = _vlm_client.chat.completions.create(
            model=VLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response_text = response.choices[0].message.content or ""
    except Exception as e:
        raise RuntimeError(f"VL 模型调用失败 (model={VLM_MODEL}): {e}") from e

    if not response_text.strip():
        raise RuntimeError(f"VL 模型返回空结果 (batch pages {batch_start_page}-"
                           f"{batch_start_page + len(images_b64) - 1})")

    logger.info(f"[vlm_parse] VL 批次完成: pages {batch_start_page}-"
                f"{batch_start_page + len(images_b64) - 1}, "
                f"response_len={len(response_text)}")

    parsed = _parse_vlm_response(response_text)

    # 修正 elements 中的 page 字段，加上偏移量
    if page_offset > 0:
        for elem in parsed.get("elements", []):
            original_page = elem.get("page", 1)
            if isinstance(original_page, int):
                elem["page"] = original_page + page_offset

    return parsed


def parse_file_with_vlm(
    file_path: str,
    dpi: int = VLM_IMAGE_DPI,
    max_pages: int = VLM_MAX_PAGES,
    max_tokens: int = 8192,
    temperature: float = 0.1,
) -> Dict[str, Any]:
    """
    使用多模态 VL 模型直接识别文件内容，生成结构化解析结果。

    该方法将文件（PDF/图片）转换为页面图片，发送给 VL 模型（如 Qwen2.5-VL）
    进行视觉理解，模型直接"看"文档并输出结构化 JSON 解析结果。

    当页数超过 _VLM_BATCH_PAGES（20 页）时，自动分批调用 VLM 并合并结果，
    避免单次请求体过大导致连接超时或 GPU 显存溢出。

    与传统解析器（unstructured/MinerU）的区别：
      - 传统解析器：基于规则/模型提取文本元素
      - VL 模型解析：直接视觉理解，能识别复杂排版、图表、手写内容等

    支持格式：
      - PDF (.pdf) — 每页转为图片后识别
      - 图片 (.jpg/.jpeg/.png/.bmp/.tif/.tiff/.webp/.gif) — 直接识别
      - Office 文档 (.doc/.docx/.ppt/.pptx/.xls/.xlsx) — 需 LibreOffice 转 PDF
      - 文本文件 (.txt/.md/.csv/.html/.htm/.rst 等) — 文本渲染为图片后识别

    Args:
        file_path: 文件绝对路径
        dpi: PDF 渲染 DPI（默认 150，越高越清晰但 token 消耗越大）
        max_pages: 最大转换页数（默认 30）
        max_tokens: VL 模型最大输出 token 数（默认 8192）
        temperature: 采样温度（默认 0.1，解析任务用低温保证稳定性）

    Returns:
        {
            "file_name": "文件名",
            "file_path": "文件路径",
            "file_type": "文档类型",
            "total_pages": 总页数,
            "elements": [
                {"type": "title", "content": "标题文本", "page": 1, "level": 1},
                {"type": "paragraph", "content": "段落文本", "page": 1},
                {"type": "table", "content": "<table>...</table>", "page": 2},
                ...
            ],
            "plain_text": "全文纯文本",
            "parse_time_ms": 解析耗时(毫秒),
            "vlm_model": "使用的 VL 模型名称",
            "page_images_count": 实际转换的图片页数,
        }

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的文件格式
        RuntimeError: VL 模型调用失败
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in _VLM_SUPPORTED_EXTS:
        raise ValueError(
            f"不支持的文件格式: {ext}，"
            f"VL 解析支持: {sorted(_VLM_SUPPORTED_EXTS)}"
        )

    file_name = os.path.basename(file_path)
    t0 = time.time()

    logger.info(f"[vlm_parse] 开始解析: {file_name} (ext={ext}, "
                f"dpi={dpi}, max_pages={max_pages}, model={VLM_MODEL})")

    # ── 快速路径：文本类文件 / Office 回退 → 直接提取文本，跳过 VLM ──
    _raw_text = ""
    _skip_vlm = False
    if ext in _TEXT_EXTS:
        _raw_text = _extract_raw_text(file_path, ext)
        if _raw_text.strip():
            _skip_vlm = True
            logger.info(f"[vlm_parse] 文本文件直接提取文本: {file_name}, "
                        f"{len(_raw_text)} chars（跳过 VLM）")
        else:
            logger.warning(f"[vlm_parse] 文本文件提取内容为空，回退 VLM 图片识别: {file_name}")
    elif ext in _OFFICE_EXTS:
        soffice = _find_soffice()
        if not soffice:
            _raw_text = _extract_office_text(file_path, ext)
            # 旧二进制格式（.doc/.ppt）的 OLE 提取容易产生乱码，需检测质量
            _old_binary_ext = {".doc", ".ppt"}
            if _raw_text.strip() and ext in _old_binary_ext and not _is_text_quality_ok(_raw_text):
                logger.warning(f"[vlm_parse] Office 旧格式({ext})文本提取质量不佳"
                               f"（乱码比例过高），回退 VLM 图片识别: {file_name}")
                _raw_text = ""
            elif _raw_text.strip():
                _skip_vlm = True
                logger.info(f"[vlm_parse] Office 文档无 LibreOffice，直接提取文本: {file_name}, "
                            f"{len(_raw_text)} chars（跳过 VLM）")
            else:
                logger.warning(f"[vlm_parse] Office 文档文本提取为空，回退 VLM 图片识别: {file_name}")

    if _skip_vlm and _raw_text.strip():
        parse_time_ms = round((time.time() - t0) * 1000, 1)
        max_chars = 15000
        content = _raw_text[:max_chars]
        if len(_raw_text) > max_chars:
            content += "\n\n... [内容过长，已截断]"
        return {
            "file_name": file_name,
            "file_path": file_path,
            "file_type": ext.lstrip("."),
            "total_pages": 1,
            "elements": [{"type": "paragraph", "content": content, "page": 1}],
            "plain_text": content,
            "parse_time_ms": parse_time_ms,
            "vlm_model": "raw_text_extraction",
            "page_images_count": 0,
        }

    # Step 1: 将文件转为页面图片（统一路由）
    try:
        images_b64 = _file_to_page_images(file_path, dpi=dpi, max_pages=max_pages)
    except Exception as e:
        raise RuntimeError(f"文件转图片失败: {e}") from e

    if not images_b64:
        raise RuntimeError("文件转换后无图片内容")

    page_count = len(images_b64)
    logger.info(f"[vlm_parse] 图片转换完成: {page_count} 页")

    # Step 2: 分批调用 VL 模型（超过 _VLM_BATCH_PAGES 时自动分批）
    batch_size = _VLM_BATCH_PAGES

    if page_count <= batch_size:
        # ── 单批次：直接调用（原始逻辑） ──
        parsed = _call_vlm_single_batch(
            images_b64, file_name, page_offset=0,
            max_tokens=max_tokens, temperature=temperature,
        )
    else:
        # ── 多批次：按 batch_size 分页调用，合并结果 ──
        num_batches = (page_count + batch_size - 1) // batch_size
        logger.info(f"[vlm_parse] 页数 {page_count} 超过单批上限 {batch_size}，"
                    f"分为 {num_batches} 批次处理")

        all_elements = []
        all_plain_texts = []
        file_type = ext.lstrip(".")
        batch_warnings = []

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, page_count)
            batch_images = images_b64[start:end]

            logger.info(f"[vlm_parse] 批次 {batch_idx + 1}/{num_batches}: "
                        f"pages {start + 1}-{end} ({len(batch_images)} 页)")

            try:
                batch_parsed = _call_vlm_single_batch(
                    batch_images, file_name, page_offset=start,
                    max_tokens=max_tokens, temperature=temperature,
                )
            except Exception as e:
                logger.error(f"[vlm_parse] 批次 {batch_idx + 1} 失败: {e}")
                batch_warnings.append(f"批次 {batch_idx + 1} (pages {start + 1}-{end}) 失败: {e}")
                continue

            # 合并 elements
            all_elements.extend(batch_parsed.get("elements", []))

            # 合并 plain_text
            batch_text = batch_parsed.get("plain_text", "")
            if batch_text.strip():
                all_plain_texts.append(batch_text)

            # 取第一批的 file_type
            if batch_idx == 0:
                file_type = batch_parsed.get("file_type", file_type)

            # 收集警告
            if "parse_warning" in batch_parsed:
                batch_warnings.append(
                    f"批次 {batch_idx + 1}: {batch_parsed['parse_warning']}")

        # 组装合并结果
        merged_plain_text = "\n\n".join(all_plain_texts)
        parsed = {
            "file_type": file_type,
            "total_pages": page_count,
            "elements": all_elements,
            "plain_text": merged_plain_text,
        }
        if batch_warnings:
            parsed["parse_warning"] = "; ".join(batch_warnings)

        logger.info(f"[vlm_parse] 分批合并完成: {num_batches} 批次, "
                    f"总 elements={len(all_elements)}, "
                    f"合并 plain_text_len={len(merged_plain_text)}")

    # Step 3: 组装最终结果
    t1 = time.time()
    parse_time_ms = round((t1 - t0) * 1000, 1)

    # 补充元数据
    result = {
        "file_name": file_name,
        "file_path": file_path,
        "file_type": parsed.get("file_type", ext.lstrip(".")),
        "total_pages": parsed.get("total_pages", page_count),
        "elements": parsed.get("elements", []),
        "plain_text": parsed.get("plain_text", ""),
        "parse_time_ms": parse_time_ms,
        "vlm_model": VLM_MODEL,
        "page_images_count": page_count,
    }

    # 如果 VL 没生成 plain_text，从 elements 拼接
    if not result["plain_text"] and result["elements"]:
        parts = []
        for elem in result["elements"]:
            content = elem.get("content", "")
            if content.strip():
                parts.append(content)
        result["plain_text"] = "\n".join(parts)

    # 最终兜底：VLM 返回空内容时，尝试用原始文本提取作为 fallback
    if not result["plain_text"] and ext in (_TEXT_EXTS | _OFFICE_EXTS):
        if ext in _OFFICE_EXTS:
            fallback_text = _extract_office_text(file_path, ext)
        else:
            fallback_text = _extract_raw_text(file_path, ext)
        if fallback_text.strip():
            logger.warning(f"[vlm_parse] VLM 返回空内容，使用原始文本提取作为兜底: "
                           f"{file_name}, {len(fallback_text)} chars")
            max_chars = 15000
            content = fallback_text[:max_chars]
            if len(fallback_text) > max_chars:
                content += "\n\n... [内容过长，已截断]"
            result["plain_text"] = content
            result["elements"] = [{"type": "paragraph", "content": content, "page": 1}]
            result["parse_warning"] = "VLM 返回空内容，已使用原始文本提取作为兜底"

    # 如果有警告信息
    if "parse_warning" in parsed:
        result["parse_warning"] = parsed["parse_warning"]

    logger.info(f"[vlm_parse] 解析完成: {file_name}, "
                f"elements={len(result['elements'])}, "
                f"plain_text_len={len(result['plain_text'])}, "
                f"耗时={parse_time_ms}ms")

    return result


def parse_file_to_plain_text_with_vlm(
    file_path: str,
    dpi: int = VLM_IMAGE_DPI,
    max_pages: int = VLM_MAX_PAGES,
) -> str:
    """
    使用 VL 模型解析文件并只返回纯文本（便捷函数）。

    等同于 parse_file_with_vlm() 后提取 plain_text 字段。

    Args:
        file_path: 文件路径
        dpi: PDF 渲染 DPI
        max_pages: 最大页数

    Returns:
        文件纯文本内容
    """
    result = parse_file_with_vlm(file_path, dpi=dpi, max_pages=max_pages)
    return result.get("plain_text", "")


# ===================== 【多模态文件对话（VL 模型直接看图回答）】 =====================

_VLM_CHAT_SYSTEM_PROMPT = """你是一个专业的文档视觉理解助手。用户将提供一份文档的页面图片，请你直接"看"这些图片内容来回答用户的问题。

要求：
1. 严格基于图片中可见的内容回答，不要编造图片中不存在的信息
2. 如果图片内容不足以回答问题，请明确说明
3. 注意图片中的文字、表格、图表、公式等所有信息
4. 回答时引用原文关键信息
5. 使用 Markdown 格式组织回答"""


def chat_file_with_vlm(
    file_path: str,
    query: str,
    dpi: int = VLM_IMAGE_DPI,
    max_pages: int = VLM_MAX_PAGES,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    stream: bool = True,
):
    """
    使用 VL 多模态模型直接"看"文件图片并回答问题。

    流程：文件 → _file_to_page_images(转图片) → 图片+问题 → VL 模型流式回答

    与 parse_file_with_vlm 的区别：
      - parse_file_with_vlm: 文件→图片→VLM解析→结构化JSON（解析用途）
      - chat_file_with_vlm:  文件→图片→VLM直接看图+问题→对话回答（对话用途）

    支持格式（全格式，由 _file_to_page_images 统一路由）：
      - PDF / 图片 / Office 文档 / 文本文件

    Args:
        file_path: 文件绝对路径
        query: 用户问题
        dpi: PDF 渲染 DPI
        max_pages: 最大转换页数
        max_tokens: 最大输出 token
        temperature: 采样温度
        stream: 是否流式（默认 True）

    Returns:
        stream=True 时返回 generator，每次 yield dict:
            {"type": "chunk", "content": "增量文本"}
            {"type": "done", "total_length": 123}
            {"type": "error", "message": "错误信息"}
        stream=False 时返回完整文本 str
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in _VLM_SUPPORTED_EXTS:
        raise ValueError(
            f"不支持的文件格式: {ext}，支持: {sorted(_VLM_SUPPORTED_EXTS)}"
        )

    file_name = os.path.basename(file_path)

    # Step 1: 文件转图片
    images_b64 = _file_to_page_images(file_path, dpi=dpi, max_pages=max_pages)
    if not images_b64:
        raise RuntimeError("文件转换后无图片内容")

    page_count = len(images_b64)
    logger.info(f"[vlm_chat] 文件转图片完成: {file_name}, pages={page_count}")

    # Step 2: 构建多模态对话消息
    user_content = []
    for i, b64 in enumerate(images_b64):
        user_content.append({"type": "text", "text": f"[第 {i + 1} 页]"})
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    user_content.append({
        "type": "text",
        "text": (f"\n请根据以上 {page_count} 页文档图片，回答以下问题：\n{query}"),
    })

    messages = [
        {"role": "system", "content": _VLM_CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    # Step 3: 调用 VL 模型
    if stream:
        return _vlm_chat_stream(messages, file_name, page_count, max_tokens, temperature)
    else:
        try:
            resp = _vlm_client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            raise RuntimeError(f"VL 模型调用失败: {e}") from e


def _vlm_chat_stream(messages, file_name, page_count, max_tokens, temperature):
    """VL 模型流式对话内部生成器"""
    full_response = ""
    try:
        stream = _vlm_client.chat.completions.create(
            model=VLM_MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                yield {"type": "chunk", "content": content}
    except Exception as e:
        logger.error(f"[vlm_chat] VL 模型调用失败: {e}", exc_info=True)
        yield {"type": "error", "message": f"VL 模型调用失败: {e}"}
        return

    logger.info(f"[vlm_chat] 对话完成: file={file_name}, "
                f"pages={page_count}, response_len={len(full_response)}")
    yield {"type": "done", "total_length": len(full_response)}


# ===================== 【健康检查】 =====================
def check_llm_available() -> bool:
    """检查 LLM 服务是否可用"""
    try:
        resp = _llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
        return bool(resp.choices[0].message.content)
    except Exception:
        return False


def check_emb_available() -> bool:
    """检查 Embedding 服务是否可用"""
    try:
        resp = _emb_client.embeddings.create(
            model=EMB_MODEL,
            input=["test"],
        )
        return len(resp.data) > 0
    except Exception:
        return False


if __name__ == "__main__":
    print("🔍 检查 LLM 服务...")
    print(f"  LLM: {LLM_BASE_URL} / {LLM_MODEL}")
    print(f"  EMB: {EMB_BASE_URL} / {EMB_MODEL}")
    print(f"  LLM 可用: {check_llm_available()}")
    print(f"  EMB 可用: {check_emb_available()}")
