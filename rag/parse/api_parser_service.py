"""
api_parser_service.py - 基于 deepdoc 的文档解析方法模块

提供文档解析的核心方法，供 routers/api_parse.py 路由层调用。

支持格式：
  - PDF (.pdf) - 使用 pdfplumber 提取文本和表格
  - Word (.doc, .docx) - 使用 RAGFlowDocxParser
  - Excel (.xls, .xlsx, .csv) - 使用 RAGFlowExcelParser
  - PPT (.ppt, .pptx) - 使用 RAGFlowPptParser
  - 纯文本 (.txt, .md) - 使用 RAGFlowTxtParser / RAGFlowMarkdownParser
  - HTML (.html, .htm) - 使用 RAGFlowHtmlParser

主要方法：
  - parse_single_file(file_path, source_url) -> dict   解析单个文件
  - make_output_filename(src_name) -> str               生成输出文件名
  - get_supported_extensions() -> set                   获取支持的格式
"""

import os
import sys
import json
import time
import hashlib
import logging
import types
import re
import importlib
import importlib.util
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Optional

# ===================== 路径配置 =====================
_SCRIPT_DIR = Path(__file__).resolve().parent          # rag/parse/
_RAG_DIR = _SCRIPT_DIR.parent                          # rag/
_DEEPDOC_DIR = _SCRIPT_DIR / "deepdoc"

# 临时文件目录
TEMP_DIR = _SCRIPT_DIR / "temp"
TEMP_UPLOAD_DIR = TEMP_DIR / "uploads"
TEMP_PARSED_DIR = TEMP_DIR / "parsed"
ERROR_PARSE_DIR = _SCRIPT_DIR / "error_parse"  # deepdoc 解析失败文件存档

# 确保临时目录存在
TEMP_DIR.mkdir(parents=True, exist_ok=True)
TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
TEMP_PARSED_DIR.mkdir(parents=True, exist_ok=True)
ERROR_PARSE_DIR.mkdir(parents=True, exist_ok=True)

# ===================== 设置 Python 路径 =====================
_parse_dir_str = str(_SCRIPT_DIR)
if _parse_dir_str not in sys.path:
    sys.path.insert(0, _parse_dir_str)

# ===================== 补充 rag.nlp.rag_tokenizer =====================
# 当作为模块被 main.py 导入时，rag 已被解析为项目级 rag/ 包，
# 其中没有 nlp 子模块。需要手动创建 stub 模块。
import re as _re_mod

_rag_nlp_mod = sys.modules.get('rag.nlp')
if _rag_nlp_mod is None:
    _rag_nlp_mod = types.ModuleType('rag.nlp')
    _rag_nlp_mod.__path__ = [str(_SCRIPT_DIR / 'rag' / 'nlp')]
    sys.modules['rag.nlp'] = _rag_nlp_mod

# 注入 rag.nlp 中可能被 deepdoc parser 依赖的函数 stub
if not hasattr(_rag_nlp_mod, 'find_codec'):
    def _find_codec(blob):
        """Stub: 检测文本编码，默认 utf-8"""
        return 'utf-8'
    _rag_nlp_mod.find_codec = _find_codec

if not hasattr(_rag_nlp_mod, 'is_english'):
    def _is_en(text):
        """Stub: 判断文本是否为英文"""
        if not text:
            return False
        en_chars = sum(1 for c in text if c.isascii() and c.isalpha())
        return en_chars / max(len(text), 1) > 0.8
    _rag_nlp_mod.is_english = _is_en

if not hasattr(_rag_nlp_mod, 'append_context2table_image4pdf'):
    def _noop(*args, **kwargs):
        pass
    _rag_nlp_mod.append_context2table_image4pdf = _noop

_rag_tokenizer_mod = sys.modules.get('rag.nlp.rag_tokenizer')
if _rag_tokenizer_mod is None:
    # 尝试从真实文件加载
    _real_tokenizer = _SCRIPT_DIR / 'rag' / 'nlp' / 'rag_tokenizer.py'
    if _real_tokenizer.exists():
        _spec = importlib.util.spec_from_file_location('rag.nlp.rag_tokenizer', str(_real_tokenizer))
        _rag_tokenizer_mod = importlib.util.module_from_spec(_spec)
        sys.modules['rag.nlp.rag_tokenizer'] = _rag_tokenizer_mod
        try:
            _spec.loader.exec_module(_rag_tokenizer_mod)
        except Exception:
            pass
    else:
        _rag_tokenizer_mod = types.ModuleType('rag.nlp.rag_tokenizer')
        sys.modules['rag.nlp.rag_tokenizer'] = _rag_tokenizer_mod

if not hasattr(_rag_tokenizer_mod, 'tokenize'):
    class _RagTokenizerStub:
        def tokenize(self, text):
            if not text:
                return ""
            return " ".join(re.findall(r'[\u4e00-\u9fff]|[a-zA-Z]+|[0-9]+|[^\s\u4e00-\u9fff]', str(text)))
        def fine_grained_tokenize(self, tks):
            return tks
        def tag(self, word):
            return "n"
        def freq(self, word):
            return 1

    _stub = _RagTokenizerStub()
    _rag_tokenizer_mod.tokenize = _stub.tokenize
    _rag_tokenizer_mod.fine_grained_tokenize = _stub.fine_grained_tokenize
    _rag_tokenizer_mod.tag = _stub.tag
    _rag_tokenizer_mod.freq = _stub.freq

# ===================== 补充 rag.utils.lazy_image =====================
# docx_parser.py 依赖 rag.utils.lazy_image，需要创建 stub
_rag_utils_mod = sys.modules.get('rag.utils')
if _rag_utils_mod is None:
    _rag_utils_mod = types.ModuleType('rag.utils')
    _rag_utils_mod.__path__ = []
    sys.modules['rag.utils'] = _rag_utils_mod

_rag_utils_lazy_mod = sys.modules.get('rag.utils.lazy_image')
if _rag_utils_lazy_mod is None:
    _rag_utils_lazy_mod = types.ModuleType('rag.utils.lazy_image')
    sys.modules['rag.utils.lazy_image'] = _rag_utils_lazy_mod

if not hasattr(_rag_utils_lazy_mod, 'LazyDocxImage'):
    class _LazyDocxImageStub:
        """Stub for rag.utils.lazy_image.LazyDocxImage"""
        def __init__(self, image_blobs=None):
            self.image_blobs = image_blobs or []
    _rag_utils_lazy_mod.LazyDocxImage = _LazyDocxImageStub

if not hasattr(_rag_utils_lazy_mod, 'ensure_pil_image'):
    def _ensure_pil_image_stub(*args, **kwargs):
        return None
    _rag_utils_lazy_mod.ensure_pil_image = _ensure_pil_image_stub

if not hasattr(_rag_utils_lazy_mod, 'open_image_for_processing'):
    def _open_image_stub(*args, **kwargs):
        return None
    _rag_utils_lazy_mod.open_image_for_processing = _open_image_stub

if not hasattr(_rag_utils_lazy_mod, 'is_image_like'):
    def _is_image_like_stub(*args, **kwargs):
        return False
    _rag_utils_lazy_mod.is_image_like = _is_image_like_stub

# ===================== 注册 deepdoc 包（绕过 beartype） =====================
_deepdoc_pkg = types.ModuleType("deepdoc")
_deepdoc_pkg.__path__ = [str(_DEEPDOC_DIR)]
sys.modules.setdefault("deepdoc", _deepdoc_pkg)

_deepdoc_parser_pkg = types.ModuleType("deepdoc.parser")
_deepdoc_parser_pkg.__path__ = [str(_DEEPDOC_DIR / "parser")]
sys.modules.setdefault("deepdoc.parser", _deepdoc_parser_pkg)

# ===================== 通过 importlib 加载各解析器模块 =====================
_deepdoc_parser_dir = _DEEPDOC_DIR / "parser"


def _load_module_from_file(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 先加载 utils
_load_module_from_file("deepdoc.parser.utils", str(_deepdoc_parser_dir / "utils.py"))

# 加载各解析器
_ppt_mod = _load_module_from_file("deepdoc.parser.ppt_parser", str(_deepdoc_parser_dir / "ppt_parser.py"))
_docx_mod = _load_module_from_file("deepdoc.parser.docx_parser", str(_deepdoc_parser_dir / "docx_parser.py"))
_excel_mod = _load_module_from_file("deepdoc.parser.excel_parser", str(_deepdoc_parser_dir / "excel_parser.py"))
_txt_mod = _load_module_from_file("deepdoc.parser.txt_parser", str(_deepdoc_parser_dir / "txt_parser.py"))
_html_mod = _load_module_from_file("deepdoc.parser.html_parser", str(_deepdoc_parser_dir / "html_parser.py"))
_md_mod = _load_module_from_file("deepdoc.parser.markdown_parser", str(_deepdoc_parser_dir / "markdown_parser.py"))

RAGFlowPptParser = _ppt_mod.RAGFlowPptParser
RAGFlowDocxParser = _docx_mod.RAGFlowDocxParser
RAGFlowExcelParser = _excel_mod.RAGFlowExcelParser
RAGFlowTxtParser = _txt_mod.RAGFlowTxtParser
RAGFlowHtmlParser = _html_mod.RAGFlowHtmlParser
RAGFlowMarkdownParser = _md_mod.RAGFlowMarkdownParser
MarkdownElementExtractor = _md_mod.MarkdownElementExtractor

# ===================== 日志配置 =====================
# 注意: 不再调用 basicConfig，由 main.py 统一配置
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ===================== 文件类型映射 =====================
SUPPORTED_EXTENSIONS = {
    ".pdf", ".doc", ".docx",
    ".ppt", ".pptx",
    ".xls", ".xlsx", ".csv",
    ".txt", ".md",
    ".html", ".htm",
}


# ===================== 工具函数 =====================

def get_supported_extensions() -> set:
    """获取支持的文件扩展名集合"""
    return SUPPORTED_EXTENSIONS


def make_output_filename(src_name: str) -> str:
    """生成输出文件名：parsed_{原文件名去扩展}_{扩展}_{8位hash}.json"""
    stem = Path(src_name).stem
    ext = Path(src_name).suffix.lower().lstrip('.')
    hash_str = hashlib.md5(src_name.encode()).hexdigest()[:8]
    safe_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)
    return f"parsed_{safe_stem}_{ext}_{hash_str}.json"


def convert_with_libreoffice(src_path: Path, target_format: str) -> Path:
    """使用 LibreOffice 将文件转换为目标格式"""
    import subprocess
    tmp_dir = Path(tempfile.mkdtemp(dir=str(TEMP_DIR)))
    result = subprocess.run(
        ["soffice", "--headless", "--convert-to", target_format, "--outdir", str(tmp_dir), str(src_path)],
        capture_output=True, text=True, timeout=120
    )
    converted = tmp_dir / (src_path.stem + "." + target_format)
    if converted.exists():
        return converted
    raise RuntimeError(f"LibreOffice 转换失败: {result.stderr}")


# ===================== 各格式解析函数 =====================

def parse_pdf(file_path: Path) -> tuple:
    """使用 pdfplumber 解析 PDF，返回 (elements, parser_name)"""
    import pdfplumber
    elements = []
    with pdfplumber.open(str(file_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                elements.append({
                    "type": "paragraph",
                    "content": text.strip(),
                    "page_number": page_num,
                    "source": "pdfplumber_text",
                })
            tables = page.extract_tables()
            for table_idx, table in enumerate(tables):
                if not table:
                    continue
                table_lines = []
                for row in table:
                    cells = [str(c).strip() if c else "" for c in row]
                    table_lines.append(" | ".join(cells))
                table_text = "\n".join(table_lines)
                if table_text.strip():
                    elements.append({
                        "type": "table",
                        "content": table_text,
                        "page_number": page_num,
                        "table_index": table_idx,
                        "source": "pdfplumber_table",
                    })
    return elements, "pdfplumber"


def parse_ppt(file_path: Path) -> list:
    """使用 RAGFlowPptParser 解析 PPT/PPTX"""
    parser = RAGFlowPptParser()
    try:
        txts = parser(str(file_path), from_page=0, to_page=999999)
    except Exception:
        if file_path.suffix.lower() == ".ppt":
            logger.info(f"  .ppt 格式不支持，尝试 LibreOffice 转换")
            pptx_path = convert_with_libreoffice(file_path, "pptx")
            try:
                txts = parser(str(pptx_path), from_page=0, to_page=999999)
            finally:
                try:
                    pptx_path.unlink()
                    pptx_path.parent.rmdir()
                except Exception:
                    pass
        else:
            raise
    elements = []
    for i, page_text in enumerate(txts, 1):
        if page_text.strip():
            lines = page_text.strip().split('\n')
            for line in lines:
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                is_title = (
                    len(line_stripped) < 40
                    and not line_stripped.endswith(('。', '.', '，', ',', '；', ';'))
                    and not any(c.isdigit() for c in line_stripped[:3])
                )
                elements.append({
                    "type": "title" if is_title else "paragraph",
                    "content": line_stripped,
                    "page_number": i,
                    "source": "deepdoc_ppt",
                })
    return elements


def parse_docx(file_path: Path) -> list:
    """使用 RAGFlowDocxParser 解析 DOCX"""
    parser = RAGFlowDocxParser()
    secs, tbls = parser(str(file_path))
    elements = []
    for text, style_name in secs:
        if not text.strip():
            continue
        elem_type = "title" if "Heading" in style_name or "标题" in style_name else "paragraph"
        elements.append({
            "type": elem_type,
            "content": text.strip(),
            "style": style_name,
            "source": "deepdoc_docx",
        })
    for tbl_idx, tbl in enumerate(tbls):
        if not tbl:
            continue
        if isinstance(tbl, list):
            table_text = "\n".join(str(item) for item in tbl)
        else:
            table_text = str(tbl)
        if table_text.strip():
            elements.append({
                "type": "table",
                "content": table_text,
                "table_index": tbl_idx,
                "source": "deepdoc_docx_table",
            })
    return elements


def parse_doc(file_path: Path) -> list:
    """解析 .doc 文件（先转换为 .docx 再解析）"""
    try:
        docx_path = convert_with_libreoffice(file_path, "docx")
        try:
            return parse_docx(docx_path)
        finally:
            try:
                docx_path.unlink()
                docx_path.parent.rmdir()
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"  .doc 转换失败 ({e})，尝试直接读取文本")
        for enc in ["utf-8", "gbk", "gb2312"]:
            try:
                text = file_path.read_text(encoding=enc)
                if text.strip():
                    return [{"type": "paragraph", "content": text.strip(), "source": "deepdoc_doc_fallback"}]
            except (UnicodeDecodeError, UnicodeError):
                continue
        return []


def parse_excel(file_path: Path) -> list:
    """使用 RAGFlowExcelParser 解析 Excel/CSV"""
    parser = RAGFlowExcelParser()
    binary = file_path.read_bytes()
    rows = parser(binary)
    elements = []
    if rows:
        table_lines = [row.strip() for row in rows if row.strip()]
        if table_lines:
            elements.append({
                "type": "table",
                "content": "\n".join(table_lines),
                "source": "deepdoc_excel",
                "row_count": len(table_lines),
            })
    if not elements:
        try:
            md_text = parser.markdown(binary)
            if md_text and md_text.strip():
                elements.append({
                    "type": "table",
                    "content": md_text.strip(),
                    "source": "deepdoc_excel_markdown",
                })
        except Exception:
            pass
    return elements


def parse_txt(file_path: Path) -> list:
    """使用 RAGFlowTxtParser 解析纯文本"""
    parser = RAGFlowTxtParser()
    binary = file_path.read_bytes()
    chunks = parser(str(file_path), binary=binary, chunk_token_num=512)
    elements = []
    for chunk_pair in chunks:
        chunk_text = chunk_pair[0] if isinstance(chunk_pair, (list, tuple)) else str(chunk_pair)
        if chunk_text.strip():
            elements.append({
                "type": "paragraph",
                "content": chunk_text.strip(),
                "source": "deepdoc_txt",
            })
    return elements


def parse_markdown(file_path: Path) -> list:
    """使用 RAGFlowMarkdownParser 解析 Markdown"""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    parser = RAGFlowMarkdownParser(chunk_token_num=512)
    remainder, tables = parser.extract_tables_and_remainder(text)
    elements = []
    extractor = MarkdownElementExtractor(remainder)
    sections = extractor.extract_elements()
    for section in sections:
        if isinstance(section, str) and section.strip():
            text_s = section.strip()
            if text_s.startswith('#'):
                elements.append({
                    "type": "title",
                    "content": text_s.lstrip('#').strip(),
                    "level": len(text_s) - len(text_s.lstrip('#')),
                    "source": "deepdoc_markdown",
                })
            else:
                elements.append({
                    "type": "paragraph",
                    "content": text_s,
                    "source": "deepdoc_markdown",
                })
    for tbl in tables:
        if tbl.strip():
            elements.append({
                "type": "table",
                "content": tbl.strip(),
                "source": "deepdoc_markdown_table",
            })
    return elements


def parse_html(file_path: Path) -> list:
    """使用 RAGFlowHtmlParser 解析 HTML"""
    parser = RAGFlowHtmlParser()
    chunks = parser(str(file_path), chunk_token_num=1024)
    elements = []
    for chunk in chunks:
        if chunk.strip():
            elements.append({
                "type": "paragraph",
                "content": chunk.strip(),
                "source": "deepdoc_html",
            })
    return elements


# ===================== 解析调度 =====================

def parse_single_file(file_path: Path, source_url: str = "") -> dict:
    """
    解析单个文件，返回完整结构化结果

    Args:
        file_path: 文件路径
        source_url: 文件来源 URL（可选）

    Returns:
        dict，包含 file_name, elements, total_elements 等字段
    """
    logger.info(f"[parse_single_file] 开始解析: {file_path.name}, 后缀: {file_path.suffix.lower()}, 大小: {file_path.stat().st_size if file_path.exists() else 'N/A'} bytes")
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        logger.error(f"[parse_single_file] 不支持的文件格式: {ext}")
        raise ValueError(f"不支持的文件格式: {ext}")

    t0 = time.time()
    logger.info(f"[parse_single_file] 选择解析器: {ext}")

    try:
        if ext == ".pdf":
            logger.info("[parse_single_file] 使用 pdfplumber 解析 PDF")
            elements, parser_name = parse_pdf(file_path)
        elif ext == ".docx":
            logger.info("[parse_single_file] 使用 RAGFlowDocxParser 解析 DOCX")
            elements = parse_docx(file_path)
            parser_name = "deepdoc_docx"
        elif ext == ".doc":
            logger.info("[parse_single_file] 使用 LibreOffice 转换后解析 DOC")
            elements = parse_doc(file_path)
            parser_name = "deepdoc_doc"
        elif ext in (".pptx", ".ppt"):
            logger.info("[parse_single_file] 使用 RAGFlowPptParser 解析 PPT")
            elements = parse_ppt(file_path)
            parser_name = "deepdoc_ppt"
        elif ext in (".xls", ".xlsx", ".csv"):
            logger.info("[parse_single_file] 使用 RAGFlowExcelParser 解析 Excel")
            elements = parse_excel(file_path)
            parser_name = "deepdoc_excel"
        elif ext == ".txt":
            logger.info("[parse_single_file] 使用 RAGFlowTxtParser 解析 TXT")
            elements = parse_txt(file_path)
            parser_name = "deepdoc_txt"
        elif ext == ".md":
            logger.info("[parse_single_file] 使用 RAGFlowMarkdownParser 解析 Markdown")
            elements = parse_markdown(file_path)
            parser_name = "deepdoc_markdown"
        elif ext in (".html", ".htm"):
            logger.info("[parse_single_file] 使用 RAGFlowHtmlParser 解析 HTML")
            elements = parse_html(file_path)
            parser_name = "deepdoc_html"
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
    except Exception as e:
        # 解析失败：将原文件复制到 error_parse 目录，并记录错误信息
        import traceback
        error_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        error_subdir = ERROR_PARSE_DIR / error_ts
        error_subdir.mkdir(parents=True, exist_ok=True)

        # 复制原文件
        dest_file = error_subdir / file_path.name
        if file_path.exists():
            shutil.copy2(str(file_path), str(dest_file))

        # 记录错误信息
        error_info = {
            "file_name": file_path.name,
            "file_path": str(file_path),
            "file_ext": ext,
            "file_size": file_path.stat().st_size if file_path.exists() else 0,
            "source_url": source_url,
            "error_time": datetime.now().isoformat(),
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }
        error_json = error_subdir / "error_info.json"
        with open(error_json, "w", encoding="utf-8") as f:
            json.dump(error_info, f, ensure_ascii=False, indent=2)

        logger.error(f"[parse_single_file] 解析失败: {file_path.name}, 错误: {type(e).__name__}: {e}, 已存档到: {error_subdir}")
        raise

    # ─── VLM 多模态 OCR 回退 ───────────────────────────────────────────────
    # 当常规解析器提取不到任何元素时（如图片型 PDF 无文字层、txt 编码异常等），
    # 自动回退到 VLM 多模态模型进行视觉识别
    if not elements and ext in SUPPORTED_EXTENSIONS:
        logger.info(f"[parse_single_file] 常规解析器提取到 0 元素，尝试 VLM 多模态 OCR 回退: {file_path.name}")
        try:
            from rag.llm_client import parse_file_with_vlm
            vlm_result = parse_file_with_vlm(str(file_path))
            vlm_elements_raw = vlm_result.get("elements", [])
            if vlm_elements_raw:
                # 将 VLM 元素格式转换为 deepdoc 元素格式
                # VLM: {type, content, page, level} → deepdoc: {type, content, page_number, source}
                elements = []
                for vlm_elem in vlm_elements_raw:
                    content = vlm_elem.get("content", "").strip()
                    if not content:
                        continue
                    elem_type = vlm_elem.get("type", "paragraph")
                    # VLM 的 type 映射到 deepdoc 的 type
                    if elem_type == "title":
                        deepdoc_type = "title"
                    elif elem_type == "table":
                        deepdoc_type = "table"
                    else:
                        deepdoc_type = "paragraph"
                    elements.append({
                        "type": deepdoc_type,
                        "content": content,
                        "page_number": vlm_elem.get("page", 1),
                        "source": "vlm_ocr",
                    })
                parser_name = "vlm_ocr_fallback"
                logger.info(f"[parse_single_file] VLM OCR 回退成功: {file_path.name}, "
                            f"元素数: {len(elements)}, 字符数: {sum(len(e.get('content', '')) for e in elements)}")
            else:
                logger.warning(f"[parse_single_file] VLM OCR 回退也未提取到内容: {file_path.name}")
        except Exception as vlm_err:
            logger.warning(f"[parse_single_file] VLM OCR 回退失败: {file_path.name} - {vlm_err}")

    duration_ms = (time.time() - t0) * 1000
    total_chars = sum(len(e.get("content", "")) for e in elements)

    result = {
        "file_name": file_path.name,
        "file_path": str(file_path),
        "source_url": source_url,
        "file_ext": ext,
        "file_size": file_path.stat().st_size,
        "parse_time": datetime.now().isoformat(),
        "parse_duration_ms": round(duration_ms, 1),
        "parser": parser_name,
        "total_elements": len(elements),
        "total_chars": total_chars,
        "elements": elements,
    }
    logger.info(f"[parse_single_file] 解析完成: {file_path.name}, 元素数: {len(elements)}, 字符数: {total_chars}, 耗时: {round(duration_ms, 1)}ms, 解析器: {parser_name}")
    return result


def save_parsed_result(result: dict, filename: str) -> str:
    """
    将解析结果保存到临时目录

    Args:
        result: parse_single_file 返回的结果 dict
        filename: 原始文件名

    Returns:
        保存的文件路径
    """
    logger.info(f"[save_parsed_result] 开始保存解析结果: {filename}, 元素数: {result.get('total_elements', 0)}")
    output_name = make_output_filename(filename)
    output_path = TEMP_PARSED_DIR / output_name
    logger.info(f"[save_parsed_result] 输出文件名: {output_name}, 路径: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"[save_parsed_result] 保存完成: {output_path}, 文件大小: {output_path.stat().st_size} bytes")
    return str(output_path)


def list_parsed_files() -> List[dict]:
    """列出临时目录中已解析的文件列表"""
    if not TEMP_PARSED_DIR.exists():
        return []
    files = []
    for f in sorted(TEMP_PARSED_DIR.iterdir()):
        if f.suffix == ".json" and not f.name.startswith("_"):
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            })
    return files
