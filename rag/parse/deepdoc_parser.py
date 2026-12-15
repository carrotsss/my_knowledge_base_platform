"""
doc_parser.py - 基于 deepdoc 的批量文档解析脚本

功能：
  使用 rag/parse/deepdoc 目录下的解析器解析 ground_truth 目录下所有文档，
  将解析结果保存为 JSON 文件到 gen/parsed/deepdoc 目录。

  与 deepdoc_parser.py 不同，本脚本利用已有的 common 和 rag.nlp 真实模块，
  仅通过 importlib 绕过 deepdoc/__init__.py（beartype）和 parser/__init__.py
  （pdf_parser 依赖 xgboost 等重型库），直接加载各轻量解析器。

支持格式：
  - PDF (.pdf) - 使用 pdfplumber 提取文本和表格
  - Word (.doc, .docx) - 使用 RAGFlowDocxParser
  - Excel (.xls, .xlsx, .csv) - 使用 RAGFlowExcelParser
  - PPT (.ppt, .pptx) - 使用 RAGFlowPptParser
  - 纯文本 (.txt, .md) - 使用 RAGFlowTxtParser / RAGFlowMarkdownParser
  - HTML (.html, .htm) - 使用 RAGFlowHtmlParser

用法：
  python deepdoc_parser.py
  python deepdoc_parser.py --input <源目录> --output <输出目录>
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
from pathlib import Path
from datetime import datetime
from io import BytesIO

# ===================== 路径配置 =====================
PARSE_DIR = Path(__file__).parent                      # rag/parse/
BASE_DIR = PARSE_DIR.parent                            # rag/
SRC_DIR = BASE_DIR / "case" / "file" / "ground_truth"
OUT_DIR = BASE_DIR / "case" / "gen" / "parsed" / "deepdoc"
DEEPDOC_DIR = PARSE_DIR / "deepdoc"

# ===================== 设置 Python 路径 =====================
# 将 rag/parse/ 加入 sys.path，使 common 和 rag 包可以被正常导入
_parse_dir_str = str(PARSE_DIR)
if _parse_dir_str not in sys.path:
    sys.path.insert(0, _parse_dir_str)

# ===================== 补充 rag.nlp.rag_tokenizer =====================
# rag/parse/rag/nlp/rag_tokenizer.py 内容为空（全部注释掉），
# 需要为其注入 tokenize/tag 等函数供 docx_parser 使用
from rag.nlp import rag_tokenizer as _rag_tokenizer_mod

if not hasattr(_rag_tokenizer_mod, 'tokenize'):
    class _RagTokenizerStub:
        """简化的分词器 stub，使用字符级别分割"""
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

# ===================== 注册 deepdoc 包（绕过 beartype） =====================
# deepdoc/__init__.py 会执行 beartype_this_package()，可能失败
# 我们手动注册 deepdoc 和 deepdoc.parser 为包模块，绕过 __init__.py

_deepdoc_pkg = types.ModuleType("deepdoc")
_deepdoc_pkg.__path__ = [str(DEEPDOC_DIR)]
sys.modules.setdefault("deepdoc", _deepdoc_pkg)

_deepdoc_parser_pkg = types.ModuleType("deepdoc.parser")
_deepdoc_parser_pkg.__path__ = [str(DEEPDOC_DIR / "parser")]
sys.modules.setdefault("deepdoc.parser", _deepdoc_parser_pkg)

# ===================== 通过 importlib 加载各解析器模块 =====================
_deepdoc_parser_dir = DEEPDOC_DIR / "parser"


def _load_module_from_file(name, filepath):
    """从文件路径加载模块（绕过包的 __init__.py）"""
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 先加载 utils（被 txt_parser 依赖）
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
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ===================== 加载 MinerUParser（PDF 优先解析器） =====================
# MinerUParser 继承自 RAGFlowPdfParser，但重写了 __init__ 不调用 super，
# 因此可以用 stub 基类避免加载 xgboost/sklearn 等重型依赖
try:
    class _StubRAGFlowPdfParser:
        """Stub base class for MinerUParser (avoids xgboost/torch/OCR deps)"""
        pass

    # 注册 stub 供 mineru_parser.py 继承
    _pdf_parser_stub_mod = types.ModuleType("deepdoc.parser.pdf_parser")
    _pdf_parser_stub_mod.RAGFlowPdfParser = _StubRAGFlowPdfParser
    sys.modules.setdefault("deepdoc.parser.pdf_parser", _pdf_parser_stub_mod)

    _mineru_mod = _load_module_from_file("deepdoc.parser.mineru_parser", str(_deepdoc_parser_dir / "mineru_parser.py"))
    MinerUParser = _mineru_mod.MinerUParser
    MINERU_AVAILABLE = True
    logger.info("MinerUParser 加载成功")
except Exception as e:
    MINERU_AVAILABLE = False
    MinerUParser = None
    logger.warning(f"MinerUParser 加载失败，将使用 pdfplumber 作为 PDF 解析器: {e}")

# ===================== 文件类型映射 =====================
SUPPORTED_EXTENSIONS = {
    ".pdf", ".doc", ".docx",
    ".ppt", ".pptx",
    ".xls", ".xlsx", ".csv",
    ".txt", ".md",
    ".html", ".htm",
}


# ===================== 工具函数 =====================

def make_output_filename(src_path: Path) -> str:
    """生成输出文件名：deepdoc_{原文件名}_{后缀}_{8位hash}.json"""
    stem = src_path.stem
    ext = src_path.suffix.lower().lstrip('.')  # 去掉点号，如 pdf/xlsx/docx
    hash_str = hashlib.md5(str(src_path).encode()).hexdigest()[:8]
    safe_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)
    return f"deepdoc_{safe_stem}_{ext}_{hash_str}.json"


def convert_with_libreoffice(src_path: Path, target_format: str) -> Path:
    """使用 LibreOffice 将文件转换为目标格式"""
    import subprocess
    import tempfile

    tmp_dir = Path(tempfile.mkdtemp())
    result = subprocess.run(
        ["soffice", "--headless", "--convert-to", target_format, "--outdir", str(tmp_dir), str(src_path)],
        capture_output=True, text=True, timeout=120
    )
    converted = tmp_dir / (src_path.stem + "." + target_format)
    if converted.exists():
        return converted
    raise RuntimeError(f"LibreOffice 转换失败: {result.stderr}")


def convert_doc_to_docx(doc_path: Path) -> Path:
    """将 .doc 文件通过 LibreOffice 转换为 .docx"""
    return convert_with_libreoffice(doc_path, "docx")


# ===================== PDF 解析（MinerU 优先，pdfplumber 回退） =====================

def _get_mineru_api_url() -> str:
    """从环境变量获取 MinerU API 地址"""
    return os.environ.get("MINERU_APISERVER", "").strip()


def _get_mineru_server_url() -> str:
    """从环境变量获取 MinerU Server URL"""
    return os.environ.get("MINERU_SERVER_URL", "").strip()


def parse_pdf_with_mineru(file_path: Path) -> tuple:
    """使用 MinerU 解析 PDF，返回 (elements, parser_name)
    
    MinerU 通过远程 API 调用，能识别：
    - text（文本/标题）、table（表格）、image（图片描述）、
    - equation（公式）、code（代码）、list（列表）等类型
    """
    api_url = _get_mineru_api_url()
    server_url = _get_mineru_server_url()
    
    parser = MinerUParser(mineru_api=api_url, mineru_server_url=server_url)
    
    # 检查 MinerU 是否可用
    ok, reason = parser.check_installation(
        backend=os.environ.get("MINERU_BACKEND", "pipeline"),
        server_url=server_url or None,
    )
    if not ok:
        raise RuntimeError(f"MinerU 不可用: {reason}")
    
    binary = file_path.read_bytes()
    sections, tables = parser.parse_pdf(
        filepath=str(file_path),
        binary=binary,
        backend=os.environ.get("MINERU_BACKEND", "pipeline"),
        server_url=server_url or None,
    )
    
    elements = []
    
    # 处理 sections（文本/表格/图片等）
    for item in sections:
        if isinstance(item, tuple) and len(item) >= 1:
            text = item[0] if isinstance(item[0], str) else str(item[0])
            # 尝试从 item 中获取类型信息
            elem_type = "paragraph"
            if len(item) >= 2 and isinstance(item[1], str):
                raw_type = item[1].lower()
                if raw_type in ("title", "heading"):
                    elem_type = "title"
                elif raw_type == "table":
                    elem_type = "table"
                elif raw_type == "image":
                    elem_type = "image"
                elif raw_type == "equation":
                    elem_type = "equation"
                elif raw_type == "code":
                    elem_type = "code"
                elif raw_type == "list":
                    elem_type = "list"
            
            if text.strip():
                elements.append({
                    "type": elem_type,
                    "content": text.strip(),
                    "source": "mineru",
                })
    
    # 处理独立表格
    for tbl in tables:
        if isinstance(tbl, (list, tuple)):
            table_text = "\n".join(str(row) for row in tbl if row)
        else:
            table_text = str(tbl)
        if table_text.strip():
            elements.append({
                "type": "table",
                "content": table_text.strip(),
                "source": "mineru_table",
            })
    
    return elements, "mineru"


def parse_pdf_with_pdfplumber(file_path: Path) -> tuple:
    """使用 pdfplumber 解析 PDF（回退方案），返回 (elements, parser_name)"""
    import pdfplumber

    elements = []
    with pdfplumber.open(str(file_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            # 提取文本
            text = page.extract_text()
            if text and text.strip():
                elements.append({
                    "type": "paragraph",
                    "content": text.strip(),
                    "page_number": page_num,
                    "source": "pdfplumber_text",
                })

            # 提取表格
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


# ===================== 各格式解析函数 =====================

def parse_ppt(file_path: Path) -> list:
    """使用 RAGFlowPptParser 解析 PPT/PPTX"""
    parser = RAGFlowPptParser()
    try:
        txts = parser(str(file_path), from_page=0, to_page=999999)
    except Exception:
        # .ppt 旧格式不支持，尝试通过 LibreOffice 转换为 .pptx
        if file_path.suffix.lower() == ".ppt":
            logger.info(f"  .ppt 格式不支持，尝试 LibreOffice 转换为 .pptx")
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
            # 检测 PPT 中的标题行（全大写/短文本/以数字序号开头等特征）
            lines = page_text.strip().split('\n')
            for line in lines:
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                # PPT 标题特征：较短且无标点结尾，或全为中文标题样式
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


def parse_ppt_legacy(file_path: Path) -> list:
    """解析旧版 .ppt 文件（先转换为 .pptx 再解析）"""
    return parse_ppt(file_path)


def parse_docx(file_path: Path) -> list:
    """使用 RAGFlowDocxParser 解析 DOCX"""
    parser = RAGFlowDocxParser()
    secs, tbls = parser(str(file_path))
    elements = []

    # 段落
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

    # 表格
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
    """解析 .doc 文件（先转换为 .docx 再用 deepdoc 解析）"""
    try:
        docx_path = convert_doc_to_docx(file_path)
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

    # Excel 解析结果整体视为一个表格，所有行合并为 table 类型
    if rows:
        table_lines = [row.strip() for row in rows if row.strip()]
        if table_lines:
            elements.append({
                "type": "table",
                "content": "\n".join(table_lines),
                "source": "deepdoc_excel",
                "row_count": len(table_lines),
            })

    # 如果没有解析到内容，尝试 markdown 格式
    if not elements:
        try:
            md_text = parser.markdown(binary)
            if md_text and md_text.strip():
                elements.append({
                    "type": "table",
                    "content": md_text.strip(),
                    "source": "deepdoc_excel_markdown",
                })
        except Exception as e:
            logger.debug(f"  Excel markdown 格式失败: {e}")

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
    parser = RAGFlowMarkdownParser(chunk_token_num=512)
    text = file_path.read_text(encoding="utf-8", errors="ignore")

    remainder, tables = parser.extract_tables_and_remainder(text)

    elements = []

    # 使用 MarkdownElementExtractor 提取结构化元素
    extractor = MarkdownElementExtractor(remainder)
    sections = extractor.extract_elements()

    for section in sections:
        if isinstance(section, str) and section.strip():
            text = section.strip()
            # 检测 Markdown 标题（以 # 开头）
            if text.startswith('#'):
                elements.append({
                    "type": "title",
                    "content": text.lstrip('#').strip(),
                    "level": len(text) - len(text.lstrip('#')),
                    "source": "deepdoc_markdown",
                })
            else:
                elements.append({
                    "type": "paragraph",
                    "content": text,
                    "source": "deepdoc_markdown",
                })

    # 添加表格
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


def parse_pdf(file_path: Path) -> tuple:
    """解析 PDF：优先 MinerU（需配置 MINERU_APISERVER 环境变量），回退到 pdfplumber
    
    Returns:
        (elements, parser_name) 元组
    """
    # 尝试 MinerU
    if MINERU_AVAILABLE and _get_mineru_api_url():
        try:
            logger.info("  尝试 MinerU 解析 PDF...")
            elements, parser_name = parse_pdf_with_mineru(file_path)
            logger.info(f"  MinerU 解析成功: {len(elements)} 元素")
            return elements, parser_name
        except Exception as e:
            logger.warning(f"  MinerU 解析失败 ({e})，回退到 pdfplumber")
    
    # 回退到 pdfplumber
    elements, parser_name = parse_pdf_with_pdfplumber(file_path)
    return elements, parser_name


# ===================== 分发解析 =====================

PARSER_MAP = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".doc": parse_doc,
    ".ppt": parse_ppt_legacy,
    ".pptx": parse_ppt,
    ".xls": parse_excel,
    ".xlsx": parse_excel,
    ".csv": parse_excel,
    ".txt": parse_txt,
    ".md": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
}

# 各格式对应的 parser 名称（用于结果记录）
PARSER_NAME_MAP = {
    ".pdf": "deepdoc+pdfplumber",   # 实际可能是 mineru 或 pdfplumber，运行时确定
    ".docx": "deepdoc_docx",
    ".doc": "deepdoc_doc(LibreOffice)",
    ".ppt": "deepdoc_ppt(LibreOffice)",
    ".pptx": "deepdoc_ppt",
    ".xls": "deepdoc_excel",
    ".xlsx": "deepdoc_excel",
    ".csv": "deepdoc_excel",
    ".txt": "deepdoc_txt",
    ".md": "deepdoc_markdown",
    ".html": "deepdoc_html",
    ".htm": "deepdoc_html",
}


def parse_single_file(file_path: Path) -> dict:
    """解析单个文件，返回完整结构化结果"""
    ext = file_path.suffix.lower()
    parser_func = PARSER_MAP.get(ext)
    if not parser_func:
        raise ValueError(f"不支持的文件格式: {ext}")

    t0 = time.time()
    result_data = parser_func(file_path)
    duration_ms = (time.time() - t0) * 1000

    # PDF 返回 (elements, parser_name)，其他格式返回 list
    if isinstance(result_data, tuple):
        elements, actual_parser = result_data
    else:
        elements = result_data
        actual_parser = PARSER_NAME_MAP.get(ext, "deepdoc")

    total_chars = sum(len(e.get("content", "")) for e in elements)

    result = {
        "file_name": file_path.name,
        "file_path": str(file_path),
        "file_ext": ext,
        "file_size": file_path.stat().st_size,
        "parse_time": datetime.now().isoformat(),
        "parse_duration_ms": round(duration_ms, 1),
        "parser": actual_parser,
        "total_elements": len(elements),
        "total_chars": total_chars,
        "elements": elements,
    }
    return result


# ===================== 主函数 =====================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 收集所有文件
    files = sorted([
        f for f in SRC_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    logger.info("=" * 60)
    logger.info("deepdoc 批量文档解析 (doc_parser)")
    logger.info("=" * 60)
    logger.info(f"  源目录: {SRC_DIR}")
    logger.info(f"  输出目录: {OUT_DIR}")
    logger.info(f"  文件数量: {len(files)}")
    logger.info("=" * 60)

    success = 0
    failed = 0
    total_elements = 0
    total_chars = 0
    failed_files = []
    summary = []

    for idx, file_path in enumerate(files, 1):
        logger.info(f"\n[{idx}/{len(files)}] 解析: {file_path.name}")

        try:
            result = parse_single_file(file_path)
            output_name = make_output_filename(file_path)
            output_path = OUT_DIR / output_name

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            logger.info(f"  -> 已保存: {output_name} ({result['total_elements']} 元素, {result['total_chars']} 字符)")
            logger.info(f"  OK: {result['total_elements']} 元素, {result['total_chars']} 字符, 耗时 {result['parse_duration_ms']}ms")

            success += 1
            total_elements += result["total_elements"]
            total_chars += result["total_chars"]
            summary.append({
                "file": file_path.name,
                "status": "ok",
                "output": output_name,
                "elements": result["total_elements"],
                "chars": result["total_chars"],
                "duration_ms": result["parse_duration_ms"],
            })

        except Exception as e:
            failed += 1
            failed_files.append((file_path.name, str(e)))
            logger.error(f"  FAIL: {e}")
            summary.append({
                "file": file_path.name,
                "status": "fail",
                "error": str(e),
            })

    # 保存执行摘要
    summary_data = {
        "parser": "deepdoc",
        "timestamp": datetime.now().isoformat(),
        "source_dir": str(SRC_DIR),
        "output_dir": str(OUT_DIR),
        "total_files": len(files),
        "success": success,
        "failed": failed,
        "total_elements": total_elements,
        "total_chars": total_chars,
        "failed_files": [{"file": f, "error": e} for f, e in failed_files],
        "files": summary,
    }
    summary_path = OUT_DIR / "_parse_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("批量解析完成")
    logger.info("=" * 60)
    logger.info(f"  成功: {success}/{len(files)}")
    logger.info(f"  失败: {failed}/{len(files)}")
    logger.info(f"  总元素数: {total_elements}")
    logger.info(f"  总字符数: {total_chars}")

    if failed_files:
        logger.info(f"\n失败文件列表:")
        for fname, err in failed_files:
            logger.info(f"  - {fname}: {err}")

    logger.info(f"\n执行摘要已保存: {summary_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="deepdoc 批量文档解析")
    parser.add_argument("--input", "-i", default=None, help="源文件目录（默认: rag/case/file/ground_truth）")
    parser.add_argument("--output", "-o", default=None, help="输出目录（默认: rag/case/gen/parsed/deepdoc）")
    args = parser.parse_args()
    
    if args.input:
        SRC_DIR = Path(args.input).resolve()
    if args.output:
        OUT_DIR = Path(args.output).resolve()
    
    main()
