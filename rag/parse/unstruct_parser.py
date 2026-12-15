"""
unstruct_parser.py - 基于 unstructured 的批量文档解析脚本

功能：
  读取 ground_truth 目录下所有文档，使用 unstructured 解析为结构化元素，
  将完整解析结果保存为 JSON 文件到 unstruct_truth 目录。

支持格式：
  - PDF (.pdf)
  - Word (.doc, .docx)
  - Excel (.xls, .xlsx, .csv)
  - PPT (.ppt, .pptx)
  - 纯文本 (.txt, .md)
  - HTML (.html, .htm)
  - 图片 (.jpg, .png, .tif, .tiff)

用法：
  python unstruct_parser.py                  # 解析所有文件
  python unstruct_parser.py --strategy fast  # 强制 fast 策略
  python unstruct_parser.py --dry-run        # 仅列出待解析文件
"""

import os
import sys
import json
import time
import hashlib
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Windows DLL 兼容性修复：预加载 onnxruntime
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass

# 中国网络环境：使用 HuggingFace 镜像下载模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ===================== 路径配置 =====================
BASE_DIR = Path(__file__).parent.parent          # rag/
SRC_DIR = BASE_DIR / "case" / "file" / "ground_truth"
OUT_DIR = BASE_DIR / "case" / "gen" / "parsed" / "unstruct_truth"

# ===================== 文件类型与策略 =====================
SUPPORTED_EXTENSIONS = {
    ".pdf", ".doc", ".docx",
    ".ppt", ".pptx",
    ".xls", ".xlsx", ".csv",
    ".txt", ".md",
    ".html", ".htm",
    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
}

# 各文件类型推荐策略
FILE_TYPE_STRATEGY = {
    ".pdf": "hi_res",
    ".doc": "fast",
    ".docx": "fast",
    ".ppt": "fast",
    ".pptx": "fast",
    ".xls": "fast",
    ".xlsx": "fast",
    ".csv": "fast",
    ".txt": "fast",
    ".md": "fast",
    ".html": "fast",
    ".htm": "fast",
    ".jpg": "hi_res",
    ".jpeg": "hi_res",
    ".png": "hi_res",
    ".tif": "hi_res",
    ".tiff": "hi_res",
}

# 元素类型标准化映射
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
    "Footer": "page_footer",
    "UncategorizedText": "paragraph",
}


# ===================== 工具函数 =====================

def make_output_filename(src_path: Path) -> str:
    """
    生成输出文件名：unstruct_{原文件名}_{8位hash}.json
    """
    stem = src_path.stem
    ext = src_path.suffix.lower()
    # 用文件路径生成稳定的短 hash
    hash_str = hashlib.md5(str(src_path).encode()).hexdigest()[:8]
    # 清理文件名中的非法字符
    safe_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)
    return f"unstruct_{safe_stem}_{hash_str}.json"


def extract_metadata(elem) -> dict:
    """从 unstructured 元素中提取可 JSON 序列化的元数据"""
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


def make_json_safe(value):
    """递归确保值可 JSON 序列化"""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items() if v is not None}
    return str(value)


# ===================== 核心解析函数 =====================

def parse_single_file(file_path: Path, strategy: str = "auto") -> dict:
    """
    使用 unstructured 解析单个文件，返回完整结构化结果

    Returns:
        {
            "file_name": "原始文件名",
            "file_path": "原始文件路径",
            "file_ext": ".pdf",
            "file_size": 文件大小(bytes),
            "parse_time": "解析时间 ISO 格式",
            "parse_duration_ms": 解析耗时(毫秒),
            "strategy": "使用的策略",
            "total_elements": 元素总数,
            "elements": [
                {
                    "index": 0,
                    "type": "title",
                    "raw_type": "Title",
                    "content": "文本内容",
                    "metadata": {...}
                },
                ...
            ],
            "plain_text": "全文纯文本",
            "plain_text_length": 纯文本长度,
        }
    """
    ext = file_path.suffix.lower()
    file_stat = file_path.stat()

    # 确定策略
    if strategy == "auto":
        actual_strategy = FILE_TYPE_STRATEGY.get(ext, "fast")
    else:
        actual_strategy = strategy

    # 构建 partition 参数
    partition_kwargs = {
        "filename": str(file_path),
        "strategy": actual_strategy,
        "languages": ["chi_sim", "eng"],
    }

    # hi_res 模式额外参数
    if actual_strategy == "hi_res":
        partition_kwargs["infer_table_structure"] = True

    # 执行解析（hi_res 失败时自动降级到 fast）
    from unstructured.partition.auto import partition

    t0 = time.time()
    try:
        elements = partition(**partition_kwargs)
    except Exception as e:
        if actual_strategy == "hi_res":
            logger.warning(f"  hi_res 策略失败 ({e})，降级到 fast 策略")
            actual_strategy = "fast"
            partition_kwargs["strategy"] = "fast"
            partition_kwargs.pop("infer_table_structure", None)
            t0 = time.time()
            elements = partition(**partition_kwargs)
        else:
            raise
    t1 = time.time()
    duration_ms = round((t1 - t0) * 1000, 1)

    # 转换为结构化字典
    parsed_elements = []
    plain_text_parts = []

    for idx, elem in enumerate(elements):
        raw_type = type(elem).__name__
        std_type = ELEMENT_TYPE_MAP.get(raw_type, "paragraph")
        text = str(elem)
        metadata = extract_metadata(elem)

        # 表格类型特殊处理：保留 HTML 表示
        if raw_type == "Table":
            meta_obj = getattr(elem, "metadata", None)
            if meta_obj and hasattr(meta_obj, "text_as_html") and meta_obj.text_as_html:
                metadata["text_as_html"] = meta_obj.text_as_html

        parsed_elements.append({
            "index": idx,
            "type": std_type,
            "raw_type": raw_type,
            "content": text,
            "metadata": {k: make_json_safe(v) for k, v in metadata.items() if v is not None},
        })

        if text.strip():
            plain_text_parts.append(text)

    plain_text = "\n".join(plain_text_parts)

    result = {
        "file_name": file_path.name,
        "file_path": str(file_path),
        "file_ext": ext,
        "file_size": file_stat.st_size,
        "parse_time": datetime.now().isoformat(),
        "parse_duration_ms": duration_ms,
        "strategy": actual_strategy,
        "total_elements": len(parsed_elements),
        "elements": parsed_elements,
        "plain_text": plain_text,
        "plain_text_length": len(plain_text),
    }

    return result


def save_result(result: dict, output_path: Path):
    """保存解析结果为 JSON 文件，确保内容完整"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"  -> 已保存: {output_path.name} ({result['total_elements']} 元素, "
                f"{result['plain_text_length']} 字符)")


# ===================== 批量处理 =====================

def collect_files(src_dir: Path) -> list:
    """收集目录下所有支持的文件"""
    files = []
    for f in sorted(src_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(f)
    return files


def batch_parse(src_dir: Path, out_dir: Path, strategy: str = "auto", dry_run: bool = False):
    """批量解析所有文件"""
    files = collect_files(src_dir)
    logger.info(f"源目录: {src_dir}")
    logger.info(f"输出目录: {out_dir}")
    logger.info(f"发现 {len(files)} 个待解析文件")

    if dry_run:
        logger.info("--- DRY RUN 模式，仅列出文件 ---")
        for i, f in enumerate(files, 1):
            s = FILE_TYPE_STRATEGY.get(f.suffix.lower(), "fast") if strategy == "auto" else strategy
            logger.info(f"  [{i:2d}] {f.name}  (策略: {s})")
        return

    # 按文件类型分组统计
    ext_counts = {}
    for f in files:
        ext = f.suffix.lower()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    logger.info(f"文件类型分布: {ext_counts}")

    success = 0
    failed = 0
    failed_files = []
    total_elements = 0
    total_chars = 0

    for i, file_path in enumerate(files, 1):
        logger.info(f"\n[{i}/{len(files)}] 解析: {file_path.name}")

        try:
            result = parse_single_file(file_path, strategy)
            out_filename = make_output_filename(file_path)
            out_path = out_dir / out_filename
            save_result(result, out_path)

            success += 1
            total_elements += result["total_elements"]
            total_chars += result["plain_text_length"]
            logger.info(f"  OK: {result['total_elements']} 元素, "
                        f"{result['plain_text_length']} 字符, "
                        f"耗时 {result['parse_duration_ms']}ms")

        except UnicodeDecodeError as e:
            failed += 1
            failed_files.append((file_path.name, f"编码错误: {e}"))
            logger.error(f"  FAIL (编码错误): {e}")
        except Exception as e:
            failed += 1
            failed_files.append((file_path.name, str(e)))
            logger.error(f"  FAIL: {e}")

    # 汇总报告
    logger.info("\n" + "=" * 60)
    logger.info("批量解析完成")
    logger.info("=" * 60)
    logger.info(f"  成功: {success}/{len(files)}")
    logger.info(f"  失败: {failed}/{len(files)}")
    logger.info(f"  总元素数: {total_elements}")
    logger.info(f"  总字符数: {total_chars}")

    if failed_files:
        logger.info(f"\n失败文件列表:")
        for name, err in failed_files:
            logger.info(f"  - {name}: {err}")

    # 保存执行摘要
    summary = {
        "run_time": datetime.now().isoformat(),
        "source_dir": str(src_dir),
        "output_dir": str(out_dir),
        "strategy": strategy,
        "total_files": len(files),
        "success": success,
        "failed": failed,
        "failed_files": [{"name": n, "error": e} for n, e in failed_files],
        "total_elements": total_elements,
        "total_chars": total_chars,
        "file_type_distribution": ext_counts,
    }
    summary_path = out_dir / "_parse_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"\n执行摘要已保存: {summary_path}")


# ===================== 入口 =====================

def main():
    parser = argparse.ArgumentParser(description="unstructured 批量文档解析")
    parser.add_argument("--src", type=str, default=str(SRC_DIR),
                        help="源文件目录")
    parser.add_argument("--out", type=str, default=str(OUT_DIR),
                        help="输出目录")
    parser.add_argument("--strategy", type=str, default="auto",
                        choices=["auto", "fast", "hi_res"],
                        help="解析策略 (默认 auto)")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅列出待解析文件，不执行解析")
    args = parser.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)

    if not src_dir.is_dir():
        logger.error(f"源目录不存在: {src_dir}")
        sys.exit(1)

    batch_parse(src_dir, out_dir, strategy=args.strategy, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
