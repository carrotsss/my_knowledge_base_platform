"""
mineru_batch_chunker.py - MinerU 解析 + 批量分块 一体化工具

流水线：
  1. 解析阶段：将 case/file/all 目录下的文档调用 MinerU 解析，
     输出 *_content_list_v2.json 到 case/gen/parsed/mineru/
  2. 分块阶段：读取解析结果，复用 doc_chunk_service 的 process_document
     流水线进行分块，输出到 case/gen/chunked/mineru/

分块流水线（process_document 8 步）：
  1. 读 content_list_v2.json（MinerU 解析的元素列表）
  2. 过滤页眉/页脚/页码（噪音元素）
  3. 元素标准化（MinerU 嵌套结构 → 扁平统一格式）
  4. 父块切分（按标题切分 + 合并到 1200 字符阈值）
  5. 每个父块调 LLM 生成摘要
  6. 细粒度切分（512 token + 尾块合并）
  7. 输出 father_chunk/ + fine_chunk/ + index.json

目录结构：
  输入（原始文档）: case/file/all/*.pdf|docx|pptx|xlsx
  解析输出:         case/gen/parsed/mineru/<文件名>/xxx_content_list_v2.json
  分块输出:         case/gen/chunked/mineru/<文件名>/father_chunk/ + fine_chunk/

用法：
  python mineru_batch_chunker.py                        # 解析 + 分块（全流程）
  python mineru_batch_chunker.py --skip-parse           # 跳过解析，只分块
  python mineru_batch_chunker.py --skip-chunk           # 只解析，不分块
  python mineru_batch_chunker.py --force                # 强制重新处理（忽略已存在输出）
"""

import json
import os
import sys
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ===================== 【路径配置】 =====================

# 项目根目录（自动检测）
_SCRIPT_DIR = Path(__file__).resolve().parent
_CATEGORY_CHUNK_DIR = _SCRIPT_DIR.parent
_RAG_DIR = _CATEGORY_CHUNK_DIR.parent
_PROJECT_ROOT = _RAG_DIR.parent

# doc_chunk_service 路径
_DOC_CHUNK_SERVICE_DIR = _RAG_DIR / "parse" / "mineru" / "doc_chunk_service"

# 默认路径
DEFAULT_RAW_DIR = str(_RAG_DIR / "case" / "file" / "all")           # 原始文档目录
DEFAULT_PARSED_DIR = str(_RAG_DIR / "case" / "gen" / "parsed" / "mineru")   # 解析输出目录
DEFAULT_OUTPUT_DIR = str(_RAG_DIR / "case" / "gen" / "chunked" / "mineru")  # 分块输出目录

# 支持的文档格式
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".doc", ".ppt", ".xls"}


def _setup_imports():
    """设置导入路径，使 doc_chunk_service 模块可用"""
    service_dir = str(_DOC_CHUNK_SERVICE_DIR)
    if service_dir not in sys.path:
        sys.path.insert(0, service_dir)
    # llm_client 在 rag/ 目录下
    rag_dir = str(_RAG_DIR)
    if rag_dir not in sys.path:
        sys.path.insert(0, rag_dir)
    # 切换工作目录到 doc_chunk_service，使日志文件相对路径正确
    os.chdir(service_dir)


def _scan_documents(raw_dir: str, parsed_dir: str, filename: str, force: bool) -> tuple:
    """
    检查单个文件是否需要解析，返回 (v2_json_path, needs_parse)

    Args:
        raw_dir: 原始文档目录
        parsed_dir: 解析输出目录
        filename: 文件名
        force: 是否强制重新解析

    Returns:
        (v2_json_path, needs_parse): v2 json 路径，是否需要解析
    """
    stem = Path(filename).stem
    parse_output_dir = os.path.join(parsed_dir, stem)
    v2_json_path = None

    # 查找已有的 v2 json
    if os.path.isdir(parse_output_dir):
        for f in os.listdir(parse_output_dir):
            if f.endswith("_content_list_v2.json"):
                v2_json_path = os.path.join(parse_output_dir, f)
                break

    if v2_json_path and os.path.exists(v2_json_path) and not force:
        return v2_json_path, False  # 已解析，跳过

    return v2_json_path, True  # 需要解析


def batch_parse(
    raw_dir: str = DEFAULT_RAW_DIR,
    parsed_dir: str = DEFAULT_PARSED_DIR,
    force: bool = False,
):
    """
    批量调用 MinerU 解析原始文档

    Args:
        raw_dir: 原始文档目录
        parsed_dir: 解析输出目录
        force: 是否强制重新解析
    """
    _setup_imports()
    from dependencies.mineru_client import call_mineru_parse

    os.makedirs(parsed_dir, exist_ok=True)

    # 扫描原始文档
    doc_files = [
        f for f in os.listdir(raw_dir)
        if os.path.isfile(os.path.join(raw_dir, f))
        and Path(f).suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not doc_files:
        logger.warning(f"原始文档目录为空: {raw_dir}")
        return

    logger.info("=" * 60)
    logger.info("MinerU 批量解析")
    logger.info("=" * 60)
    logger.info(f"  原始文档目录: {raw_dir}")
    logger.info(f"  解析输出目录: {parsed_dir}")
    logger.info(f"  文档数量: {len(doc_files)}")
    logger.info(f"  强制重解析: {force}")
    logger.info("=" * 60)

    total_files = 0
    skipped_files = 0
    failed_files = 0

    for idx, filename in enumerate(sorted(doc_files)):
        raw_path = os.path.join(raw_dir, filename)
        stem = Path(filename).stem
        parse_output_dir = os.path.join(parsed_dir, stem)

        # 检查是否已解析
        _, needs_parse = _scan_documents(raw_dir, parsed_dir, filename, force)
        if not needs_parse:
            logger.info(f"[{idx + 1}/{len(doc_files)}] 跳过（已解析）: {filename}")
            skipped_files += 1
            total_files += 1
            continue

        logger.info(f"\n[{idx + 1}/{len(doc_files)}] 解析: {filename}")

        try:
            os.makedirs(parse_output_dir, exist_ok=True)
            t0 = time.time()

            v2_path = call_mineru_parse(raw_path, parse_output_dir)

            elapsed = (time.time() - t0) * 1000
            logger.info(f"  -> 解析完成，耗时={elapsed:.0f}ms")
            logger.info(f"  -> v2 文件: {os.path.basename(v2_path)}")

            total_files += 1

        except Exception as e:
            logger.error(f"  解析失败: {e}")
            failed_files += 1
            continue

    logger.info("\n" + "=" * 60)
    logger.info("批量解析完成")
    logger.info(f"  成功: {total_files - skipped_files}/{len(doc_files)}")
    logger.info(f"  跳过: {skipped_files}/{len(doc_files)}")
    logger.info(f"  失败: {failed_files}/{len(doc_files)}")
    logger.info("=" * 60)


def batch_chunk(
    parsed_dir: str = DEFAULT_PARSED_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    force: bool = False,
):
    """
    批量处理 MinerU 解析结果（分块）

    Args:
        parsed_dir: 解析输出目录（MinerU 解析 JSON 文件所在目录）
        output_dir: 分块输出目录（分块结果保存目录）
        force: 是否强制重新处理（忽略已存在的输出）
    """
    _setup_imports()

    # 导入 doc_chunk_service 模块（必须在 _setup_imports 之后）
    from main import process_document

    os.makedirs(output_dir, exist_ok=True)

    # 扫描解析目录下的所有 *_content_list_v2.json 文件
    json_files = []

    # 先找顶层 JSON 文件
    for fname in os.listdir(parsed_dir):
        fpath = os.path.join(parsed_dir, fname)
        if fname.endswith("_content_list_v2.json") and os.path.isfile(fpath):
            json_files.append((fpath, fname, Path(fname).stem.replace("_content_list_v2", "")))

    # 再找子目录下的 JSON 文件
    for dname in sorted(os.listdir(parsed_dir)):
        dpath = os.path.join(parsed_dir, dname)
        if not os.path.isdir(dpath):
            continue
        for fname in os.listdir(dpath):
            fpath = os.path.join(dpath, fname)
            if fname.endswith("_content_list_v2.json") and os.path.isfile(fpath):
                json_files.append((fpath, fname, dname))

    if not json_files:
        logger.warning(f"解析目录无 _content_list_v2.json 文件: {parsed_dir}")
        logger.info("提示：请先运行解析阶段，或检查路径是否正确")
        return

    logger.info("=" * 60)
    logger.info("MinerU 批量分块")
    logger.info("=" * 60)
    logger.info(f"  解析目录: {parsed_dir}")
    logger.info(f"  分块输出目录: {output_dir}")
    logger.info(f"  文件数量: {len(json_files)}")
    logger.info(f"  强制重处理: {force}")
    logger.info("=" * 60)

    total_files = 0
    failed_files = 0
    skipped_files = 0
    all_stats = []

    for idx, (fpath, fname, source_name) in enumerate(json_files):
        # 每个源文件的输出子目录
        file_output_dir = os.path.join(output_dir, source_name)

        # 跳过已处理的文件（father_chunk 目录存在且有文件）
        if not force:
            father_dir = os.path.join(file_output_dir, "father_chunk")
            if os.path.isdir(father_dir) and os.listdir(father_dir):
                logger.info(f"[{idx + 1}/{len(json_files)}] 跳过（已存在输出）: {source_name}")
                skipped_files += 1
                total_files += 1
                continue

        logger.info(f"\n[{idx + 1}/{len(json_files)}] 处理: {source_name} ({fname})")

        try:
            os.makedirs(file_output_dir, exist_ok=True)
            t0 = time.time()

            stats = process_document(fpath, file_output_dir)

            elapsed = (time.time() - t0) * 1000
            logger.info(f"  -> 父块={stats['total_father_chunks']}  细块={stats['total_fine_chunks']}"
                        f"  耗时={elapsed:.0f}ms")

            total_files += 1
            all_stats.append({
                "source_name": source_name,
                "parse_json": fname,
                "father_chunks": stats["total_father_chunks"],
                "fine_chunks": stats["total_fine_chunks"],
                "filtered_elements": stats["filtered_elements"],
                "elapsed_ms": round(elapsed, 1),
            })

        except Exception as e:
            logger.error(f"  处理失败: {e}")
            failed_files += 1
            continue

    # 输出统计摘要
    summary_path = os.path.join(output_dir, "_chunk_summary.json")
    summary_data = {
        "parsed_dir": parsed_dir,
        "output_dir": output_dir,
        "total_files": total_files,
        "skipped_files": skipped_files,
        "failed_files": failed_files,
        "total_father_chunks": sum(s["father_chunks"] for s in all_stats),
        "total_fine_chunks": sum(s["fine_chunks"] for s in all_stats),
        "files": all_stats,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 60)
    logger.info("批量分块完成")
    logger.info(f"  成功: {total_files}/{len(json_files)}")
    logger.info(f"  跳过: {skipped_files}/{len(json_files)}")
    logger.info(f"  失败: {failed_files}/{len(json_files)}")
    if all_stats:
        logger.info(f"  总父块数: {summary_data['total_father_chunks']}")
        logger.info(f"  总细块数: {summary_data['total_fine_chunks']}")
    logger.info(f"  统计摘要: {summary_path}")
    logger.info("=" * 60)


def run_pipeline(
    raw_dir: str = DEFAULT_RAW_DIR,
    parsed_dir: str = DEFAULT_PARSED_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    force: bool = False,
    skip_parse: bool = False,
    skip_chunk: bool = False,
):
    """
    完整流水线：解析 → 分块

    Args:
        raw_dir: 原始文档目录
        parsed_dir: 解析输出目录
        output_dir: 分块输出目录
        force: 是否强制重新处理
        skip_parse: 跳过解析阶段
        skip_chunk: 跳过分块阶段
    """
    logger.info("=" * 60)
    logger.info("MinerU 解析 + 分块 流水线")
    logger.info("=" * 60)
    logger.info(f"  原始文档: {raw_dir}")
    logger.info(f"  解析输出: {parsed_dir}")
    logger.info(f"  分块输出: {output_dir}")
    logger.info(f"  跳过解析: {skip_parse}")
    logger.info(f"  跳过分块: {skip_chunk}")
    logger.info("=" * 60)

    # 阶段 1：解析
    if not skip_parse:
        logger.info("\n>>> 阶段 1/2：MinerU 解析")
        batch_parse(raw_dir=raw_dir, parsed_dir=parsed_dir, force=force)
    else:
        logger.info("\n>>> 跳过解析阶段")

    # 阶段 2：分块
    if not skip_chunk:
        logger.info("\n>>> 阶段 2/2：分块处理")
        batch_chunk(parsed_dir=parsed_dir, output_dir=output_dir, force=force)
    else:
        logger.info("\n>>> 跳过分块阶段")

    logger.info("\n" + "=" * 60)
    logger.info("流水线执行完成")
    logger.info("=" * 60)


# ===================== 【命令行入口】 =====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MinerU 解析 + 分块 一体化工具")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="原始文档目录")
    parser.add_argument("--parsed-dir", default=DEFAULT_PARSED_DIR, help="解析输出目录")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT_DIR, help="分块输出目录")
    parser.add_argument("--force", "-f", action="store_true", help="强制重新处理（忽略已存在输出）")
    parser.add_argument("--skip-parse", action="store_true", help="跳过解析阶段，只分块")
    parser.add_argument("--skip-chunk", action="store_true", help="跳过分块阶段，只解析")
    args = parser.parse_args()

    run_pipeline(
        raw_dir=args.raw_dir,
        parsed_dir=args.parsed_dir,
        output_dir=args.output,
        force=args.force,
        skip_parse=args.skip_parse,
        skip_chunk=args.skip_chunk,
    )
