"""
api_semantic_chunker.py - 基于 deepdoc_semantic_chunker 的 API 解析结果分块工具

功能：
  读取 api_parser_service 输出的解析结果 JSON（位于 rag/parse/temp/parsed/），
  使用 deepdoc_semantic_chunker 的语义分块算法进行分块，
  将分块结果保存到 rag/category_chunk/temp/chunked/ 目录。

输入格式（api_parser_service 输出的 JSON）：
  {
    "file_name": "xxx.pdf",
    "source_url": "http://...",
    "elements": [
      {"type": "paragraph", "content": "..."},
      {"type": "table", "content": "..."},
      ...
    ]
  }

输出格式（每个源文件对应一个 JSON）：
  {
    "source_file": "xxx.pdf",
    "source_url": "http://...",
    "total_chunks": 5,
    "chunks": [
      {
        "index": 0,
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
  # 处理所有已解析文件
  python api_semantic_chunker.py

  # 处理指定文件
  python api_semantic_chunker.py --file "parsed_xxx_pdf_abc12345.json"

  # 指定输入输出目录
  python api_semantic_chunker.py --input <目录路径> --output <目录路径>

  # 指定最大 token 数
  python api_semantic_chunker.py --max-tokens 512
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

# ★ 不再调用 basicConfig(force=True)，避免覆盖主应用的日志配置
# 日志由 main.py 的 _setup_app_logging() 统一配置
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ===================== 【路径配置】 =====================

_SCRIPT_DIR = Path(__file__).resolve().parent               # rag/category_chunk/deepdoc/
_CATEGORY_CHUNK_DIR = _SCRIPT_DIR.parent                    # rag/category_chunk/
_RAG_DIR = _CATEGORY_CHUNK_DIR.parent                       # rag/
_PARSE_DIR = _RAG_DIR / "parse"

# 输入目录：api_parser_service 的解析结果
DEFAULT_INPUT_DIR = str(_PARSE_DIR / "temp" / "parsed")

# 输出目录：分块结果
DEFAULT_OUTPUT_DIR = str(_CATEGORY_CHUNK_DIR / "temp" / "chunked")

# ===================== 【导入 deepdoc_semantic_chunker 的核心函数】 =====================

# 将 category_chunk 目录和 rag 目录加入 path 以便导入
_DEEPDOC_CHUNKER_DIR = _SCRIPT_DIR / "deepdoc"
sys.path.insert(0, str(_CATEGORY_CHUNK_DIR))
sys.path.insert(0, str(_RAG_DIR))

# 导入核心分块函数
from deepdoc.deepdoc_semantic_chunker import (
    semantic_chunk_deepdoc,
    count_tokens,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TARGET_CHARS,
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHUNK_CHARS,
    HARD_MAX_CHUNK_CHARS,
)

# ===================== 【单文件分块】 =====================

def chunk_single_parsed_file(
    input_path: str,
    output_dir: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    file_id: str = "",
) -> Dict[str, Any]:
    """
    对单个解析结果文件进行语义分块

    Args:
        input_path: 解析结果 JSON 文件路径
        output_dir: 输出目录
        max_tokens: 最大 token 数
        file_id: 文件ID，用于向量库关联

    Returns:
        分块统计信息 dict
    """
    fname = os.path.basename(input_path)
    logger.info(f"[chunk_single] 开始处理: {fname}, 输入路径: {input_path}")

    # ── 步骤1: 读取 JSON ──
    t_read0 = time.time()
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"[chunk_single] JSON 读取完成: {fname}, 耗时: {(time.time()-t_read0)*1000:.1f}ms")

    # ── 步骤2: 解析元素 ──
    if isinstance(data, list):
        elements = data
        source_name = fname
        source_url = ""
        logger.info(f"[chunk_single] 数据格式: list, 元素数: {len(elements)}")
    elif isinstance(data, dict):
        elements = data.get("elements", [])
        source_name = data.get("file_name", fname)
        source_url = data.get("source_url", "")
        logger.info(f"[chunk_single] 数据格式: dict, 元素数: {len(elements)}, 源文件: {source_name}, URL: {source_url}")
    else:
        raise ValueError(f"未知格式: {fname}")

    if not elements:
        raise ValueError(f"无有效元素: {fname}")

    # 统计元素类型分布
    type_dist = {}
    for el in elements:
        t = el.get("type", "unknown")
        type_dist[t] = type_dist.get(t, 0) + 1
    logger.info(f"[chunk_single] 元素类型分布: {type_dist}")

    # ── 步骤3: 语义分块 ──
    logger.info(f"[chunk_single] 开始语义分块: {source_name}, max_tokens={max_tokens}")
    t0 = time.time()
    chunks = semantic_chunk_deepdoc(
        elements,
        filename=source_name,
        max_tokens=max_tokens,
        summarize=True,       # 启用 LLM 摘要生成
        generate_qa=True,     # 启用 QA 对生成
    )
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[chunk_single] 语义分块完成: {len(chunks)} 块, 耗时: {elapsed:.1f}ms")

    # ── 步骤4: 补充 token_count ──
    for c in chunks:
        c["token_count"] = count_tokens(c["content"])

    # 统计
    total_chars = sum(c["char_count"] for c in chunks)
    total_toks = sum(c["token_count"] for c in chunks)
    over_limit = sum(1 for c in chunks if c["token_count"] > max_tokens)

    logger.info(f"[chunk_single] 分块统计: {len(elements)} 元素 → {len(chunks)} 语义块"
                f"  总字符={total_chars}  总token≈{total_toks}"
                f"  超限={over_limit}  耗时={elapsed:.0f}ms")

    # ── 步骤5: 组装输出 ──
    output_data = {
        "source_file": source_name,
        "source_url": source_url,
        "file_id": file_id,
        "parse_json": fname,
        "total_chunks": len(chunks),
        "max_tokens_limit": max_tokens,
        "total_chars": total_chars,
        "total_tokens": total_toks,
        "chunks": chunks,
    }

    # 输出文件名
    name_stem = Path(source_name).stem
    name_ext = Path(source_name).suffix.lstrip('.')
    name_hash = hashlib.md5(fname.encode()).hexdigest()[:8]
    out_fname = f"chunked_{name_stem}_{name_ext}_{name_hash}.json"
    out_path = os.path.join(output_dir, out_fname)

    # ── 步骤6: 保存文件 ──
    t_save0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    save_elapsed = (time.time() - t_save0) * 1000

    file_size = os.path.getsize(out_path)
    logger.info(f"[chunk_single] 已保存: {out_fname}, 大小: {file_size} bytes, 耗时: {save_elapsed:.1f}ms")

    result = {
        "source_file": source_name,
        "parse_json": fname,
        "output_file": out_fname,
        "output_path": out_path,
        "elements": len(elements),
        "chunks": len(chunks),
        "total_chars": total_chars,
        "total_tokens": total_toks,
        "over_limit": over_limit,
        "elapsed_ms": round(elapsed, 1),
    }
    logger.info(f"[chunk_single] 处理完成: {source_name} → {result['chunks']} 块")
    return result


# ===================== 【快速切块（无 LLM，无相似度计算）】 =====================

def simple_chunk_single_parsed_file(
    input_path: str,
    output_dir: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    file_id: str = "",
) -> Dict[str, Any]:
    """
    快速切块：按标题边界分组，不调 LLM，不做语义相似度计算。
    适用于上传文件实时处理场景，速度极快（毫秒级）。

    策略：
      1. 按 title 元素切分边界
      2. 每个标题组内的段落/表格/图片拼接为一个 chunk
      3. 超长 chunk 按句子/标点强制切分
      4. 摘要 = 内容前 200 字符（截取到句末）
      5. qa_pairs = 空（不生成）

    Args:
        input_path: 解析结果 JSON 文件路径
        output_dir: 输出目录
        max_chars: 单个 chunk 最大字符数（默认 1536，最终受 HARD_MAX_CHUNK_CHARS=1024 硬限制）
        file_id: 文件ID

    Returns:
        分块统计信息 dict
    """
    import re as _re

    fname = os.path.basename(input_path)
    t0 = time.time()

    # 1. 读取 JSON
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        elements = data
        source_name = fname
        source_url = ""
    elif isinstance(data, dict):
        elements = data.get("elements", [])
        source_name = data.get("file_name", fname)
        source_url = data.get("source_url", "")
    else:
        raise ValueError(f"未知格式: {fname}")

    if not elements:
        raise ValueError(f"无有效元素: {fname}")

    # 2. 过滤无效元素
    SKIP_TYPES = {"page_number"}
    filtered = [e for e in elements
                if e.get("type") not in SKIP_TYPES
                and e.get("content", "").strip()]

    # 3. 按标题边界分组
    TITLE_PATTERNS = [
        _re.compile(r'^[一二三四五六七八九十]+[、．.]'),
        _re.compile(r'^\d+[\.、．]\s*\S'),
        _re.compile(r'^[（\(][一二三四五六七八九十\d]+[）\)]'),
        _re.compile(r'^第[一二三四五六七八九十\d]+[章节篇部条]'),
        _re.compile(r'^(附则|总则|前言|目录|引言|概述|摘要|结论|参考文献|致谢)$'),
    ]

    def _is_title(elem):
        if elem.get("type") != "title":
            return False
        c = elem.get("content", "").strip()
        if len(c) > 60 or not c:
            return False
        for pat in TITLE_PATTERNS:
            if pat.match(c):
                return True
        if len(c) <= 15 and c[-1] not in "，。、；：！？…,.":
            return True
        return False

    groups = []  # [[elem, ...], ...]
    current_group = []
    current_title = ""

    for elem in filtered:
        if _is_title(elem):
            # 保存上一组
            if current_group:
                groups.append((current_title, current_group))
            current_title = elem["content"].strip()
            current_group = [elem]
        else:
            current_group.append(elem)

    if current_group:
        groups.append((current_title, current_group))

    # 4. 组装 chunks（拼接内容 + 超长切分）
    def _fallback_summary(text, max_len=200):
        if len(text) <= max_len:
            return text.strip()
        truncated = text[:max_len]
        for punct in "。！？；\n":
            pos = truncated.rfind(punct)
            if pos > max_len * 0.5:
                return truncated[:pos + 1].strip()
        return truncated.rstrip() + "..."

    def _split_long_text(text, limit):
        """按句子/标点切分超长文本"""
        if len(text) <= limit:
            return [text]
        parts = []
        # 先按换行切
        paragraphs = text.split('\n')
        buf = ""
        for p in paragraphs:
            if not p.strip():
                continue
            if buf and len(buf) + len(p) + 1 > limit:
                parts.append(buf.strip())
                buf = p
            else:
                buf = buf + "\n" + p if buf else p
        if buf.strip():
            parts.append(buf.strip())
        # 对超长片段按标点切
        result = []
        for part in parts:
            if len(part) <= limit:
                result.append(part)
                continue
            for sep in [r'(?<=[。！？])', r'(?<=[；;])', r'(?<=[，,])']:
                if len(part) <= limit:
                    break
                subs = _re.split(sep, part)
                subs = [s for s in subs if s.strip()]
                if len(subs) <= 1:
                    continue
                tmp = ""
                for s in subs:
                    if tmp and len(tmp) + len(s) + 1 > limit:
                        result.append(tmp.strip())
                        tmp = s
                    else:
                        tmp = tmp + s if tmp else s
                if tmp.strip():
                    if len(tmp) > limit:
                        # 强制截断
                        while tmp and len(tmp) > limit:
                            result.append(tmp[:limit].strip())
                            tmp = tmp[limit:]
                        if tmp.strip():
                            result.append(tmp.strip())
                    else:
                        result.append(tmp.strip())
        return result if result else [text]

    chunks = []
    chunk_idx = 0
    for title, group_elems in groups:
        # 拼接内容
        content_parts = []
        element_types = []
        pages = set()
        for e in group_elems:
            c = e.get("content", "").strip()
            if c:
                content_parts.append(c)
                element_types.append(e.get("type", "paragraph"))
            pg = e.get("metadata", {}).get("page_number")
            if pg:
                pages.add(pg)

        full_text = "\n".join(content_parts)
        if not full_text.strip():
            continue

        # 超长切分（取 max_chars 和硬限制的较小值）
        effective_limit = min(max_chars, HARD_MAX_CHUNK_CHARS)
        text_segments = _split_long_text(full_text, effective_limit)
        for seg in text_segments:
            if not seg.strip():
                continue
            chunks.append({
                "index": chunk_idx,
                "source_file": source_name,
                "title": title,
                "content": seg,
                "summary": _fallback_summary(seg),
                "qa_pairs": [],
                "element_types": element_types,
                "element_count": len(group_elems),
                "char_count": len(seg),
                "token_count": count_tokens(seg),
                "start_page": min(pages) if pages else None,
                "end_page": max(pages) if pages else None,
            })
            chunk_idx += 1

    # 5. 统计
    total_chars = sum(c["char_count"] for c in chunks)
    total_toks = sum(c["token_count"] for c in chunks)
    elapsed_ms = (time.time() - t0) * 1000

    logger.info(f"[simple_chunk] {source_name}: {len(filtered)} 元素 → {len(chunks)} 块, "
                f"总字符={total_chars}, 耗时={elapsed_ms:.1f}ms")

    # 6. 保存
    os.makedirs(output_dir, exist_ok=True)
    output_data = {
        "source_file": source_name,
        "source_url": source_url,
        "file_id": file_id,
        "parse_json": fname,
        "total_chunks": len(chunks),
        "total_chars": total_chars,
        "total_tokens": total_toks,
        "chunks": chunks,
    }

    name_stem = Path(source_name).stem
    name_ext = Path(source_name).suffix.lstrip('.')
    name_hash = hashlib.md5(fname.encode()).hexdigest()[:8]
    out_fname = f"chunked_{name_stem}_{name_ext}_{name_hash}.json"
    out_path = os.path.join(output_dir, out_fname)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    result = {
        "source_file": source_name,
        "parse_json": fname,
        "output_file": out_fname,
        "output_path": out_path,
        "elements": len(filtered),
        "chunks": len(chunks),
        "total_chars": total_chars,
        "total_tokens": total_toks,
        "over_limit": 0,
        "elapsed_ms": round(elapsed_ms, 1),
    }
    return result


# ===================== 【批量处理】 ====================

def batch_chunk(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """
    批量处理解析结果

    Args:
        input_dir: 输入目录（api_parser_service 的解析结果）
        output_dir: 输出目录
        max_tokens: 最大 token 数
        force: 是否强制重新处理

    Returns:
        处理结果列表
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info("[batch_chunk] 批量分块开始")
    logger.info(f"[batch_chunk] 输入目录: {input_dir}")
    logger.info(f"[batch_chunk] 输出目录: {output_dir}")
    logger.info(f"[batch_chunk] max_tokens: {max_tokens}, force: {force}")

    json_files = sorted([
        f for f in os.listdir(input_dir)
        if f.endswith(".json") and not f.startswith("_")
    ])

    if not json_files:
        logger.warning(f"[batch_chunk] 输入目录无 JSON 文件: {input_dir}")
        return []

    logger.info("=" * 60)
    logger.info("[batch_chunk] API 解析结果语义分块")
    logger.info("=" * 60)
    logger.info(f"[batch_chunk] 文件数量: {len(json_files)}")
    logger.info(f"[batch_chunk] 文件列表: {json_files}")
    logger.info("=" * 60)

    total_chunks = 0
    total_files = 0
    failed_files = 0
    all_stats = []

    for idx, fname in enumerate(json_files):
        fpath = os.path.join(input_dir, fname)

        # 检查是否已处理
        _pre_hash = hashlib.md5(fname.encode()).hexdigest()[:8]
        _already_done = any(
            f.endswith(f"_{_pre_hash}.json")
            for f in os.listdir(output_dir)
            if f.endswith(".json")
        ) if os.path.isdir(output_dir) else False

        if _already_done and not force:
            logger.info(f"[batch_chunk] [{idx + 1}/{len(json_files)}] 跳过（已存在输出）: {fname}")
            total_files += 1
            continue

        logger.info(f"[batch_chunk] [{idx + 1}/{len(json_files)}] 开始处理: {fname}")

        try:
            stats = chunk_single_parsed_file(fpath, output_dir, max_tokens)
            total_chunks += stats["chunks"]
            total_files += 1
            all_stats.append(stats)
            logger.info(f"[batch_chunk] [{idx + 1}/{len(json_files)}] 处理成功: {fname} → {stats['chunks']} 块")
        except Exception as e:
            logger.error(f"[batch_chunk] [{idx + 1}/{len(json_files)}] 处理失败: {fname}, 错误: {e}", exc_info=True)
            failed_files += 1
            all_stats.append({
                "parse_json": fname,
                "status": "error",
                "error": str(e),
            })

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
    logger.info("[batch_chunk] 批量分块完成")
    logger.info(f"[batch_chunk] 成功: {total_files}/{len(json_files)}")
    logger.info(f"[batch_chunk] 失败: {failed_files}/{len(json_files)}")
    logger.info(f"[batch_chunk] 总分块数: {total_chunks}")
    logger.info(f"[batch_chunk] 统计摘要: {summary_path}")
    logger.info("=" * 60)

    return all_stats


# ===================== 【命令行入口】 =====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="API 解析结果语义分块工具")
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT_DIR, help="输入目录路径")
    parser.add_argument("--output", "-o", default=DEFAULT_OUTPUT_DIR, help="输出目录路径")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="最大 token 数")
    parser.add_argument("--file", "-f", type=str, default=None, help="处理单个文件")
    parser.add_argument("--force", action="store_true", help="强制重新处理")
    args = parser.parse_args()

    if args.file:
        # 单文件模式
        chunk_single_parsed_file(args.file, args.output, args.max_tokens)
    else:
        # 批量模式
        batch_chunk(
            input_dir=args.input,
            output_dir=args.output,
            max_tokens=args.max_tokens,
            force=args.force,
        )
