#!/usr/bin/env python3
"""
pipeline.py - 全链路多模态 RAG 脚本
====================================
完整流程：文件解析 → 切块 → 向量化存储 → 检索 → 重排 → 问答

使用方式：
    # 1. 解析并导入文件
    python pipeline.py parse --file /path/to/doc.pdf

    # 2. 批量解析并导入目录
    python pipeline.py parse --dir /path/to/docs/

    # 3. 问答（自动检索 + 重排 + 生成）
    python pipeline.py ask --query "这份文件的主要内容是什么？"

    # 4. 问答（指定文件）
    python pipeline.py ask --query "第三章说了什么？" --file-id 42

    # 5. 完整流程（解析 + 问答一步到位）
    python pipeline.py run --file /path/to/doc.pdf --query "总结这份文件"

    # 6. 初始化存储（创建 Qdrant collection 和 ES 索引）
    python pipeline.py init
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Optional, List, Dict, Any

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.vlm import config
from rag.vlm.storage import (
    chunk_elements, embed_texts,
    init_qdrant_collection, store_to_qdrant,
    init_es_index, store_to_es,
    search_vector, search_es, rrf_merge, rerank, extract_image_info,
)

logger = logging.getLogger(__name__)


# ===================== 日志配置 =====================

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ===================== VLM 解析 =====================

def parse_file(file_path: str) -> Dict[str, Any]:
    """
    使用 VLM 多模态模型解析文件。

    调用 rag.llm_client.parse_file_with_vlm() 进行解析，
    支持 PDF/图片/Office/文本等全格式。

    Args:
        file_path: 文件绝对路径

    Returns:
        VLM 解析结果 dict
    """
    from rag.llm_client import parse_file_with_vlm

    logger.info(f"[pipeline] 开始 VLM 解析: {file_path}")
    t0 = time.time()

    result = parse_file_with_vlm(
        file_path=file_path,
        dpi=config.VLM_IMAGE_DPI,
        max_pages=config.VLM_MAX_PAGES,
    )

    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[pipeline] VLM 解析完成: {result.get('file_name', '')}, "
                f"elements={len(result.get('elements', []))}, "
                f"plain_text_len={len(result.get('plain_text', ''))}, "
                f"耗时={elapsed}ms")

    return result


# ===================== 存储 =====================

def import_file(file_path: str, file_id: Optional[str] = None) -> Dict[str, Any]:
    """
    解析文件并存储到 Qdrant + ES。

    完整流程：
      1. VLM 解析文件 → 结构化 elements
      2. 切块 → chunks
      3. 向量化 → 存储到 Qdrant
      4. 存储到 ES

    Args:
        file_path: 文件绝对路径
        file_id: 文件 ID（可选，默认从文件名提取）

    Returns:
        导入结果 dict
    """
    file_path = str(Path(file_path).resolve())
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    file_name = os.path.basename(file_path)

    # 提取 file_id
    if not file_id:
        stem = Path(file_path).stem
        if "_" in stem:
            file_id = stem.split("_", 1)[0]
        else:
            import hashlib
            file_id = hashlib.md5(file_name.encode()).hexdigest()[:8]

    logger.info(f"[pipeline] 开始导入: {file_name} (file_id={file_id})")
    t0 = time.time()

    # Step 1: VLM 解析
    parse_result = parse_file(file_path)
    elements = parse_result.get("elements", [])
    if not elements:
        logger.warning(f"[pipeline] VLM 解析无元素: {file_name}")
        return {"status": "warning", "message": "VLM 解析无元素", "file_name": file_name}

    # Step 2: 切块
    chunks = chunk_elements(elements)
    if not chunks:
        logger.warning(f"[pipeline] 切块结果为空: {file_name}")
        return {"status": "warning", "message": "切块结果为空", "file_name": file_name}

    # 补充元数据
    for chunk in chunks:
        chunk["doc_name"] = file_name
        chunk["file_id"] = file_id

    # Step 3: 存储到 Qdrant
    store_to_qdrant(chunks, file_name, file_id)

    # Step 4: 存储到 ES
    store_to_es(chunks, file_name, file_id)

    elapsed = round((time.time() - t0) * 1000, 1)
    result = {
        "status": "ok",
        "file_name": file_name,
        "file_id": file_id,
        "file_path": file_path,
        "elements_count": len(elements),
        "chunks_count": len(chunks),
        "elapsed_ms": elapsed,
    }
    logger.info(f"[pipeline] 导入完成: {result}")
    return result


def import_directory(dir_path: str) -> List[Dict[str, Any]]:
    """
    批量导入目录下所有支持的文件。

    Args:
        dir_path: 目录路径

    Returns:
        每个文件的导入结果列表
    """
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"目录不存在: {dir_path}")

    _SUPPORTED_SUFFIXES = {
        ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
        ".txt", ".csv", ".md", ".html", ".htm",
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    }

    files = sorted([
        f for f in dir_path.iterdir()
        if f.is_file() and f.suffix.lower() in _SUPPORTED_SUFFIXES
    ])

    if not files:
        logger.warning(f"[pipeline] 目录下无支持的文件: {dir_path}")
        return []

    logger.info(f"[pipeline] 扫描到 {len(files)} 个文件")

    results = []
    for i, f in enumerate(files):
        logger.info(f"\n[{i + 1}/{len(files)}] 处理: {f.name}")
        try:
            result = import_file(str(f))
            results.append(result)
        except Exception as e:
            logger.error(f"[pipeline] 导入失败: {f.name}: {e}", exc_info=True)
            results.append({"status": "error", "file_name": f.name, "error": str(e)})

    # 汇总
    ok_count = sum(1 for r in results if r.get("status") == "ok")
    err_count = sum(1 for r in results if r.get("status") == "error")
    logger.info(f"\n[pipeline] 批量导入完成: 成功={ok_count}, 失败={err_count}, 总计={len(results)}")
    return results


# ===================== 检索 =====================

def retrieve(query: str, file_id: Optional[str] = None) -> List[Dict]:
    """
    多路检索 + RRF 融合 + Rerank。

    流程：
      1. 向量检索（Qdrant）
      2. ES 关键词检索
      3. RRF 融合
      4. Rerank 重排

    Args:
        query: 查询文本
        file_id: 限定文件 ID（可选）

    Returns:
        重排后的检索结果列表
    """
    logger.info(f"[pipeline] 开始检索: query='{query[:50]}...'")
    t0 = time.time()

    # Step 1: 向量检索
    vector_hits = search_vector(query, file_id=file_id)

    # Step 2: ES 检索
    es_hits = search_es(query, file_id=file_id)

    # Step 3: RRF 融合
    merged = rrf_merge(vector_hits, es_hits)
    logger.info(f"[pipeline] RRF 融合: vector={len(vector_hits)}, es={len(es_hits)} → merged={len(merged)}")

    # Step 4: Rerank
    final = rerank(query, merged)

    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[pipeline] 检索完成: {len(final)} hits, 耗时={elapsed}ms")

    return final


# ===================== 问答 =====================

def build_context(hits: List[Dict], max_chars: int = None) -> str:
    """
    将检索结果拼接为问答上下文。

    Args:
        hits: 检索结果列表
        max_chars: 最大字符数

    Returns:
        上下文文本
    """
    max_chars = max_chars or config.MAX_CONTEXT_CHARS
    parts = []
    total_len = 0

    for i, hit in enumerate(hits):
        text = hit.get("text", "")
        if not text.strip():
            continue

        source = hit.get("source", "")
        score = hit.get("rerank_score", hit.get("rrf_score", hit.get("score", 0)))
        page = hit.get("page", 1)
        doc_name = hit.get("doc_name", "")

        header = f"[参考 {i + 1}] {doc_name} (第{page}页, 来源:{source}, 分数:{score:.3f})"
        block = f"{header}\n{text}"

        if total_len + len(block) > max_chars:
            remaining = max_chars - total_len
            if remaining > 50:
                parts.append(block[:remaining] + "\n... [上下文过长，已截断]")
            break

        parts.append(block)
        total_len += len(block) + 2

    return "\n\n".join(parts)


def answer(query: str, context: str, images: Optional[List[Dict]] = None) -> str:
    """
    调用 LLM 生成回答。

    Args:
        query: 用户问题
        context: 检索上下文
        images: 图片信息列表（可选）

    Returns:
        LLM 生成的回答文本
    """
    import openai

    # 构建系统提示词
    image_hint = ""
    if images:
        image_summaries = "\n".join([
            f"- 第{img.get('page', 1)}页图片: {img.get('image_summary', '')}"
            for img in images[:5]
        ])
        image_hint = f"\n\n相关图片信息：\n{image_summaries}"

    system_prompt = f"""你是一个专业的文档问答助手。请根据以下检索到的文档内容回答用户问题。

要求：
1. 严格基于检索内容回答，不要编造文档中不存在的信息
2. 如果检索内容不足以回答问题，请明确说明
3. 回答时引用原文关键信息，并标注来源（如 [参考 1]）
4. 保持回答准确、简洁、有条理
5. 使用 Markdown 格式组织回答
6. 注意图片信息中的内容也要纳入考虑{image_hint}

---
检索到的文档内容：
{context}
---
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    logger.info(f"[pipeline] 调用 LLM: model={config.LLM_MODEL_NAME}, "
                f"context_len={len(context)}, query_len={len(query)}")

    try:
        client = openai.OpenAI(base_url=config.LLM_BASE_URL, api_key=config.API_KEY)
        response = client.chat.completions.create(
            model=config.LLM_MODEL_NAME,
            messages=messages,
            max_tokens=config.MAX_OUTPUT_TOKENS,
            temperature=0.3,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        answer_text = response.choices[0].message.content or ""
        logger.info(f"[pipeline] LLM 回答完成: answer_len={len(answer_text)}")
        return answer_text
    except Exception as e:
        logger.error(f"[pipeline] LLM 调用失败: {e}", exc_info=True)
        return f"[错误] LLM 调用失败: {str(e)}"


# ===================== 完整问答流程 =====================

def ask(query: str, file_id: Optional[str] = None) -> Dict[str, Any]:
    """
    完整问答流程：检索 → 重排 → 构建上下文 → LLM 回答。

    Args:
        query: 用户问题
        file_id: 限定文件 ID（可选）

    Returns:
        问答结果 dict
    """
    logger.info(f"[pipeline] 开始问答: query='{query[:50]}...'")
    t0 = time.time()

    # Step 1: 检索
    hits = retrieve(query, file_id=file_id)
    if not hits:
        return {
            "status": "no_results",
            "query": query,
            "answer": "未检索到相关内容，请尝试其他关键词。",
            "hits_count": 0,
        }

    # Step 2: 提取图片信息
    images = extract_image_info(hits)
    if images:
        logger.info(f"[pipeline] 检索到 {len(images)} 张图片信息")

    # Step 3: 构建上下文
    context = build_context(hits)

    # Step 4: LLM 回答
    answer_text = answer(query, context, images)

    elapsed = round((time.time() - t0) * 1000, 1)

    result = {
        "status": "ok",
        "query": query,
        "answer": answer_text,
        "hits_count": len(hits),
        "images_count": len(images),
        "context_length": len(context),
        "answer_length": len(answer_text),
        "elapsed_ms": elapsed,
        "hits": [
            {
                "doc_name": h.get("doc_name", ""),
                "page": h.get("page", 1),
                "score": h.get("rerank_score", h.get("rrf_score", 0)),
                "source": h.get("source", ""),
                "text_preview": h.get("text", "")[:100] + "...",
            }
            for h in hits
        ],
        "images": images,
    }

    logger.info(f"[pipeline] 问答完成: elapsed={elapsed}ms, "
                f"hits={len(hits)}, images={len(images)}, "
                f"answer_len={len(answer_text)}")
    return result


# ===================== CLI =====================

def cmd_init(args):
    """初始化存储"""
    print("初始化 Qdrant collection...")
    init_qdrant_collection()
    print("初始化 ES 索引...")
    init_es_index()
    print("✅ 初始化完成")


def cmd_parse(args):
    """解析并导入文件"""
    if args.file:
        result = import_file(args.file, file_id=args.file_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.dir:
        results = import_directory(args.dir)
        ok = sum(1 for r in results if r.get("status") == "ok")
        err = sum(1 for r in results if r.get("status") == "error")
        print(f"\n导入完成: 成功={ok}, 失败={err}, 总计={len(results)}")
    else:
        print("请指定 --file 或 --dir")


def cmd_ask(args):
    """问答"""
    result = ask(args.query, file_id=args.file_id)
    print(f"\n{'=' * 60}")
    print(f"问题: {result['query']}")
    print(f"{'=' * 60}")
    print(f"\n回答:\n{result['answer']}")
    print(f"\n{'=' * 60}")
    print(f"检索结果: {result['hits_count']} 条, 图片: {result['images_count']} 张")
    print(f"耗时: {result['elapsed_ms']}ms")
    if result.get("hits"):
        print(f"\n命中详情:")
        for h in result["hits"]:
            print(f"  - {h['doc_name']} (第{h['page']}页, 分数:{h['score']:.3f}, 来源:{h['source']})")
            print(f"    {h['text_preview']}")


def cmd_run(args):
    """完整流程：解析 + 问答"""
    # 解析并导入
    print(f"解析文件: {args.file}")
    result = import_file(args.file, file_id=args.file_id)
    print(f"导入结果: {json.dumps(result, ensure_ascii=False, indent=2)}")

    if result.get("status") != "ok":
        print("导入失败，无法进行问答")
        return

    # 问答
    print(f"\n开始问答: {args.query}")
    qa_result = ask(args.query, file_id=result.get("file_id"))
    print(f"\n{'=' * 60}")
    print(f"回答:\n{qa_result['answer']}")


def main():
    setup_logging()

    parser = argparse.ArgumentParser(
        description="全链路多模态 RAG 脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python pipeline.py init                                    # 初始化存储
  python pipeline.py parse --file doc.pdf                    # 解析并导入单个文件
  python pipeline.py parse --dir /path/to/docs/              # 批量导入目录
  python pipeline.py ask --query "文件主要内容是什么？"        # 问答
  python pipeline.py ask --query "第三章" --file-id 42       # 指定文件问答
  python pipeline.py run --file doc.pdf --query "总结文件"    # 完整流程
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # init
    subparsers.add_parser("init", help="初始化 Qdrant collection 和 ES 索引")

    # parse
    parse_parser = subparsers.add_parser("parse", help="解析并导入文件")
    parse_parser.add_argument("--file", type=str, help="单个文件路径")
    parse_parser.add_argument("--dir", type=str, help="目录路径（批量导入）")
    parse_parser.add_argument("--file-id", type=str, default=None, help="文件 ID（可选）")

    # ask
    ask_parser = subparsers.add_parser("ask", help="问答")
    ask_parser.add_argument("--query", type=str, required=True, help="用户问题")
    ask_parser.add_argument("--file-id", type=str, default=None, help="限定文件 ID（可选）")

    # run
    run_parser = subparsers.add_parser("run", help="完整流程（解析 + 问答）")
    run_parser.add_argument("--file", type=str, required=True, help="文件路径")
    run_parser.add_argument("--query", type=str, required=True, help="用户问题")
    run_parser.add_argument("--file-id", type=str, default=None, help="文件 ID（可选）")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    cmd_map = {
        "init": cmd_init,
        "parse": cmd_parse,
        "ask": cmd_ask,
        "run": cmd_run,
    }
    cmd_map[args.command](args)


if __name__ == "__main__":
    main()
