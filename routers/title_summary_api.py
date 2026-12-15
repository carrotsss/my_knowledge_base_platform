"""
title_summary_api.py - 标题与摘要提取接口

功能：
  接收文本内容，调用大模型提取标题（title）和摘要（summary）。
  支持单条和批量处理。

接口：
  POST /api/title-summary/extract         - 单条文本提取标题+摘要
  POST /api/title-summary/extract-batch   - 批量文本提取标题+摘要
  POST /api/title-summary/extract-qa      - 从切块结果中提取 title + summary + qa_pairs
"""

import json
import logging
import time
from typing import List, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from rag.llm_client import call_llm

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/title-summary",
    tags=["标题与摘要提取"],
)

# ===================== 【请求/响应模型】 =====================

class ExtractRequest(BaseModel):
    """单条文本提取请求"""
    content: str = Field(..., description="待提取的文本内容", min_length=1)
    source_file: Optional[str] = Field("", description="来源文件名（可选）")


class ExtractBatchRequest(BaseModel):
    """批量文本提取请求"""
    items: List[ExtractRequest] = Field(..., description="待提取的文本列表", min_length=1, max_length=50)


class ExtractResult(BaseModel):
    """单条提取结果"""
    title: str = Field("", description="提取的标题")
    summary: str = Field("", description="提取的摘要")
    source_file: str = Field("", description="来源文件名")


class ExtractBatchResult(BaseModel):
    """批量提取结果"""
    total: int = Field(description="总数")
    success: int = Field(description="成功数")
    failed: int = Field(description="失败数")
    results: List[ExtractResult] = Field(description="提取结果列表")
    elapsed_seconds: float = Field(description="总耗时（秒）")


class ExtractQAResult(BaseModel):
    """含 QA 对的提取结果"""
    title: str = Field("", description="提取的标题")
    summary: str = Field("", description="提取的摘要")
    qa_pairs: List[dict] = Field(default_factory=list, description="QA 问答对")
    source_file: str = Field("", description="来源文件名")


class ExtractQARequest(BaseModel):
    """从切块内容中提取 title + summary + qa_pairs"""
    content: str = Field(..., description="待提取的文本内容", min_length=1)
    source_file: Optional[str] = Field("", description="来源文件名（可选）")
    qa_count: int = Field(2, ge=1, le=10, description="生成 QA 对数量，默认 2")


# ===================== 【Prompt 模板】 =====================

_TITLE_SUMMARY_PROMPT = """请根据以下文本内容，提取一个简洁的标题和一段摘要。

要求：
1. 标题（title）：不超过 30 个字，准确概括文本核心主题
2. 摘要（summary）：100-200 字，概括文本的关键信息和要点

请严格按以下 JSON 格式输出，不要添加任何其他内容：
{{"title": "标题内容", "summary": "摘要内容"}}

文本内容：
{content}"""

_QA_EXTRACT_PROMPT = """请根据以下文本内容，提取标题、摘要，并生成 {qa_count} 组问答对。

要求：
1. 标题（title）：不超过 15 个字，准确概括文本核心主题
2. 摘要（summary）：50-150 字，概括文本的关键信息和要点
3. 问答对（qa_pairs）：{qa_count} 组，每组包含 question 和 answer，问答应覆盖文本的核心知识点

请严格按以下 JSON 格式输出，不要添加任何其他内容：
{{"title": "标题内容", "summary": "摘要内容", "qa_pairs": [{{"question": "问题", "answer": "回答"}}]}}

文本内容：
{content}"""


# ===================== 【核心提取函数】 =====================

def _extract_title_summary(content: str) -> dict:
    """
    调用 LLM 提取标题和摘要

    Args:
        content: 文本内容

    Returns:
        {"title": "...", "summary": "..."}
    """
    prompt = _TITLE_SUMMARY_PROMPT.format(content=content[:4000])
    response = call_llm(
        prompt=prompt,
        max_tokens=512,
        temperature=0.3,
        system_prompt="你是一个专业的文本标题和摘要提取助手，只输出 JSON 格式。",
    )
    return _parse_json_response(response, content)


def _extract_title_summary_qa(content: str, qa_count: int = 2) -> dict:
    """
    调用 LLM 提取标题、摘要和 QA 对

    Args:
        content: 文本内容
        qa_count: 生成 QA 对数量

    Returns:
        {"title": "...", "summary": "...", "qa_pairs": [...]}
    """
    prompt = _QA_EXTRACT_PROMPT.format(content=content[:4000], qa_count=qa_count)
    response = call_llm(
        prompt=prompt,
        max_tokens=1024,
        temperature=0.3,
        system_prompt="你是一个专业的文本标题、摘要提取和问答生成助手，只输出 JSON 格式。",
    )
    return _parse_json_response(response, content, with_qa=True, qa_count=qa_count)


def _parse_json_response(response: str, content: str, with_qa: bool = False, qa_count: int = 2) -> dict:
    """
    解析 LLM 返回的 JSON 字符串，失败时回退处理

    Args:
        response: LLM 返回的原始文本
        content: 原始文本内容（用于回退摘要）
        with_qa: 是否包含 QA 对
        qa_count: 期望 QA 对数量

    Returns:
        解析后的 dict
    """
    if not response or not response.strip():
        logger.warning("[title_summary] LLM 返回空，使用回退策略")
        return _fallback_result(content, with_qa=with_qa)

    # 尝试提取 JSON 块（LLM 有时会包裹在 ```json ... ``` 中）
    text = response.strip()
    if text.startswith("```"):
        # 去掉 markdown 代码块
        lines = text.split("\n")
        json_lines = []
        in_block = False
        for line in lines:
            if line.strip().startswith("```"):
                in_block = not in_block
                continue
            if in_block:
                json_lines.append(line)
        text = "\n".join(json_lines)

    try:
        result = json.loads(text)
        title = result.get("title", "").strip()
        summary = result.get("summary", "").strip()

        if not title:
            title = content[:30].split("\n")[0]
        if not summary:
            summary = content[:200].strip()

        ret = {"title": title, "summary": summary}

        if with_qa:
            qa_pairs = result.get("qa_pairs", [])
            if not qa_pairs:
                qa_pairs = [{"question": title, "answer": summary}]
            ret["qa_pairs"] = qa_pairs[:qa_count]

        return ret

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning(f"[title_summary] JSON 解析失败: {e}，使用回退策略")
        return _fallback_result(content, with_qa=with_qa)


def _fallback_result(content: str, with_qa: bool = False) -> dict:
    """回退策略：截取文本作为标题和摘要"""
    # 标题：取第一行或前 30 字符
    first_line = content.strip().split("\n")[0].strip()
    title = first_line[:30] if first_line else "无标题"

    # 摘要：取前 200 字符，截断到句末
    raw_summary = content[:200].strip()
    for punct in "。！？；\n":
        pos = raw_summary.rfind(punct)
        if pos > 100:
            raw_summary = raw_summary[:pos + 1].strip()
            break
    summary = raw_summary if raw_summary else content[:200].strip()

    ret = {"title": title, "summary": summary}
    if with_qa:
        ret["qa_pairs"] = [{"question": title, "answer": summary}]
    return ret


# ===================== 【API 接口】 =====================

@router.post("/extract", summary="提取标题和摘要", response_model=ExtractResult)
async def extract_title_summary(req: ExtractRequest):
    """
    调用大模型从文本中提取标题和摘要

    - content: 待处理的文本内容（最长 4000 字符）
    - 返回: title（标题）+ summary（摘要）
    """
    logger.info(f"[extract] 开始提取, 来源: {req.source_file}, 内容长度: {len(req.content)}")
    t0 = time.time()

    result = _extract_title_summary(req.content)

    elapsed = round(time.time() - t0, 2)
    logger.info(f"[extract] 提取完成, 耗时: {elapsed}s, title: {result.get('title', '')[:30]}")

    return ExtractResult(
        title=result.get("title", ""),
        summary=result.get("summary", ""),
        source_file=req.source_file or "",
    )


@router.post("/extract-batch", summary="批量提取标题和摘要", response_model=ExtractBatchResult)
async def extract_batch(req: ExtractBatchRequest):
    """
    批量调用大模型提取标题和摘要

    - items: 文本列表（最多 50 条）
    - 返回: 每条的 title + summary
    """
    logger.info(f"[extract-batch] 批量提取, 共 {len(req.items)} 条")
    t0 = time.time()

    results = []
    success = 0
    failed = 0

    for idx, item in enumerate(req.items):
        try:
            result = _extract_title_summary(item.content)
            results.append(ExtractResult(
                title=result.get("title", ""),
                summary=result.get("summary", ""),
                source_file=item.source_file or "",
            ))
            success += 1
            logger.info(f"[extract-batch] [{idx+1}/{len(req.items)}] 成功")
        except Exception as e:
            logger.error(f"[extract-batch] [{idx+1}/{len(req.items)}] 失败: {e}")
            results.append(ExtractResult(
                title="",
                summary=f"提取失败: {str(e)}",
                source_file=item.source_file or "",
            ))
            failed += 1

    elapsed = round(time.time() - t0, 2)
    logger.info(f"[extract-batch] 完成, 成功={success}, 失败={failed}, 耗时={elapsed}s")

    return ExtractBatchResult(
        total=len(req.items),
        success=success,
        failed=failed,
        results=results,
        elapsed_seconds=elapsed,
    )


@router.post("/extract-qa", summary="提取标题、摘要和问答对")
async def extract_qa(req: ExtractQARequest):
    """
    调用大模型从文本中提取标题、摘要，并生成 QA 问答对

    - content: 待处理的文本内容
    - qa_count: 生成 QA 对数量（1-10，默认 2）
    - 返回: title + summary + qa_pairs
    """
    logger.info(f"[extract-qa] 开始提取, 来源: {req.source_file}, "
                f"内容长度: {len(req.content)}, QA数量: {req.qa_count}")
    t0 = time.time()

    result = _extract_title_summary_qa(req.content, qa_count=req.qa_count)

    elapsed = round(time.time() - t0, 2)
    qa_count = len(result.get("qa_pairs", []))
    logger.info(f"[extract-qa] 提取完成, 耗时: {elapsed}s, "
                f"title: {result.get('title', '')[:30]}, QA: {qa_count} 组")

    return {
        "title": result.get("title", ""),
        "summary": result.get("summary", ""),
        "qa_pairs": result.get("qa_pairs", []),
        "source_file": req.source_file or "",
        "elapsed_seconds": elapsed,
    }
