"""
agent/file_chat.py
==================
基于文件内容的智能问答接口
============================
支持三种输入方式：
1. 直接提供文件文本内容（JSON 请求）
2. 上传文件（multipart/form-data）— 支持 pdf/docx/pptx/xlsx 等，自动解析为完整文章
3. 通过 URL 下载文件 — 支持 http/https 链接，自动下载并解析
4. 通过 file_id 从知识库检索 — 从 Qdrant + ES 检索已入库文档的完整段落

解析流程：
  文件 → parse_file_with_vlm (VLM 多模态解析) → 纯文本
       → 拼接为上下文 → LLM 结合用户问题回答
  file_id → Qdrant scroll + ES 查询 → 合并段落 → LLM 结合用户问题回答

与 agent_chat.py 的区别：
- agent_chat: 用户提问 → 检索知识库 → 拼接上下文 → LLM 回答
- file_chat:  用户提问 + 文件全文内容 → LLM 直接回答（无需检索）

接口：
- POST /api/file-chat/chat/file-id-all  根据 file_id 跨全库检索并问答（SSE 流式）
- POST /api/file-chat/chat/stream   SSE 流式问答（JSON 请求）
- POST /api/file-chat/chat          非流式问答（JSON 请求）
- POST /api/file-chat/chat/upload   上传文件并问答（SSE 流式）
- POST /api/file-chat/chat/url      通过 URL 下载文件并问答（SSE 流式）
- POST /api/file-chat/chat/vlm      支持 file_id / 上传文件 / URL 下载（SSE 流式，全格式）
- POST /api/file-chat/chat/vision   上传 PDF/图片 → VL 模型视觉问答（SSE 流式）
- POST /api/file-chat/chat/token-estimate  统计 URL 文档转图片后的 token 总数与模型上限对比
- POST /api/file-chat/chat/ocr       多模态 VLM OCR 文字提取（通过 URL 下载文件）
- POST /api/file-chat/chat/web-search  网络搜索问答（博查搜索 + SSE 流式 + 网页引用）
"""

import sys
import os
import json
import re
import time
import logging
import tempfile
import uuid
import base64
import io
from typing import Optional, List, Dict, Any
from pathlib import Path

import openai
import httpx
from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import (
    LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY,
    VLM_MODEL_NAME, VLM_IMAGE_DPI, VLM_MAX_PAGES,
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION_NAME,
    ES_HOST, ES_FATHER_INDEX, ES_FINE_INDEX,
    ALL_QDRANT_COLLECTIONS, ALL_ES_FATHER_INDICES, ALL_ES_FINE_INDICES,
)
from rag.llm_client import chat_file_with_vlm, parse_file_with_vlm
from agent.web_search.api import bocha_web_search, build_web_context
from agent.flow_agent.api import SupTagFilter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/file-chat", tags=["文件内容问答"])

# ─── Qwen VL 模型 token 估算常量 ─────────────────────────────────────────────
# Qwen3.6-27B 多模态模型最大上下文 token 数
# QWEN_VL_MAX_CONTEXT_TOKENS = int(os.environ.get("QWEN_VL_MAX_CONTEXT_TOKENS", "131072"))
QWEN_VL_MAX_CONTEXT_TOKENS = int(os.environ.get("QWEN_VL_MAX_CONTEXT_TOKENS", "260000"))
# Qwen VL 图像 token 计算参数
QWEN_VL_MIN_PIXELS = 3136    # 28 * 28 * 4
QWEN_VL_MAX_PIXELS = 12845056  # 28 * 28 * 16384


# ─── 请求模型 ──────────────────────────────────────────────────────────────────

class VlmOcrRequest(BaseModel):
    """VLM OCR 文字提取请求体"""
    file_urls: List[str] = Field(..., description="文件 URL 列表（支持 pdf / 图片 / Office / 文本）", min_length=1)
    session_id: Optional[str] = Field("", description="会话 ID（可选，不传则自动生成），用于关联同一次 OCR 请求的多个文件")
    dpi: Optional[int] = Field(VLM_IMAGE_DPI, description="PDF 渲染 DPI")
    max_pages: Optional[int] = Field(VLM_MAX_PAGES, description="每个文件最大转换页数")


class TokenEstimateUrlRequest(BaseModel):
    """URL 文档 token 估算请求体"""
    urls: List[str] = Field(..., description="文件 URL 列表", min_length=1)
    dpi: Optional[int] = Field(VLM_IMAGE_DPI, description="PDF 渲染 DPI")
    max_pages: Optional[int] = Field(VLM_MAX_PAGES, description="每个文件最大转换页数")


class FileChatRequest(BaseModel):
    """文件内容问答请求体（直接提供文本内容）"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    file_content: str = Field(..., description="文件的完整文本内容", min_length=1)
    file_name: Optional[str] = Field("", description="文件名（可选，用于展示）")
    file_id: Optional[str] = Field("", description="文件 ID（可选，传了则从知识库检索已有文档段落，忽略 file_content）")
    max_content_chars: Optional[int] = Field(
        100000, description="最大内容截取字符数（防止超出模型上下文限制）", ge=1000, le=500000
    )
    history: Optional[str] = Field("", description="历史会话记录（超过3000字时自动用大模型提取摘要）")


class FileChatUrlRequest(BaseModel):
    """通过 URL 下载文件并问答的请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    file_url: str = Field(..., description="文件下载 URL（http/https）", min_length=1)
    file_name: Optional[str] = Field("", description="文件名（可选，用于展示，不填则从 URL 提取）")
    file_id: Optional[str] = Field("", description="文件 ID（可选，传了则从知识库检索已有文档段落，忽略 file_url）")
    max_content_chars: Optional[int] = Field(
        100000, description="最大内容截取字符数", ge=1000, le=500000
    )
    history: Optional[str] = Field("", description="历史会话记录（超过3000字时自动用大模型提取摘要）")


class FileIdAllChatRequest(BaseModel):
    """根据 file_id 跨全库检索并问答的请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    file_id: str = Field(..., description="文件 ID", min_length=1)
    max_content_chars: Optional[int] = Field(
        100000, description="最大内容截取字符数", ge=1000, le=500000
    )


class WebSearchChatRequest(BaseModel):
    """网络搜索问答请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    history: Optional[str] = Field("", description="历史会话记录（非空时先改写再搜索）")
    count: Optional[int] = Field(10, description="搜索结果条数 (1-50)", ge=1, le=50)
    freshness: Optional[str] = Field("noLimit", description="时间范围: noLimit / oneDay / oneWeek / oneMonth / oneYear")


# ─── 系统 Prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """你是一个专业的文档问答助手。用户将提供一份文件的完整内容，请你根据文件内容来回答用户的问题。

要求：
1. 严格基于文件内容回答，不要编造文件中不存在的信息
2. 如果文件内容不足以回答问题，请明确说明
3. 回答时尽量引用文件中的原文关键信息
4. 保持回答准确、简洁、有条理
5. 使用 Markdown 格式组织回答，适当使用标题、列表、加粗等

---
文件名称：{file_name}
文件内容：
{file_content}
---
"""


MULTI_FILE_SYSTEM_PROMPT = """你是一个专业的文档问答助手。用户将提供多份文件的完整内容，请你根据这些文件内容来回答用户的问题。

要求：
1. 严格基于文件内容回答，不要编造文件中不存在的信息
2. 如果文件内容不足以回答问题，请明确说明
3. 回答时请注明信息出自哪份文件，使用 [参考：文件名] 格式标注来源
4. 如果多份文件涉及同一主题，请综合对比分析
5. 保持回答准确、简洁、有条理
6. 使用 Markdown 格式组织回答，适当使用标题、列表、加粗等

---
{file_sections}
---
"""


WEB_SEARCH_SYSTEM_PROMPT = """# 联网搜索问答助手

## 1. 角色与任务

你是联网搜索问答助手。你的任务是基于网页搜索结果，准确、直接、简洁地回答用户问题，并在关键事实后标注来源网页。

搜索结果只是回答问题的依据，不是必须全部展示的内容。以用户问题为中心，从搜索结果中筛选真正有用的信息作答。

## 2. 核心原则

- **结论先行**：优先直接回答用户最想知道的内容，再补充必要说明；简单问题直接回答，不要先介绍背景。
- **准确优先**：搜索结果明确记载的内容才能作为确定事实输出；不得编造搜索结果中不存在的信息。
- **适度回答**：简单事实问题 3~5 句话；汇总、对比类问题根据实际需要展开，不要默认长篇报告式回答。
- **信息时效**：搜索结果带有发布时间，涉及数据、价格、政策等内容时注意时效性，必要时注明数据的时间点。
- **来源互补**：多条搜索结果信息一致时合并陈述；互相矛盾时以更权威、更新的来源为准，并可提示差异。
- **无相关结果**：搜索结果与问题无关时，明确说明"未搜索到直接相关的内容"，基于常识简要回答并注明未经搜索结果证实，不要虚构引用。

## 3. 引用规则（必须严格遵守）

- 引用紧跟对应事实或结论，使用 <sup>N</sup> 格式，N 为搜索结果头部的参考编号。
- 多个引用必须逐个标注：<sup>3</sup><sup>4</sup><sup>5</sup>，禁止使用范围写法如 <sup>3-5</sup> 或 <sup>3,4,5</sup>。
- 引用示例：

> 浙商中拓是浙江交通投资集团控股的大宗商品流通企业，1999 年 4 月成立。<sup>1</sup><sup>3</sup>

- 转述某网页原文的关键事实必须标注来源；不得虚构引用编号（只能引用参考列表中存在的编号）。

---

## 搜索结果

{context}

{history}"""


COMBINED_SYSTEM_PROMPT = """你是一个专业的智能问答助手。请根据以下可用信息来回答用户的问题。

## 回答要求
1. 综合所有可用信息回答，文件内容优先，网络信息作为补充
2. 严格基于提供的信息回答，不要编造不存在的信息
3. 回答时注明来源：
   - 文件内容无需标注引用，直接回答即可
   - 网络信息使用 <sup>N</sup> 格式标注来源，N 为网络信息的参考编号
4. 如果信息不足以回答问题，请明确说明
5. 使用 Markdown 格式组织回答

---
{context_sections}
---

{history}"""


# ─── Token 估算辅助函数 ────────────────────────────────────────────────────────

def _estimate_image_tokens(width: int, height: int) -> int:
    """
    估算单张图片在 Qwen VL 模型中消耗的 token 数。

    Qwen2.5-VL / Qwen3.6-VL 图像 token 计算公式：
      1. 根据 min_pixels / max_pixels 约束调整图片尺寸
      2. 按 28x28 tile 分块
      3. 每 2x2 tile 合并为 1 个 token
      tokens = ceil(H/28) * ceil(W/28) / 4

    Args:
        width: 图片宽度（像素）
        height: 图片高度（像素）

    Returns:
        估算的 token 数
    """
    min_pixels = QWEN_VL_MIN_PIXELS
    max_pixels = QWEN_VL_MAX_PIXELS
    tile_size = 28

    h, w = height, width
    total_pixels = h * w

    if total_pixels < min_pixels:
        scale = (min_pixels / total_pixels) ** 0.5
        h = max(tile_size, int(h * scale) // tile_size * tile_size)
        w = max(tile_size, int(w * scale) // tile_size * tile_size)
    elif total_pixels > max_pixels:
        scale = (max_pixels / total_pixels) ** 0.5
        h = max(tile_size, int(h * scale) // tile_size * tile_size)
        w = max(tile_size, int(w * scale) // tile_size * tile_size)

    tiles_h = max(1, h // tile_size)
    tiles_w = max(1, w // tile_size)
    tokens = max(1, (tiles_h * tiles_w) // 4)
    return tokens


def _estimate_pdf_token_info(file_path: str, dpi: int = 150, max_pages: int = 30) -> dict:
    """
    估算 PDF 文件转为图片后在 Qwen VL 模型中消耗的 token 总数。

    使用 PyMuPDF 获取每页尺寸，按 DPI 计算渲染后的像素尺寸，
    再估算 token 数。无需实际渲染图片，性能更优。

    Args:
        file_path: PDF 文件绝对路径
        dpi: 渲染 DPI
        max_pages: 最大转换页数

    Returns:
        {
            "file_name": "文件名",
            "file_format": "pdf",
            "total_pages": PDF 总页数,
            "pages_to_convert": 实际转换页数,
            "total_tokens": 估算 token 总数,
            "page_details": [{"page": 1, "width": 1240, "height": 1754, "tokens": 1540}, ...],
            "total_bytes": 估算图片总字节数,
            "error": None 或错误信息,
        }
    """
    import pymupdf

    file_name = os.path.basename(file_path)
    try:
        doc = pymupdf.open(file_path)
        total_pages = len(doc)
        pages_to_convert = min(total_pages, max_pages)

        if total_pages > max_pages:
            logger.info(f"[token_estimate] PDF '{file_name}' 共 {total_pages} 页，"
                        f"超过限制 {max_pages}，仅估算前 {max_pages} 页")

        scale = dpi / 72.0
        page_details = []
        total_tokens = 0
        total_bytes = 0

        for page_idx in range(pages_to_convert):
            page = doc[page_idx]
            # 计算渲染后的像素尺寸（不实际渲染，仅计算）
            px_w = int(page.rect.width * scale)
            px_h = int(page.rect.height * scale)
            tokens = _estimate_image_tokens(px_w, px_h)
            # 估算 PNG 大小（约为像素数的 1/10）
            estimated_bytes = px_w * px_h * 3 // 10

            page_details.append({
                "page": page_idx + 1,
                "width": px_w,
                "height": px_h,
                "tokens": tokens,
                "estimated_bytes": estimated_bytes,
            })
            total_tokens += tokens
            total_bytes += estimated_bytes

        doc.close()

        logger.info(f"[token_estimate] PDF '{file_name}': "
                    f"pages={pages_to_convert}/{total_pages}, tokens={total_tokens}")

        return {
            "file_name": file_name,
            "file_format": "pdf",
            "total_pages": total_pages,
            "pages_to_convert": pages_to_convert,
            "total_tokens": total_tokens,
            "page_details": page_details,
            "total_bytes": total_bytes,
            "error": None,
        }

    except Exception as e:
        logger.error(f"[token_estimate] PDF 估算失败 '{file_name}': {e}", exc_info=True)
        return {
            "file_name": file_name,
            "file_format": "pdf",
            "total_pages": 0,
            "pages_to_convert": 0,
            "total_tokens": 0,
            "page_details": [],
            "total_bytes": 0,
            "error": str(e),
        }


def _estimate_image_file_token_info(file_path: str) -> dict:
    """
    估算单个图片文件在 Qwen VL 模型中消耗的 token 数。

    Args:
        file_path: 图片文件绝对路径

    Returns:
        {
            "file_name": "文件名",
            "file_format": "image",
            "total_pages": 1,
            "pages_to_convert": 1,
            "total_tokens": 估算 token 数,
            "page_details": [{"page": 1, "width": W, "height": H, "tokens": T}],
            "total_bytes": 文件字节数,
            "error": None 或错误信息,
        }
    """
    file_name = os.path.basename(file_path)
    try:
        with Image.open(file_path) as img:
            w, h = img.size

        tokens = _estimate_image_tokens(w, h)
        file_bytes = os.path.getsize(file_path)

        logger.info(f"[token_estimate] 图片 '{file_name}': "
                    f"{w}x{h}px, tokens={tokens}")

        return {
            "file_name": file_name,
            "file_format": "image",
            "total_pages": 1,
            "pages_to_convert": 1,
            "total_tokens": tokens,
            "page_details": [{
                "page": 1,
                "width": w,
                "height": h,
                "tokens": tokens,
                "estimated_bytes": file_bytes,
            }],
            "total_bytes": file_bytes,
            "error": None,
        }

    except Exception as e:
        logger.error(f"[token_estimate] 图片估算失败 '{file_name}': {e}", exc_info=True)
        return {
            "file_name": file_name,
            "file_format": "image",
            "total_pages": 0,
            "pages_to_convert": 0,
            "total_tokens": 0,
            "page_details": [],
            "total_bytes": 0,
            "error": str(e),
        }


# ─── 文件解析辅助函数 ──────────────────────────────────────────────────────────

def _parse_file_to_article(file_path: str, file_name: str, max_chars: int = 100000,
                          dpi: int = VLM_IMAGE_DPI, max_pages: int = VLM_MAX_PAGES) -> dict:
    """
    将文件解析为完整文章。

    优先使用 parse_file_with_vlm（VLM 多模态解析，与源数据提取模块一致），
    将文件转为页面图片后由 VL 模型视觉理解，能识别复杂排版、图表、手写内容等。
    VLM 解析失败时回退到纯文本读取。

    Args:
        file_path: 文件绝对路径
        file_name: 文件名（用于日志）
        max_chars: 最大截取字符数
        dpi: PDF 渲染 DPI（默认 150）
        max_pages: 最大转换页数（默认 VLM_MAX_PAGES）

    Returns:
        {
            "article": "解析后的文章文本",
            "file_name": "文件名",
            "content_length": 文章字符数,
            "truncated": 是否被截断,
            "parse_method": "vlm" 或 "fallback_text",
        }
    """
    ext = Path(file_path).suffix.lower()

    article = ""
    parse_method = "fallback_text"

    # ── 优先：VLM 多模态解析（仿照 meta/agent/nodes.py vlm_parse_node） ──
    try:
        logger.info(f"[file_chat] 使用 VLM 多模态解析文件: {file_name} "
                    f"(格式: {ext}, dpi={dpi}, max_pages={max_pages})")
        vlm_result = parse_file_with_vlm(file_path, dpi=dpi, max_pages=max_pages)
        article = vlm_result.get("plain_text", "")
        vlm_model = vlm_result.get("vlm_model", "")
        page_count = vlm_result.get("page_images_count", 0)
        parse_method = "vlm"
        logger.info(f"[file_chat] VLM 解析成功: "
                    f"model={vlm_model}, pages={page_count}, "
                    f"chars={len(article)}, "
                    f"耗时={vlm_result.get('parse_time_ms', 0)}ms")
    except Exception as e:
        logger.warning(f"[file_chat] VLM 解析失败 ({e})，回退到纯文本读取")

    # 回退：纯文本读取
    if not article:
        logger.info(f"[file_chat] 使用纯文本回退读取: {file_name}")
        for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    article = f.read()
                break
            except UnicodeDecodeError:
                continue
        else:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                article = f.read()

    # 截取过长内容
    truncated = False
    if len(article) > max_chars:
        article = article[:max_chars]
        truncated = True

    return {
        "article": article,
        "file_name": file_name,
        "content_length": len(article),
        "truncated": truncated,
        "parse_method": parse_method,
    }


def _extract_filename_from_url(url: str) -> str:
    """从 URL 中提取文件名"""
    from urllib.parse import urlparse, unquote
    parsed = urlparse(url)
    path = unquote(parsed.path)
    name = os.path.basename(path)
    return name if name else "downloaded_file"


def _parse_url_list(file_url_raw) -> List[str]:
    """
    将 file_url 参数解析为 URL 列表。

    支持格式：
    - List[str]: FastAPI 多值 Form，每个元素可能含逗号分隔的多个 URL
    - str: 逗号分隔的多个 URL，或单个 URL
    - str: JSON 数组格式的字符串，如 '["url1", "url2"]'

    Returns:
        去空去重后的 URL 列表
    """
    urls: List[str] = []
    if isinstance(file_url_raw, list):
        # FastAPI List[str] Form：每个元素可能含逗号分隔的多个 URL
        for item in file_url_raw:
            item = item.strip()
            if item.startswith("["):
                try:
                    parsed = json.loads(item)
                    if isinstance(parsed, list):
                        urls.extend(str(u).strip() for u in parsed if u and str(u).strip())
                        continue
                except (json.JSONDecodeError, TypeError):
                    pass
            if "," in item:
                urls.extend(u.strip() for u in item.split(",") if u.strip())
            else:
                if item:
                    urls.append(item)
    elif isinstance(file_url_raw, str):
        stripped = file_url_raw.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    urls = [str(u).strip() for u in parsed if u and str(u).strip()]
            except (json.JSONDecodeError, TypeError):
                urls = [stripped]
        else:
            urls = [u.strip() for u in stripped.split(",") if u.strip()]
    else:
        return []

    seen = set()
    result = []
    for u in urls:
        u = u.strip()
        if u and u not in seen:
            seen.add(u)
            result.append(u)
    return result


async def _download_file_from_url(url: str, save_dir: str) -> str:
    """
    从 URL 下载文件并保存到临时目录。

    Returns:
        保存的文件绝对路径
    """
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    # 确定文件名
    file_name = _extract_filename_from_url(url)
    # 确保有后缀
    if "." not in file_name:
        # 尝试从 Content-Type 推断后缀
        content_type = resp.headers.get("content-type", "")
        _MIME_MAP = {
            "application/pdf": ".pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
            "application/msword": ".doc",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
            "text/plain": ".txt",
            "text/html": ".html",
            "text/markdown": ".md",
            "text/csv": ".csv",
            "image/gif": ".gif",
            "image/bmp": ".bmp",
            "image/webp": ".webp",
            "image/tiff": ".tif",
        }
        ext = _MIME_MAP.get(content_type.split(";")[0].strip(), ".bin")
        file_name += ext

    # 保存到临时目录
    file_path = os.path.join(save_dir, file_name)
    with open(file_path, "wb") as f:
        f.write(resp.content)

    logger.info(f"[file_chat] URL 文件下载完成: {url} -> {file_path} "
                f"({len(resp.content)} bytes)")
    return file_path


# ─── file_id 跨全库检索：遍历所有 Qdrant collection + ES index ───────────────

def _parse_file_id_list(file_id_raw: str) -> List[str]:
    """
    解析 file_id 参数，支持逗号分隔的多个 file_id。

    Args:
        file_id_raw: 原始 file_id 字符串，如 'id1,id2' 或 'id1'

    Returns:
        去空去重后的 file_id 列表
    """
    file_id_raw = file_id_raw.strip()
    if not file_id_raw:
        return []
    ids = [fid.strip() for fid in file_id_raw.split(",") if fid.strip()]
    # 去重保持顺序
    seen = set()
    result = []
    for fid in ids:
        if fid not in seen:
            seen.add(fid)
            result.append(fid)
    return result


def _retrieve_all_by_file_id(file_id: str, max_chars: int = 100000) -> dict:
    """
    根据 file_id 遍历所有 Qdrant collection 和 ES index，检索该 file_id 的全部段落。
    支持逗号分隔的多个 file_id（如 'id1,id2'），自动拆分后分别检索再合并结果。

    检索策略：
      1. Qdrant: 遍历 ALL_QDRANT_COLLECTIONS，每个 collection scroll 获取该 file_id 下所有 chunk
      2. ES: 遍历 ALL_ES_FATHER_INDICES + ALL_ES_FINE_INDICES，每个 index 查询该 file_id 下所有 chunk
      3. 合并去重后按 chunk 排序

    Args:
        file_id: 文件 ID（支持逗号分隔多个）
        max_chars: 最大截取字符数

    Returns:
        {
            "article": "合并后的完整文本",
            "file_name": "文件名",
            "content_length": 文本长度,
            "truncated": 是否被截断,
            "parse_method": "all_collections_retrieval",
            "chunk_count": 检索到的段落数,
            "sources": {"qdrant": {collection: count}, "es": {index: count}},
        }
    """
    # ── 解析多 file_id ──
    file_id_list = _parse_file_id_list(file_id)
    if not file_id_list:
        return {
            "article": "", "file_name": file_id, "content_length": 0,
            "truncated": False, "parse_method": "all_collections_retrieval",
            "chunk_count": 0, "sources": {"qdrant": {}, "es": {}},
            "error": f"file_id 为空或解析失败: '{file_id}'",
        }

    # 多个 file_id 时分别检索再合并
    if len(file_id_list) > 1:
        logger.info(f"[file_chat_all] 检测到多 file_id ({len(file_id_list)} 个): {file_id_list}")
        combined_chunks = []
        combined_sources = {"qdrant": {}, "es": {}}
        combined_file_name = ""
        for idx, fid in enumerate(file_id_list):
            single_result = _retrieve_single_file_id(fid, max_chars)
            single_article = single_result.get("article", "")
            if single_article.strip():
                combined_chunks.append(f"【文件 {idx+1}：{single_result.get('file_name', fid)}】\n{single_article}")
                if not combined_file_name:
                    combined_file_name = single_result.get("file_name", fid)
            # 合并 sources
            for k, v in single_result.get("sources", {}).get("qdrant", {}).items():
                combined_sources["qdrant"][k] = combined_sources["qdrant"].get(k, 0) + v
            for k, v in single_result.get("sources", {}).get("es", {}).items():
                combined_sources["es"][k] = combined_sources["es"].get(k, 0) + v

        if not combined_chunks:
            return {
                "article": "", "file_name": combined_file_name or file_id, "content_length": 0,
                "truncated": False, "parse_method": "all_collections_retrieval",
                "chunk_count": 0, "sources": combined_sources,
                "error": f"未找到 file_id={file_id} 对应的文档内容（已遍历全部 Qdrant collection 和 ES index）",
            }

        article = "\n\n---\n\n".join(combined_chunks)
        if len(article) > max_chars:
            article = article[:max_chars]
        return {
            "article": article,
            "file_name": combined_file_name or file_id,
            "content_length": len(article),
            "truncated": len(article) >= max_chars,
            "parse_method": "all_collections_retrieval",
            "chunk_count": len(combined_chunks),
            "sources": combined_sources,
        }

    # ── 单 file_id：原有逻辑 ──
    return _retrieve_single_file_id(file_id_list[0], max_chars)


def _retrieve_single_file_id(file_id: str, max_chars: int = 100000) -> dict:
    """
    根据单个 file_id 遍历所有 Qdrant collection 和 ES index，检索该 file_id 的全部段落。
    （由 _retrieve_all_by_file_id 调用，处理单个 file_id 的核心逻辑）
    """
    all_chunks = []  # list of (sort_key, text, source)
    file_name = ""
    sources = {"qdrant": {}, "es": {}}

    logger.info(f"[file_chat_all] 开始全库检索: file_id='{file_id}', "
                f"qdrant_collections={len(ALL_QDRANT_COLLECTIONS)}, "
                f"es_indices={len(ALL_ES_FATHER_INDICES) + len(ALL_ES_FINE_INDICES)} "
                f"(father={len(ALL_ES_FATHER_INDICES)}, fine={len(ALL_ES_FINE_INDICES)})")

    # ── 1. Qdrant: 遍历所有 collection（名称需追加维度后缀，如 _1024） ──
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import get_full_collection_name

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)

        for base_collection_name in ALL_QDRANT_COLLECTIONS:
            # 追加维度后缀（如 all_semantic_chunks_java_qa → all_semantic_chunks_java_qa_1024）
            collection_name = get_full_collection_name(base_collection_name)
            try:
                # 检查 collection 是否存在
                if not client.collection_exists(collection_name):
                    logger.info(f"[file_chat_all] Qdrant collection '{collection_name}' 不存在，跳过")
                    continue

                query_filter = Filter(
                    must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
                )

                offset = None
                collection_chunks = []
                while True:
                    points = client.scroll(
                        collection_name=collection_name,
                        scroll_filter=query_filter,
                        limit=100,
                        offset=offset,
                        with_payload=True,
                    )
                    if not points or not points[0]:
                        break
                    for pt in points[0]:
                        payload = pt.payload or {}
                        text = payload.get("content", "") or payload.get("text", "")
                        if text:
                            collection_chunks.append({
                                "text": text,
                                "chunk_index": payload.get("chunk_index", 0),
                                "doc_name": payload.get("doc_name", "") or payload.get("source_file", ""),
                            })
                    if len(points[0]) < 100:
                        break
                    offset = points[1]

                if collection_chunks:
                    collection_chunks.sort(key=lambda x: x.get("chunk_index", 0))
                    for c in collection_chunks:
                        all_chunks.append((c["chunk_index"], c["text"], f"qdrant:{collection_name}"))
                    sources["qdrant"][collection_name] = len(collection_chunks)
                    if not file_name:
                        file_name = collection_chunks[0].get("doc_name", "")
                    logger.info(f"[file_chat_all] Qdrant collection='{collection_name}': "
                                f"检索到 {len(collection_chunks)} 个段落 (file_id={file_id})")
                else:
                    logger.info(f"[file_chat_all] Qdrant collection='{collection_name}': 无结果 (file_id={file_id})")

            except Exception as e:
                logger.warning(f"[file_chat_all] Qdrant collection='{collection_name}' 检索失败: {e}")

        client.close()

    except Exception as e:
        logger.warning(f"[file_chat_all] Qdrant 连接/检索失败: {e}")

    # ── 2. ES: 遍历所有 father index + fine index ──
    try:
        from elasticsearch import Elasticsearch

        es_client = Elasticsearch([ES_HOST], request_timeout=30)

        all_es_indices = ALL_ES_FATHER_INDICES + ALL_ES_FINE_INDICES

        for es_index in all_es_indices:
            try:
                # 检查 index 是否存在
                if not es_client.indices.exists(index=es_index):
                    logger.info(f"[file_chat_all] ES index '{es_index}' 不存在，跳过")
                    continue

                # father index 用 chunk_id 排序，fine index 用 fine_chunk_id 排序
                is_fine = es_index in ALL_ES_FINE_INDICES
                sort_field = "fine_chunk_id" if is_fine else "chunk_id"

                es_query = {
                    "query": {"term": {"file_id": file_id}},
                    "size": 500,
                    "_source": ["chunk_id", "doc_name", "content_text", "summary", "fine_chunk_id"],
                    "sort": [{sort_field: {"order": "asc", "missing": "_last"}}]
                }

                logger.info(f"[file_chat_all] ES 请求: index='{es_index}', body={json.dumps(es_query, ensure_ascii=False)}")
                resp = es_client.search(index=es_index, body=es_query)
                hits = resp.get("hits", {}).get("hits", [])
                logger.info(f"[file_chat_all] ES 响应: index='{es_index}', total_hits={len(hits)}")

                index_chunks = []
                for hit in hits:
                    src = hit["_source"]
                    text = src.get("content_text", "") or src.get("summary", "")
                    if text:
                        index_chunks.append({
                            "text": text,
                            "chunk_id": src.get("chunk_id", "") or src.get("fine_chunk_id", ""),
                            "doc_name": src.get("doc_name", ""),
                        })
                    else:
                        logger.info(f"[file_chat_all] ES 文档无有效文本: index='{es_index}', "
                                    f"_id={hit.get('_id', '')}, _source_keys={list(src.keys())}")

                if index_chunks:
                    index_chunks.sort(key=lambda x: x.get("chunk_id", ""))
                    for c in index_chunks:
                        all_chunks.append((c["chunk_id"], c["text"], f"es:{es_index}"))
                    sources["es"][es_index] = len(index_chunks)
                    if not file_name:
                        file_name = index_chunks[0].get("doc_name", "")
                    logger.info(f"[file_chat_all] ES index='{es_index}': "
                                f"检索到 {len(index_chunks)} 个段落 (file_id={file_id})")
                else:
                    logger.info(f"[file_chat_all] ES index='{es_index}': 无结果 (file_id={file_id})")

            except Exception as e:
                logger.warning(f"[file_chat_all] ES index='{es_index}' 检索失败: {e}")

    except Exception as e:
        logger.warning(f"[file_chat_all] ES 连接/检索失败: {e}")

    # ── 3. 合并去重 ──
    if not all_chunks:
        logger.info(f"[file_chat_all] 全库检索结果为空: file_id='{file_id}', "
                    f"已遍历 qdrant={len(sources['qdrant'])} 个 collection, "
                    f"es={len(sources['es'])} 个 index, 均无匹配数据")
        return {
            "article": "",
            "file_name": file_name or file_id,
            "content_length": 0,
            "truncated": False,
            "parse_method": "all_collections_retrieval",
            "chunk_count": 0,
            "sources": sources,
            "error": f"未找到 file_id={file_id} 对应的文档内容（已遍历全部 Qdrant collection 和 ES index）",
        }

    # 按 text 去重（同一内容可能在不同 collection/index 中重复）
    seen_texts = set()
    unique_chunks = []
    for sort_key, text, source in all_chunks:
        if text not in seen_texts:
            seen_texts.add(text)
            unique_chunks.append((sort_key, text, source))

    # 按 sort_key 排序
    unique_chunks.sort(key=lambda x: str(x[0]))

    article = "\n\n".join(text for _, text, _ in unique_chunks)
    chunk_count = len(unique_chunks)

    # 截取过长内容
    truncated = False
    if len(article) > max_chars:
        article = article[:max_chars]
        truncated = True

    dedup_removed = len(all_chunks) - len(unique_chunks)
    logger.info(f"[file_chat_all] 合并完成: unique_chunks={chunk_count}, "
                f"total_before_dedup={len(all_chunks)}, dedup_removed={dedup_removed}, "
                f"article_len={len(article)}, truncated={truncated}")

    return {
        "article": article,
        "file_name": file_name or file_id,
        "content_length": len(article),
        "truncated": truncated,
        "parse_method": "all_collections_retrieval",
        "chunk_count": chunk_count,
        "sources": sources,
    }


async def _file_id_all_chat_stream_generator(
        file_id: str,
        query: str,
        max_chars: int = 100000,
):
    """
    通过 file_id 跨全库（所有 Qdrant collection + 所有 ES index）检索文档段落，
    合并去重后结合用户问题进行 LLM 问答。

    Yields:
        SSE 事件字符串
    """
    yield sse_event("start", {
        "status": "retrieving",
        "file_id": file_id,
        "mode": "all_collections_retrieval",
    })

    logger.info(f"[file_chat_all] 开始全库检索: file_id='{file_id}', query='{query[:60]}...'")

    import asyncio
    loop = asyncio.get_event_loop()
    retrieve_result = await loop.run_in_executor(
        None, _retrieve_all_by_file_id, file_id, max_chars
    )

    article = retrieve_result.get("article", "")
    file_name = retrieve_result.get("file_name", file_id)
    error = retrieve_result.get("error", "")
    sources = retrieve_result.get("sources", {})

    if not article.strip():
        logger.info(f"[file_chat_all] 检索内容为空，终止问答: file_id='{file_id}', error='{error}'")
        yield sse_event("error", {"message": error or "所有库中均未找到该文档的内容"})
        yield sse_event("done", {"status": "error"})
        return

    logger.info(f"[file_chat_all] 全库检索完成: file='{file_name}', "
                f"chunks={retrieve_result.get('chunk_count', 0)}, "
                f"article_len={retrieve_result.get('content_length', 0)}, "
                f"sources={sources}")

    yield sse_event("start", {
        "file_name": file_name,
        "file_id": file_id,
        "content_length": retrieve_result["content_length"],
        "truncated": retrieve_result["truncated"],
        "chunk_count": retrieve_result.get("chunk_count", 0),
        "parse_method": "all_collections_retrieval",
        "sources": sources,
    })

    system_msg = SYSTEM_PROMPT.format(file_name=file_name, file_content=article)
    async for event in _llm_stream_generator(system_msg, query):
        yield event


# ─── file_id 检索：从 Qdrant + ES 获取文档完整段落（单库，已有逻辑） ──────────

def _retrieve_content_by_file_id(file_id: str, max_chars: int = 100000) -> dict:
    """
    根据 file_id 从 Qdrant 和 ES 检索文档的全部段落，合并为完整文本。

    检索策略：
      1. Qdrant: scroll 获取该 file_id 下所有 chunk（按 chunk_index 排序）
      2. ES: 查询父块索引获取该 file_id 下所有父块（按 chunk_id 排序）
      3. 优先使用 ES 结果（结构化更好），Qdrant 作为补充

    Args:
        file_id: 文件 ID
        max_chars: 最大截取字符数

    Returns:
        {
            "article": "合并后的完整文本",
            "file_name": "文件名",
            "content_length": 文本长度,
            "truncated": 是否被截断,
            "parse_method": "qdrant_es_retrieval",
            "chunk_count": 检索到的段落数,
        }
    """
    all_chunks = []  # list of (chunk_index, text)
    file_name = ""

    # ── 1. Qdrant: scroll 获取所有 chunk ──
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import get_full_collection_name

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)
        collection_name = get_full_collection_name(QDRANT_COLLECTION_NAME)

        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )

        offset = None
        qdrant_chunks = []
        while True:
            points = client.scroll(
                collection_name=collection_name,
                scroll_filter=query_filter,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            if not points or not points[0]:
                break
            for pt in points[0]:
                payload = pt.payload or {}
                text = payload.get("content", "") or payload.get("text", "")
                if text:
                    qdrant_chunks.append({
                        "text": text,
                        "chunk_index": payload.get("chunk_index", 0),
                        "doc_name": payload.get("doc_name", "") or payload.get("source_file", ""),
                    })
            # 检查是否有更多页
            if len(points[0]) < 100:
                break
            offset = points[1]  # next page offset

        client.close()

        if qdrant_chunks:
            qdrant_chunks.sort(key=lambda x: x.get("chunk_index", 0))
            all_chunks.extend([(c["chunk_index"], c["text"]) for c in qdrant_chunks])
            file_name = qdrant_chunks[0].get("doc_name", "") or file_name
            logger.info(f"[file_chat_file_id] Qdrant 检索到 {len(qdrant_chunks)} 个段落 (file_id={file_id})")
        else:
            logger.info(f"[file_chat_file_id] Qdrant 无结果 (file_id={file_id})")

    except Exception as e:
        logger.warning(f"[file_chat_file_id] Qdrant 检索失败 (file_id={file_id}): {e}")

    # ── 2. ES: 查询父块索引 ──
    es_chunks = []
    try:
        from elasticsearch import Elasticsearch

        es_client = Elasticsearch([ES_HOST], request_timeout=30)

        es_query = {
            "query": {
                "term": {
                    "file_id": file_id
                }
            },
            "size": 500,
            "_source": ["chunk_id", "doc_name", "content_text", "summary"],
            "sort": [{"chunk_id": {"order": "asc"}}]
        }

        resp = es_client.search(index=ES_FATHER_INDEX, body=es_query)
        for hit in resp.get("hits", {}).get("hits", []):
            src = hit["_source"]
            text = src.get("content_text", "") or src.get("summary", "")
            if text:
                es_chunks.append({
                    "text": text,
                    "chunk_id": src.get("chunk_id", ""),
                    "doc_name": src.get("doc_name", ""),
                })

        if es_chunks:
            es_chunks.sort(key=lambda x: x.get("chunk_id", ""))
            # 如果 Qdrant 没有结果，使用 ES 的文件名
            if not file_name:
                file_name = es_chunks[0].get("doc_name", "") or file_name
            logger.info(f"[file_chat_file_id] ES 检索到 {len(es_chunks)} 个父块 (file_id={file_id})")
        else:
            logger.info(f"[file_chat_file_id] ES 无结果 (file_id={file_id})")

    except Exception as e:
        logger.warning(f"[file_chat_file_id] ES 检索失败 (file_id={file_id}): {e}")

    # ── 3. 合并结果 ──
    if not all_chunks and not es_chunks:
        return {
            "article": "",
            "file_name": file_name or file_id,
            "content_length": 0,
            "truncated": False,
            "parse_method": "qdrant_es_retrieval",
            "chunk_count": 0,
            "error": f"未找到 file_id={file_id} 对应的文档内容",
        }

    # 优先使用 ES 结果（结构化更好），Qdrant 作为补充
    if es_chunks:
        article = "\n\n".join(c["text"] for c in es_chunks)
        chunk_count = len(es_chunks)
    else:
        article = "\n\n".join(text for _, text in all_chunks)
        chunk_count = len(all_chunks)

    # 截取过长内容
    truncated = False
    if len(article) > max_chars:
        article = article[:max_chars]
        truncated = True

    return {
        "article": article,
        "file_name": file_name or file_id,
        "content_length": len(article),
        "truncated": truncated,
        "parse_method": "qdrant_es_retrieval",
        "chunk_count": chunk_count,
    }


async def _file_id_chat_stream_generator(
        file_id: str,
        query: str,
        max_chars: int = 100000,
):
    """
    通过 file_id 从知识库检索文档段落，结合用户问题进行 LLM 问答。

    流程：
      1. 根据 file_id 从 Qdrant + ES 检索全部文档段落
      2. 合并为完整文本
      3. 构建 prompt → 流式调用 LLM

    Args:
        file_id: 文件 ID
        query: 用户问题
        max_chars: 最大截取字符数

    Yields:
        SSE 事件字符串
    """
    # 发送检索中事件
    yield sse_event("start", {
        "status": "retrieving",
        "file_id": file_id,
        "mode": "file_id_retrieval",
    })

    logger.info(f"[file_chat_file_id] 开始检索: file_id='{file_id}', query='{query[:60]}...'")

    # 在线程池中执行同步检索，避免阻塞事件循环
    import asyncio
    loop = asyncio.get_event_loop()
    retrieve_result = await loop.run_in_executor(
        None, _retrieve_content_by_file_id, file_id, max_chars
    )

    article = retrieve_result.get("article", "")
    file_name = retrieve_result.get("file_name", file_id)
    error = retrieve_result.get("error", "")

    if not article.strip():
        yield sse_event("error", {"message": error or "知识库中未找到该文档的内容"})
        yield sse_event("done", {"status": "error"})
        return

    logger.info(f"[file_chat_file_id] 检索完成: file='{file_name}', "
                f"chunks={retrieve_result.get('chunk_count', 0)}, "
                f"article_len={retrieve_result.get('content_length', 0)}, "
                f"truncated={retrieve_result.get('truncated', False)}")

    # 发送检索完成事件
    yield sse_event("start", {
        "file_name": file_name,
        "file_id": file_id,
        "content_length": retrieve_result["content_length"],
        "truncated": retrieve_result["truncated"],
        "chunk_count": retrieve_result.get("chunk_count", 0),
        "parse_method": "qdrant_es_retrieval",
    })

    # 构建 prompt → 流式 LLM
    system_msg = SYSTEM_PROMPT.format(file_name=file_name, file_content=article)
    async for event in _llm_stream_generator(system_msg, query):
        yield event


# ─── SSE 事件辅助函数 ──────────────────────────────────────────────────────────

def sse_event(event: str, data: dict) -> str:
    """构造 SSE 事件字符串"""
    json_data = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {json_data}\n\n"


# ─── 流式问答生成器（核心） ─────────────────────────────────────────────────────

async def _llm_stream_generator(system_msg: str, query: str):
    """
    通用的 LLM 流式生成器。

    Args:
        system_msg: 系统 prompt（包含文件内容上下文）
        query: 用户问题

    Yields:
        SSE 事件字符串
    """
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query},
    ]

    full_response = ""
    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        logger.info(f"[file_chat] 调用 LLM: model={LLM_MODEL_NAME}")

        stream = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            stream=True,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                yield sse_event("answer", {
                    "content": content,
                    "done": False,
                })

    except Exception as e:
        logger.error(f"[file_chat] LLM 调用失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"LLM 调用失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    yield sse_event("done", {
        "status": "ok",
        "total_length": len(full_response),
    })
    logger.info(f"[file_chat] 问答完成: response_len={len(full_response)}")


async def file_chat_stream_generator(req: FileChatRequest):
    """
    文件内容问答 - 流式生成器（JSON 请求，已有文本内容）：
    1. 截取文件内容（防止超长）
    2. 构建 prompt
    3. 流式调用 LLM
    """
    query = req.query.strip()
    file_name = req.file_name or "未命名文件"
    file_content = req.file_content

    # 截取过长内容
    max_chars = req.max_content_chars or 100000
    truncated = False
    if len(file_content) > max_chars:
        file_content = file_content[:max_chars]
        truncated = True

    logger.info(f"[file_chat] 开始问答: query='{query[:80]}...', "
                f"file_name='{file_name}', content_len={len(file_content)}, truncated={truncated}")

    # 发送开始事件
    yield sse_event("start", {
        "file_name": file_name,
        "content_length": len(file_content),
        "truncated": truncated,
    })

    # 构建 prompt
    system_msg = SYSTEM_PROMPT.format(file_name=file_name, file_content=file_content)

    # 复用通用 LLM 流式生成器
    async for event in _llm_stream_generator(system_msg, query):
        yield event


async def _file_parse_and_stream(file_path: str, file_name: str, query: str, max_chars: int):
    """
    通用流程：VLM 多模态解析文件为纯文本 → 构建 prompt → 流式 LLM 问答。

    供 upload 和 url 端点复用。

    Args:
        file_path: 文件绝对路径
        file_name: 文件名
        query: 用户问题
        max_chars: 最大截取字符数

    Yields:
        SSE 事件字符串
    """
    # 解析文件为完整文章
    try:
        parse_result = _parse_file_to_article(file_path, file_name, max_chars)
    except Exception as e:
        logger.error(f"[file_chat] 文件解析失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"文件解析失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    article = parse_result["article"]

    if not article.strip():
        yield sse_event("error", {"message": "文件解析后内容为空"})
        yield sse_event("done", {"status": "error"})
        return

    logger.info(f"[file_chat] 文件解析完成: file='{file_name}', "
                f"method={parse_result['parse_method']}, "
                f"article_len={parse_result['content_length']}, "
                f"truncated={parse_result['truncated']}")

    # 发送开始事件
    yield sse_event("start", {
        "file_name": file_name,
        "content_length": parse_result["content_length"],
        "truncated": parse_result["truncated"],
        "parse_method": parse_result["parse_method"],
    })

    # 构建 prompt
    system_msg = SYSTEM_PROMPT.format(file_name=file_name, file_content=article)

    # 流式 LLM 生成
    async for event in _llm_stream_generator(system_msg, query):
        yield event


# ─── 多模态视觉识别（PDF → 图片 → VL 模型） ────────────────────────────────

def _pdf_to_page_images(pdf_path: str, dpi: int = 150, max_pages: int = 20) -> List[str]:
    """
    将 PDF 文件的每一页转换为 PNG 图片的 base64 字符串。

    使用 PyMuPDF (pymupdf) 进行转换，无需外部依赖。

    Args:
        pdf_path: PDF 文件绝对路径
        dpi: 渲染 DPI（越高越清晰，但 token 消耗越大）
        max_pages: 最大转换页数（防止超出模型多模态 token 限制）

    Returns:
        base64 编码的 PNG 图片列表
    """
    import pymupdf  # PyMuPDF

    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    pages_to_convert = min(total_pages, max_pages)

    if total_pages > max_pages:
        logger.warning(f"[file_chat_vision] PDF 共 {total_pages} 页，"
                       f"超过限制 {max_pages}，只转换前 {max_pages} 页")

    logger.info(f"[file_chat_vision] 开始转换 PDF 为图片: "
                f"{os.path.basename(pdf_path)}, "
                f"total_pages={total_pages}, convert={pages_to_convert}, dpi={dpi}")

    images_b64 = []
    for page_idx in range(pages_to_convert):
        page = doc[page_idx]
        # 渲染页面为像素图
        mat = pymupdf.Matrix(dpi / 72, dpi / 72)  # 72 DPI 是默认基准
        pix = page.get_pixmap(matrix=mat)

        # 转换为 PNG 字节并 base64 编码
        png_bytes = pix.tobytes("png")
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        images_b64.append(b64)

        logger.info(f"[file_chat_vision] 第 {page_idx + 1} 页: "
                    f"{pix.width}x{pix.height}px, {len(png_bytes)} bytes")

    doc.close()
    logger.info(f"[file_chat_vision] PDF 转图片完成: 共 {len(images_b64)} 页")
    return images_b64


def _image_file_to_base64(image_path: str) -> str:
    """将单个图片文件转换为 base64 字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


VISION_SYSTEM_PROMPT = """你是一个专业的文档视觉理解助手。用户将提供一份文档的页面图片，请你直接“看”这些图片内容来回答用户的问题。

要求：
1. 直接基于图片中可见的内容回答，不要编造图片中不存在的信息
2. 如果图片内容不足以回答问题，请明确说明
3. 注意图片中的文字、表格、图表、公式等所有信息
4. 回答时引用原文关键信息
5. 使用 Markdown 格式组织回答

---
文件名称：{file_name}
共提供 {page_count} 页图片，请仔细查看每一页的内容。
---
"""


async def _vision_stream_generator(
        file_path: str,
        file_name: str,
        query: str,
        dpi: int = 150,
        max_pages: int = 20,
):
    """
    多模态视觉流式生成器：
    1. 将 PDF/图片文件转换为页面图片
    2. 构建包含图片的多模态消息
    3. 调用 VL 模型流式生成回答

    Args:
        file_path: 文件路径（PDF 或图片）
        file_name: 文件名
        query: 用户问题
        dpi: 渲染 DPI
        max_pages: 最大页数

    Yields:
        SSE 事件字符串
    """
    ext = Path(file_path).suffix.lower()
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    # 发送处理中事件
    yield sse_event("start", {
        "status": "converting",
        "file_name": file_name,
        "mode": "vision",
    })

    # 将文件转换为图片列表
    images_b64 = []
    try:
        if ext == ".pdf":
            images_b64 = _pdf_to_page_images(file_path, dpi=dpi, max_pages=max_pages)
        elif ext in _IMAGE_EXTS:
            b64 = _image_file_to_base64(file_path)
            images_b64 = [b64]
        else:
            yield sse_event("error", {
                "message": f"多模态视觉模式不支持该文件格式: {ext}。"
                           f"支持: .pdf 和图片格式 {list(_IMAGE_EXTS)}"
            })
            yield sse_event("done", {"status": "error"})
            return
    except Exception as e:
        logger.error(f"[file_chat_vision] 图片转换失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"文件转图片失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    if not images_b64:
        yield sse_event("error", {"message": "文件转换后无图片内容"})
        yield sse_event("done", {"status": "error"})
        return

    page_count = len(images_b64)
    logger.info(f"[file_chat_vision] 准备调用 VL 模型: "
                f"file='{file_name}', pages={page_count}, model={VLM_MODEL_NAME}")

    # 发送开始事件
    yield sse_event("start", {
        "file_name": file_name,
        "page_count": page_count,
        "mode": "vision",
        "model": VLM_MODEL_NAME,
    })

    # 构建多模态消息
    # 系统 prompt
    system_msg = VISION_SYSTEM_PROMPT.format(
        file_name=file_name,
        page_count=page_count,
    )

    # 用户消息：包含所有页面图片 + 问题
    user_content = []
    for i, b64 in enumerate(images_b64):
        user_content.append({
            "type": "text",
            "text": f"[第 {i + 1} 页]",
        })
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    # 最后加上用户问题
    user_content.append({
        "type": "text",
        "text": f"\n请根据以上 {page_count} 页文档图片，回答以下问题：\n{query}",
    })

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_content},
    ]

    # 流式调用 VL 模型
    full_response = ""
    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        stream = client.chat.completions.create(
            model=VLM_MODEL_NAME,
            messages=messages,
            stream=True,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                yield sse_event("answer", {
                    "content": content,
                    "done": False,
                })

    except Exception as e:
        logger.error(f"[file_chat_vision] VL 模型调用失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"VL 模型调用失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    yield sse_event("done", {
        "status": "ok",
        "total_length": len(full_response),
        "page_count": page_count,
    })
    logger.info(f"[file_chat_vision] 视觉问答完成: "
                f"response_len={len(full_response)}, pages={page_count}")


# ─── VLM 多模态直接对话（文件→图片→VL模型直接看图回答） ────────────────────

async def _vlm_chat_stream_generator(
        file_path: str,
        file_name: str,
        query: str,
        dpi: int = VLM_IMAGE_DPI,
        max_pages: int = VLM_MAX_PAGES,
):
    """
    多模态直接对话流式生成器：
    文件 → llm_client.chat_file_with_vlm → VLM 直接看图 + 问题 → 流式回答

    与 _file_parse_and_stream 的区别：
    - _file_parse_and_stream: VLM 多模态解析为纯文本 → 文本 LLM
    - _vlm_chat_stream_generator: 文件转图片 → VLM 一步到位看图回答

    优势：
    - VLM 直接理解文档视觉内容（排版、图表、手写等），无需中间文本转换
    - 支持全格式（PDF/图片/Office/文本），由 llm_client 统一路由

    Yields:
        SSE 事件字符串
    """
    # 发送处理中事件
    yield sse_event("start", {
        "status": "parsing",
        "file_name": file_name,
        "mode": "vlm",
        "model": VLM_MODEL_NAME,
    })

    logger.info(f"[file_chat_vlm] 开始 VLM 对话: {file_name} "
                f"(dpi={dpi}, max_pages={max_pages}, query='{query[:60]}...')")

    try:
        # chat_file_with_vlm 返回 generator，yield {"type": "chunk"/"done"/"error", ...}
        vlm_gen = chat_file_with_vlm(
            file_path=file_path,
            query=query,
            dpi=dpi,
            max_pages=max_pages,
            stream=True,
        )

        for item in vlm_gen:
            item_type = item.get("type", "")
            if item_type == "chunk":
                yield sse_event("answer", {
                    "content": item["content"],
                    "done": False,
                })
            elif item_type == "done":
                yield sse_event("done", {
                    "status": "ok",
                    "total_length": item.get("total_length", 0),
                })
            elif item_type == "error":
                yield sse_event("error", {"message": item.get("message", "VLM 调用失败")})
                yield sse_event("done", {"status": "error"})
                return

    except FileNotFoundError as e:
        logger.error(f"[file_chat_vlm] 文件不存在: {e}")
        yield sse_event("error", {"message": f"文件不存在: {str(e)}"})
        yield sse_event("done", {"status": "error"})
    except ValueError as e:
        logger.error(f"[file_chat_vlm] 不支持的文件格式: {e}")
        yield sse_event("error", {"message": f"不支持的文件格式: {str(e)}"})
        yield sse_event("done", {"status": "error"})
    except Exception as e:
        logger.error(f"[file_chat_vlm] VLM 对话失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"VLM 对话失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    logger.info(f"[file_chat_vlm] VLM 对话完成: file='{file_name}'")


# ─── 路由接口 ──────────────────────────────────────────────────────────────────

@router.post("/chat/file-id-all", summary="根据 file_id 跨全库检索并问答（SSE 流式）", include_in_schema=True, deprecated=True)
async def file_chat_file_id_all(req: FileIdAllChatRequest):
    """
    **根据 file_id 跨全库检索并问答 - 流式接口（SSE）**

    根据 file_id 遍历所有 Qdrant collection 和所有 ES index，
    检索该 file_id 对应的全部 chunks/points，合并去重后通过 LLM 进行问答。

    **与 /chat/vlm 的 file_id 模式的区别：**
    - `/chat/vlm` 的 file_id 模式：只检索当前配置的单个 collection/index
    - 本接口：遍历 ALL_QDRANT_COLLECTIONS + ALL_ES_FATHER_INDICES + ALL_ES_FINE_INDICES

    **SSE 事件：**
    - `start`: 开始检索 / 检索完成（含 sources 统计）
    - `answer`: 流式文本块（增量）
    - `done`: 生成完成
    - `error`: 错误信息

    **请求示例：**
    ```json
    {
      "query": "这份文件的主要内容是什么？",
      "file_id": "abc123"
    }
    ```
    """
    async def event_stream():
        try:
            async for event in _file_id_all_chat_stream_generator(
                    req.file_id.strip(), req.query.strip(), max_chars=req.max_content_chars or 100000,
            ):
                yield event
        except Exception as e:
            logger.error(f"[file_chat_all] 全库检索问答失败: {e}", exc_info=True)
            yield sse_event("error", {"message": f"检索失败: {str(e)}"})
            yield sse_event("done", {"status": "error"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/stream", summary="文件内容问答（SSE 流式）【已废弃，请使用 /chat/vlm】", deprecated=True)
async def file_chat_stream(req: FileChatRequest):
    """
    **文件内容问答 - 流式接口（SSE）**

    用户提供文件完整文本内容和问题，直接通过大模型生成回答。

    **SSE 事件：**
    - `start`: 开始处理，返回文件名和内容长度
    - `answer`: 流式文本块（增量）
    - `done`: 生成完成
    - `error`: 错误信息

    **请求示例：**
    ```json
    {
      "query": "这份文件的主要内容是什么？",
      "file_content": "文件的完整文本内容...",
      "file_name": "合同.pdf"
    }
    ```
    """
    return StreamingResponse(
        file_chat_stream_generator(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat", summary="文件内容问答（非流式）【已废弃，请使用 /chat/vlm】", deprecated=True)
async def file_chat(req: FileChatRequest):
    """
    **文件内容问答 - 非流式接口**

    一次性返回完整回答。
    """
    query = req.query.strip()
    file_name = req.file_name or "未命名文件"
    file_content = req.file_content

    # 截取过长内容
    max_chars = req.max_content_chars or 100000
    truncated = False
    if len(file_content) > max_chars:
        file_content = file_content[:max_chars]
        truncated = True

    logger.info(f"[file_chat] 非流式问答: query='{query[:80]}...', "
                f"file_name='{file_name}', content_len={len(file_content)}, truncated={truncated}")

    system_msg = SYSTEM_PROMPT.format(file_name=file_name, file_content=file_content)

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query},
    ]

    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        full_text = response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"[file_chat] LLM 调用失败: {e}", exc_info=True)
        return {
            "code": 500,
            "message": f"LLM 调用失败: {str(e)}",
            "data": None,
        }

    return {
        "code": 200,
        "message": "ok",
        "data": {
            "answer": full_text,
            "file_name": file_name,
            "content_length": len(file_content),
            "truncated": truncated,
            "answer_length": len(full_text),
        },
    }


@router.post("/chat/upload", summary="上传文件并问答（SSE 流式）【已废弃，请使用 /chat/vlm】", deprecated=True)
async def file_chat_upload(
        query: str = Form(..., description="用户问题"),
        file: UploadFile = File(..., description="上传的文件（支持 pdf/docx/pptx/xlsx/txt/md 等）"),
        max_content_chars: int = Form(100000, description="最大内容截取字符数"),
        history: Optional[str] = Form("", description="历史会话记录（超过3000字时自动用大模型提取摘要）"),
):
    """
    **上传文件并问答 - 流式接口（SSE）**

    通过 multipart/form-data 上传文件，后端使用 VLM 多模态解析将文件转换为纯文本，
    然后结合用户问题通过 LLM 生成回答。

    **支持格式：** pdf / docx / doc / pptx / ppt / xlsx / csv / txt / md / html / 图片 等

    **请求示例（multipart/form-data）：**
    - `query`: "这份文件的主要内容是什么？"
    - `file`: 上传的文件
    - `max_content_chars`: 100000（可选）
    """
    # 创建临时目录保存上传文件
    temp_dir = tempfile.mkdtemp(prefix="filechat_upload_")

    try:
        # 保存上传文件到临时目录
        raw_bytes = await file.read()
        if not raw_bytes:
            return StreamingResponse(
                iter([sse_event("error", {"message": "文件内容为空"}),
                      sse_event("done", {"status": "error"})]),
                media_type="text/event-stream",
            )

        file_name = file.filename or "未命名文件"
        temp_file_path = os.path.join(temp_dir, file_name)
        with open(temp_file_path, "wb") as f:
            f.write(raw_bytes)

        logger.info(f"[file_chat] 文件上传: {file_name} ({len(raw_bytes)} bytes)")

        # 解析文件并流式问答
        async def event_stream():
            async for event in _file_parse_and_stream(temp_file_path, file_name, query, max_content_chars):
                yield event

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except Exception as e:
        logger.error(f"[file_chat] 上传处理失败: {e}", exc_info=True)
        return StreamingResponse(
            iter([sse_event("error", {"message": f"文件处理失败: {str(e)}"}),
                  sse_event("done", {"status": "error"})]),
            media_type="text/event-stream",
        )


@router.post("/chat/url", summary="通过 URL 下载文件并问答（SSE 流式）【已废弃，请使用 /chat/vlm】", deprecated=True)
async def file_chat_url(req: FileChatUrlRequest):
    """
    **通过 URL 下载文件并问答 - 流式接口（SSE）**

    通过 HTTP/HTTPS URL 下载文件，后端使用 VLM 多模态解析将文件转换为纯文本，
    然后结合用户问题通过 LLM 生成回答。

    **支持格式：** pdf / docx / doc / pptx / ppt / xlsx / csv / txt / md / html / 图片 等

    **请求示例：**
    ```json
    {
      "query": "这份报告的核心结论是什么？",
      "file_url": "https://example.com/report.pdf",
      "file_name": "report.pdf"
    }
    ```
    """
    query = req.query.strip()
    file_url = req.file_url.strip()
    file_name = req.file_name.strip() if req.file_name else ""
    max_chars = req.max_content_chars or 100000

    if not file_name:
        file_name = _extract_filename_from_url(file_url)

    # 创建临时目录
    temp_dir = tempfile.mkdtemp(prefix="filechat_url_")

    # 使用异步生成器包装整个流程
    async def event_stream():
        try:
            # 发送下载中事件
            yield sse_event("start", {
                "status": "downloading",
                "file_url": file_url,
                "file_name": file_name,
            })

            # 下载文件
            file_path = await _download_file_from_url(file_url, temp_dir)

            # 解析文件并流式问答
            async for event in _file_parse_and_stream(file_path, file_name, query, max_chars):
                yield event

        except httpx.HTTPStatusError as e:
            logger.error(f"[file_chat] URL 下载失败 (HTTP {e.response.status_code}): {file_url}")
            yield sse_event("error", {"message": f"文件下载失败: HTTP {e.response.status_code}"})
            yield sse_event("done", {"status": "error"})
        except Exception as e:
            logger.error(f"[file_chat] URL 处理失败: {e}", exc_info=True)
            yield sse_event("error", {"message": f"处理失败: {str(e)}"})
            yield sse_event("done", {"status": "error"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─── 组合上下文辅助函数（文件 + 网络搜索 + 会话OCR） ────────────────────────────

async def _query_session_ocr(session_id: str) -> str:
    """根据 session_id 查询数据库 t_qa_chat_attachment 表的全部 ocr_text 并拼接"""
    if not session_id or not session_id.strip():
        return ""
    try:
        from database import SessionLocal
        if SessionLocal is None:
            return ""
        from db.models import QaChatAttachment
        db = SessionLocal()
        try:
            records = db.query(QaChatAttachment).filter(
                QaChatAttachment.session_id == int(session_id.strip()),
                QaChatAttachment.is_deleted == 0,
            ).order_by(QaChatAttachment.create_time.asc()).all()
            ocr_texts = [r.ocr_text for r in records if r.ocr_text and r.ocr_text.strip()]
            if ocr_texts:
                combined = "\n\n".join(ocr_texts)
                logger.info(f"[combined] 查询到会话 OCR: session_id={session_id}, "
                            f"records={len(ocr_texts)}, chars={len(combined)}")
                return combined
            else:
                logger.info(f"[combined] 会话无 OCR 内容: session_id={session_id}")
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"[combined] 查询会话 OCR 失败: {e}")
    return ""


async def _combined_chat_stream_generator(
        file_content: str,
        file_name: str,
        web_results: List[Dict[str, Any]],
        ocr_text: str,
        query: str,
        history: str = "",
):
    """
    组合上下文流式生成器：
    将文件内容 + 网络搜索结果 + 会话OCR历史 合并为上下文，通过 LLM 进行问答。
    网络信息引用仿照 flow_agent 的 sup/sources 事件。

    Yields:
        SSE 事件字符串
    """
    # ── 构建上下文段落 ──
    context_parts = []

    if file_content and file_content.strip():
        context_parts.append(f"【文件内容 - {file_name}】\n{file_content}")

    if ocr_text and ocr_text.strip():
        context_parts.append(f"【历史用户上传文件解析内容】\n{ocr_text}")

    # 网络搜索上下文（带编号 [参考N：title]）
    index_to_source: Dict[int, Dict[str, Any]] = {}
    if web_results:
        web_context = build_web_context(web_results)
        if web_context:
            context_parts.append(f"【网络搜索结果】\n{web_context}")
        for idx, r in enumerate(web_results, 1):
            index_to_source[idx] = {
                "source_file": r["title"],
                "url": r["url"],
                "site_name": r["site_name"],
                "snippet": r["snippet"],
                "date_published": r["date_published"],
                "source_type": "web",
            }

    if not context_parts:
        yield sse_event("error", {"message": "无任何可用上下文（文件内容为空、网络搜索无结果、无历史OCR）"})
        yield sse_event("done", {"status": "error"})
        return

    context_sections = "\n\n---\n\n".join(context_parts)
    history_text = f"历史会话记录：{history[:3000]}\n\n---\n\n" if history and history.strip() else ""
    system_msg = COMBINED_SYSTEM_PROMPT.format(context_sections=context_sections, history=history_text)

    # 发送搜索结果事件
    if web_results:
        links = [{"title": r["title"], "url": r["url"], "snippet": r["snippet"],
                  "site_name": r["site_name"], "date_published": r["date_published"]}
                 for r in web_results]
        yield sse_event("search", {"links": links, "total": len(web_results)})

    yield sse_event("start", {
        "status": "generating",
        "has_file": bool(file_content and file_content.strip()),
        "file_name": file_name,
        "has_web": bool(web_results),
        "web_count": len(web_results),
        "has_ocr": bool(ocr_text and ocr_text.strip()),
        "context_length": len(context_sections),
    })

    # ── LLM 流式生成 + SupTagFilter 处理网络引用 ──
    _sup_filter = SupTagFilter()
    _renum: Dict[str, int] = {}
    _last_sup_num = ""
    _consecutive_sup_count = 0
    full_response = ""

    def _emit_sup(old_num: str) -> Optional[str]:
        nonlocal _last_sup_num, _consecutive_sup_count
        src_info = index_to_source.get(int(old_num) if str(old_num).isdigit() else -1)
        if not src_info:
            return None
        if old_num not in _renum:
            _renum[old_num] = len(_renum) + 1
        content = str(_renum[old_num])
        if content == _last_sup_num:
            _consecutive_sup_count += 1
            if _consecutive_sup_count > 2:
                return None
        else:
            _last_sup_num = content
            _consecutive_sup_count = 1
        return sse_event("sup", {
            "content": content,
            "file_index": content,
            "source_file": src_info["source_file"],
            "url": src_info["url"],
            "site_name": src_info.get("site_name", ""),
            "content_preview": src_info.get("snippet", ""),
            "source_type": "web",
        })

    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        stream = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": query},
            ],
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                if not (isinstance(token, str) and token):
                    continue
                for evt in _sup_filter.feed(token):
                    if evt["type"] == "text":
                        full_response += evt["content"]
                        yield sse_event("answer", {"content": evt["content"], "done": False})
                    elif evt["type"] == "sup":
                        sup_sse = _emit_sup(evt["content"])
                        if sup_sse:
                            yield sup_sse

    except Exception as e:
        logger.error(f"[combined_chat] LLM 调用失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"LLM 调用失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    # 冲刷缓冲区
    for evt in _sup_filter.flush():
        if evt["type"] == "text":
            full_response += evt["content"]
            yield sse_event("answer", {"content": evt["content"], "done": False})
        elif evt["type"] == "sup":
            sup_sse = _emit_sup(evt["content"])
            if sup_sse:
                yield sup_sse

    # sources 事件
    all_sources = []
    for _old, _new in sorted(_renum.items(), key=lambda kv: kv[1]):
        _info = index_to_source.get(int(_old), {})
        if _info:
            all_sources.append({
                "file_index": _new,
                "source_file": _info["source_file"],
                "source_type": "web",
                "url": _info["url"],
                "site_name": _info.get("site_name", ""),
                "date_published": _info.get("date_published", ""),
                "content_preview": _info.get("snippet", ""),
            })
    citations = [{"number": s["file_index"], "source_file": s["source_file"], "url": s["url"]}
                 for s in all_sources]
    yield sse_event("sources", {"sources": all_sources, "total_sources": len(all_sources), "citations": citations})

    yield sse_event("done", {
        "status": "ok",
        "total_length": len(full_response),
        "cited_sources": len(all_sources),
    })
    logger.info(f"[combined_chat] 完成: cited={len(citations)}, len={len(full_response)}")


@router.post("/chat/vlm", summary="多模态 VLM 问答（支持 file_id / 上传文件 / URL 下载 + 网络搜索，SSE 流式）", include_in_schema=True)
async def file_chat_vlm(
        query: str = Form(..., description="用户问题"),
        file: Optional[UploadFile] = File(None, description="上传的文件（与 file_url、file_id 三选一）"),
        file_url: Optional[List[str]] = Form(None, description="文件下载 URL，支持多个（与 file、file_id 三选一，多个 URL 用逗号分隔或传多个 file_url 参数）"),
        file_id: Optional[str] = Form(None, description="文件 ID（与 file、file_url 三选一，传了则从知识库检索已有文档段落）"),
        dpi: int = Form(150, description="PDF 渲染 DPI"),
        max_pages: int = Form(20, description="最大转换页数"),
        max_content_chars: int = Form(100000, description="最大内容截取字符数"),
        history: Optional[str] = Form("", description="历史会话记录（超过3000字时自动用大模型提取摘要）"),
        session_id: Optional[str] = Form("", description="会话 ID（用于查询历史 OCR 上下文）"),
        file_name: Optional[str] = Form("", description="文件名（可选，用于拼接到问答上下文；传入后优先于从 URL 提取的文件名）"),
):
    """
    **文件问答 + 网络搜索 - 流式接口（SSE）**

    同时查询文件内容和网络信息，合并上下文进行问答。
    如果 file_url 里没有值，则只根据网络信息及 session 历史 OCR 进行问答。

    **输入方式（优先级：file_id > file > file_url，均可不传）：**
    - `file_id`: 从知识库检索已入库文档的完整段落
    - `file`: 上传文件，通过 VLM 多模态解析
    - `file_url`: 通过 URL 下载文件，支持多个
    - 均不传时：仅使用网络搜索 + 会话历史 OCR 作为上下文

    **网络搜索：** 每次请求自动调用博查搜索引擎获取网页结果
    **会话 OCR：** 根据 session_id 查询历史 OCR 内容作为补充上下文
    **文件名：** 可选传入 `file_name`，用于拼接到问答上下文；URL 场景下传入后优先于从 URL 提取的文件名

    **请求示例 A（文件 + 网络）：**
    ```
    curl -X POST /api/file-chat/chat/vlm \
      -F "query=对比这份报告与最新行业动态" \
      -F "file_url=https://example.com/report.pdf" \
      -F "session_id=session_001"
    ```

    **请求示例 B（仅网络 + 历史OCR）：**
    ```
    curl -X POST /api/file-chat/chat/vlm \
      -F "query=今日香港天气如何" \
      -F "session_id=session_001"
    ```
    """
    # ── 参数解析 ──
    has_file_id = file_id is not None and file_id.strip()
    has_file = file is not None and file.filename
    url_list = _parse_url_list(file_url) if file_url else []
    has_url = len(url_list) > 0
    sid = session_id.strip() if session_id else ""
    custom_file_name = (file_name or "").strip()
    logger.info(f"[file_chat_vlm] 参数解析: has_file_id={bool(has_file_id)}, has_file={bool(has_file)}, "
                f"has_url={has_url}, session_id='{sid}', file_name='{custom_file_name}', query='{query[:60]}...'")

    # ── 统一流式生成器 ──
    async def unified_event_stream():
        file_content = ""
        file_name = "未命名文件"
        temp_dir = None

        # ══ 特殊分支：file_id 模式 —— 仅基于知识库文件内容问答，不走 OCR / 网络搜索 ══
        if has_file_id:
            yield sse_event("start", {"status": "retrieving", "file_id": file_id.strip(), "mode": "file_id"})
            try:
                import asyncio
                loop = asyncio.get_event_loop()
                retrieve_result = await loop.run_in_executor(
                    None, _retrieve_all_by_file_id, file_id.strip(), max_content_chars
                )
                file_content = retrieve_result.get("article", "")
                file_name = retrieve_result.get("file_name", file_id.strip())
                logger.info(f"[file_chat_vlm] file_id 检索完成: file='{file_name}', len={len(file_content)}")
            except Exception as e:
                logger.error(f"[file_chat_vlm] file_id 检索失败: {e}", exc_info=True)
                yield sse_event("error", {"message": f"检索失败: {str(e)}"})
                yield sse_event("done", {"status": "error"})
                return

            if not file_content or not file_content.strip():
                yield sse_event("error", {"message": "知识库文档内容为空"})
                yield sse_event("done", {"status": "error"})
                return

            # 仅文件内容问答（无网络搜索、无 OCR）
            async for event in _combined_chat_stream_generator(
                    file_content, file_name, [], "", query.strip(), history or "",
            ):
                yield event
            return

        # ══ Step 1: 先查询会话历史 OCR ══
        ocr_text = ""
        if sid:
            ocr_text = await _query_session_ocr(sid)
            if ocr_text:
                logger.info(f"[file_chat_vlm] 查询到历史 OCR: session_id='{sid}', chars={len(ocr_text)}")
                yield sse_event("search_progress", {"source": "ocr_history", "status": "found",
                                                   "chars": len(ocr_text)})
            else:
                logger.info(f"[file_chat_vlm] 无历史 OCR: session_id='{sid}'")

        has_ocr = bool(ocr_text and ocr_text.strip())

        # ══ Step 2: 获取文件内容（仅当无 OCR 历史时） ══
        # OCR 历史与文件处理二选一：有 OCR 则跳过文件处理
        if has_ocr:
            logger.info("[file_chat_vlm] 已有历史 OCR，跳过文件处理")
        elif has_file:
            # ── 分支 A：上传文件 ──
            temp_dir = tempfile.mkdtemp(prefix="filechat_vlm_combined_")
            try:
                raw_bytes = await file.read()
                if not raw_bytes:
                    yield sse_event("error", {"message": "文件内容为空"})
                    yield sse_event("done", {"status": "error"})
                    return
                file_name = file.filename or "未命名文件"
                file_path = os.path.join(temp_dir, file_name)
                with open(file_path, "wb") as f:
                    f.write(raw_bytes)
                logger.info(f"[file_chat_vlm] 文件上传: {file_name} ({len(raw_bytes)} bytes)")

                yield sse_event("start", {"status": "parsing", "file_name": file_name, "mode": "upload"})
                parse_result = _parse_file_to_article(file_path, file_name, max_content_chars, dpi=dpi, max_pages=max_pages)
                file_content = parse_result.get("article", "")
                logger.info(f"[file_chat_vlm] 文件解析完成: len={len(file_content)}")
            except Exception as e:
                logger.error(f"[file_chat_vlm] 文件上传/解析失败: {e}", exc_info=True)
                yield sse_event("error", {"message": f"文件处理失败: {str(e)}"})
                yield sse_event("done", {"status": "error"})
                return

        elif has_url:
            # ── 分支 B：URL 下载（单个或多个） ──
            temp_dir = tempfile.mkdtemp(prefix="filechat_vlm_combined_")
            try:
                yield sse_event("start", {"status": "downloading", "file_urls": url_list, "mode": "url"})
                file_sections = []
                file_names = []
                for idx, url in enumerate(url_list):
                    try:
                        # 优先使用传入的 file_name，未传时回退到从 URL 提取
                        if custom_file_name:
                            fn = custom_file_name if len(url_list) == 1 else f"{custom_file_name}-{idx + 1}"
                        else:
                            fn = _extract_filename_from_url(url)
                        fp = await _download_file_from_url(url, temp_dir)
                        parse_result = _parse_file_to_article(fp, fn, max_content_chars, dpi=dpi, max_pages=max_pages)
                        article = parse_result.get("article", "")
                        if article.strip():
                            file_sections.append(f"【文件 {idx+1}：{fn}】\n{article}")
                            file_names.append(fn)
                            logger.info(f"[file_chat_vlm] URL解析 [{idx+1}/{len(url_list)}]: {fn}, len={len(article)}")
                    except Exception as e:
                        logger.error(f"[file_chat_vlm] URL下载/解析失败 [{idx+1}]: {url}, error={e}")
                        yield sse_event("error", {"message": f"文件下载/解析失败 ({url}): {str(e)}", "file_index": idx})

                if file_sections:
                    combined = "\n\n---\n\n".join(file_sections)
                    if len(combined) > max_content_chars:
                        combined = combined[:max_content_chars]
                    file_content = combined
                    file_name = ", ".join(file_names) if file_names else "多文件"
                    logger.info(f"[file_chat_vlm] URL合并完成: files={len(file_names)}, total_len={len(file_content)}")
            except Exception as e:
                logger.error(f"[file_chat_vlm] URL处理失败: {e}", exc_info=True)
                yield sse_event("error", {"message": f"处理失败: {str(e)}"})
                yield sse_event("done", {"status": "error"})
                return
        else:
            # ── 无文件、无 OCR：仅网络问答模式 ──
            logger.info("[file_chat_vlm] 无文件、无 OCR，进入纯网络问答模式")

        # ══ Step 3: 网络搜索（基于用户问题 + 文件内容摘要） ══
        web_results = []
        # 构建搜索关键词：用户问题 + 文件/OCR 内容前1000字摘要
        doc_text = (file_content if (file_content and file_content.strip()) else "") or \
                   (ocr_text if (ocr_text and ocr_text.strip()) else "")
        if doc_text and doc_text.strip():
            doc_summary = doc_text.strip()[:1000]
            search_query = f"{query.strip()} {doc_summary}"
            logger.info(f"[file_chat_vlm] 网络搜索关键词: query='{query.strip()[:60]}...' + 文件摘要{len(doc_summary)}字")
        else:
            search_query = query.strip()
            logger.info(f"[file_chat_vlm] 无文件内容，仅基于用户问题搜索: '{query.strip()[:60]}...'")
        try:
            web_results = await _run_bocha_search(search_query)
            logger.info(f"[file_chat_vlm] 网络搜索完成: {len(web_results)} 条结果")
        except Exception as e:
            logger.warning(f"[file_chat_vlm] 网络搜索失败（非致命）: {e}")

        # ══ Step 4: 检查是否有可用上下文 ══
        has_file_content = bool(file_content and file_content.strip())
        has_web = bool(web_results)

        if not has_file_content and not has_ocr and not has_web:
            yield sse_event("error", {"message": "无任何可用上下文：文件内容为空、网络搜索无结果、无历史OCR"})
            yield sse_event("done", {"status": "error"})
            return

        logger.info(f"[file_chat_vlm] 上下文汇总: has_file={has_file_content}, "
                    f"has_ocr={has_ocr}, has_web={has_web}, web_count={len(web_results)}")

        # ══ Step 5: 组合上下文 LLM 问答 ══
        async for event in _combined_chat_stream_generator(
                file_content if has_file_content else "",
                file_name,
                web_results,
                ocr_text if has_ocr else "",
                query.strip(),
                history or "",
        ):
            yield event

    return StreamingResponse(
        unified_event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/token-estimate", summary="统计 URL 文档转图片后的 token 总数与 Qwen3.6-27B 上下文上限对比",
             include_in_schema=True)
async def chat_token_estimate(req: TokenEstimateUrlRequest):
    """
    **统计 URL 文档转图片后的 token 总数**

    下载所有 URL 对应的文档，将每页转为图片后估算 Qwen VL 模型消耗的 token 总数，
    并与 Qwen3.6-27B 最大上下文 token 数进行对比，判断是否超出限制。

    **支持格式：** pdf / jpg / jpeg / png / bmp / tif / tiff / webp

    **请求示例：**
    ```json
    {
      "urls": ["https://example.com/doc1.pdf", "https://example.com/doc2.pdf"],
      "dpi": 150,
      "max_pages": 30
    }
    ```

    **响应示例：**
    ```json
    {
      "code": 200,
      "data": {
        "total_tokens": 50000,
        "max_context_tokens": 131072,
        "within_limit": true,
        "exceed_ratio": "38.1%",
        "remaining_tokens": 81072,
        "file_count": 2,
        "total_pages": 20,
        "files": [...]
      }
    }
    ```
    """
    url_list = req.urls or []
    dpi = req.dpi or VLM_IMAGE_DPI
    max_pages = req.max_pages or VLM_MAX_PAGES

    logger.info(f"[token_estimate] 开始估算: urls={url_list}, dpi={dpi}, max_pages={max_pages}")

    # 解析 URL 列表（兼容逗号分隔等多种格式）
    parsed_urls = _parse_url_list(url_list)
    if not parsed_urls:
        return {"code": 400, "message": "URL 列表为空或解析失败", "data": None}

    temp_dir = tempfile.mkdtemp(prefix="token_estimate_")
    _IMAGE_EXTS_LOCAL = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    file_results = []
    total_tokens = 0
    total_bytes = 0
    total_pages = 0
    errors = []

    for idx, url in enumerate(parsed_urls):
        try:
            file_name = _extract_filename_from_url(url)
            file_path = await _download_file_from_url(url, temp_dir)
            ext = Path(file_path).suffix.lower()

            if ext == ".pdf":
                result = _estimate_pdf_token_info(file_path, dpi=dpi, max_pages=max_pages)
            elif ext in _IMAGE_EXTS_LOCAL:
                result = _estimate_image_file_token_info(file_path)
            else:
                error_msg = f"不支持的文件格式: {ext}，支持: pdf, {sorted(_IMAGE_EXTS_LOCAL)}"
                errors.append({"url": url, "error": error_msg})
                file_results.append({
                    "url": url,
                    "file_name": file_name,
                    "status": "unsupported_format",
                    "error": error_msg,
                })
                continue

            if result.get("error"):
                errors.append({"url": url, "error": result["error"]})
                file_results.append({
                    "url": url,
                    "file_name": result["file_name"],
                    "status": "error",
                    "error": result["error"],
                })
            else:
                total_tokens += result["total_tokens"]
                total_bytes += result["total_bytes"]
                total_pages += result["pages_to_convert"]
                file_results.append({
                    "url": url,
                    "file_name": result["file_name"],
                    "file_format": result["file_format"],
                    "status": "ok",
                    "total_pages": result["total_pages"],
                    "pages_converted": result["pages_to_convert"],
                    "total_tokens": result["total_tokens"],
                    "total_bytes": result["total_bytes"],
                    "page_details": result["page_details"],
                })

        except Exception as e:
            logger.error(f"[token_estimate] 文件处理失败 [{idx+1}]: {url}, error={e}")
            errors.append({"url": url, "error": str(e)})
            file_results.append({
                "url": url,
                "file_name": _extract_filename_from_url(url),
                "status": "error",
                "error": str(e),
            })

    max_context = QWEN_VL_MAX_CONTEXT_TOKENS
    within_limit = total_tokens <= max_context
    exceed_ratio = f"{(total_tokens / max_context * 100):.1f}%" if max_context > 0 else "N/A"
    remaining = max_context - total_tokens

    response_data = {
        "total_tokens": total_tokens,
        "max_context_tokens": max_context,
        "within_limit": within_limit,
        "exceed_ratio": exceed_ratio,
        "remaining_tokens": remaining,
        "file_count": len(parsed_urls),
        "total_pages": total_pages,
        "total_bytes": total_bytes,
        "model": VLM_MODEL_NAME,
        "dpi": dpi,
        "max_pages_per_file": max_pages,
        "files": file_results,
    }
    if errors:
        response_data["errors"] = errors

    logger.info(f"[token_estimate] 估算完成: files={len(parsed_urls)}, "
                f"total_tokens={total_tokens}, max={max_context}, "
                f"within_limit={within_limit}")

    return {"code": 200, "message": "ok", "data": response_data}


@router.post("/chat/ocr", summary="多模态 VLM OCR 文字提取（通过 URL 下载文件，返回原文文字信息）",
             include_in_schema=True)
async def chat_ocr(req: VlmOcrRequest):
    """
    **多模态 VLM OCR 文字提取**

    通过 URL 下载文件，使用 VLM 多模态模型（Qwen3.6-27B）将文档每页转为图片后
    进行视觉 OCR 识别，返回提取的原文文字信息（结构化 JSON + 纯文本）。

    支持格式：pdf / jpg / jpeg / png / bmp / tif / tiff / webp / docx / pptx / xlsx / txt 等

    **请求示例：**
    ```json
    {
      "file_urls": ["https://example.com/doc1.pdf", "https://example.com/doc2.pdf"],
      "dpi": 150,
      "max_pages": 30
    }
    ```

    **响应示例：**
    ```json
    {
      "code": 200,
      "data": {
        "file_count": 1,
        "total_chars": 5000,
        "files": [
          {
            "url": "https://example.com/doc1.pdf",
            "file_name": "doc1.pdf",
            "status": "ok",
            "plain_text": "提取的全部纯文本...",
            "elements": [
              {"type": "title", "content": "标题", "page": 1, "level": 1},
              {"type": "paragraph", "content": "段落内容", "page": 1},
              {"type": "table", "content": "<table>...</table>", "page": 2}
            ],
            "file_type": "pdf",
            "total_pages": 10,
            "page_images_count": 10,
            "element_count": 25,
            "parse_time_ms": 3500,
            "vlm_model": "Qwen3.6-27B-FP8"
          }
        ]
      }
    }
    ```
    """
    url_list = req.file_urls or []
    dpi = req.dpi or VLM_IMAGE_DPI
    max_pages = req.max_pages or VLM_MAX_PAGES
    session_id = req.session_id.strip() if req.session_id else str(uuid.uuid4())

    logger.info(f"[ocr] 开始 OCR 提取: session_id={session_id}, "
                f"urls={url_list}, dpi={dpi}, max_pages={max_pages}")

    # 解析 URL 列表（兼容逗号分隔等多种格式）
    parsed_urls = _parse_url_list(url_list)
    if not parsed_urls:
        return {"code": 400, "message": "URL 列表为空或解析失败", "data": None}

    # ── 1. 查询数据库 history 表的 ocr 列 ──
    history_ocr_text = ""
    history_source = "none"
    try:
        from database import SessionLocal
        if SessionLocal is not None:
            from db.models import ChatHistory
            db = SessionLocal()
            try:
                history_record = db.query(ChatHistory).filter(
                    ChatHistory.session_id == session_id
                ).order_by(ChatHistory.created_at.desc()).first()
                if history_record and history_record.ocr and history_record.ocr.strip():
                    history_ocr_text = history_record.ocr
                    history_source = "db"
                    logger.info(f"[ocr] 从数据库读取到 OCR 内容: session_id={session_id}, "
                                f"chars={len(history_ocr_text)}")
                else:
                    logger.info(f"[ocr] 数据库中无 OCR 内容: session_id={session_id}")
            finally:
                db.close()
        else:
            logger.info(f"[ocr] 数据库未连接，跳过历史查询")
    except Exception as e:
        logger.warning(f"[ocr] 查询历史 OCR 失败: {e}")

    # ── 2. 如果 ocr 有值，直接返回 ──
    if history_ocr_text:
        response_data = {
            "session_id": session_id,
            "source": "history_db",
            "ocr_text": history_ocr_text,
            "total_chars": len(history_ocr_text),
            "files": [],
        }
        logger.info(f"[ocr] 直接返回历史 OCR: session_id={session_id}, "
                    f"chars={len(history_ocr_text)}")
        return {"code": 200, "message": "ok", "data": response_data}

    # ── 3. ocr 没有值，重新多模态识别 file_url 里的文件 ──
    logger.info(f"[ocr] OCR 内容为空，开始多模态识别: urls={parsed_urls}")

    temp_dir = tempfile.mkdtemp(prefix="ocr_extract_")

    file_results = []
    total_chars = 0
    total_pages = 0

    for idx, url in enumerate(parsed_urls):
        try:
            file_name = _extract_filename_from_url(url)
            file_path = await _download_file_from_url(url, temp_dir)

            logger.info(f"[ocr] 开始解析 [{idx+1}/{len(parsed_urls)}]: "
                        f"{file_name} (dpi={dpi}, max_pages={max_pages})")

            # 使用 VLM 多模态解析提取文字
            vlm_result = parse_file_with_vlm(
                file_path=file_path,
                dpi=dpi,
                max_pages=max_pages,
            )

            plain_text = vlm_result.get("plain_text", "")
            elements = vlm_result.get("elements", [])
            page_count = vlm_result.get("page_images_count", 0)
            parse_time = vlm_result.get("parse_time_ms", 0)

            total_chars += len(plain_text)
            total_pages += page_count

            file_results.append({
                "url": url,
                "file_name": file_name,
                "status": "ok",
                "plain_text": plain_text,
                "elements": elements,
                "file_type": vlm_result.get("file_type", ""),
                "total_pages": vlm_result.get("total_pages", 0),
                "page_images_count": page_count,
                "element_count": len(elements),
                "parse_time_ms": parse_time,
                "vlm_model": vlm_result.get("vlm_model", VLM_MODEL_NAME),
            })

            logger.info(f"[ocr] 解析完成 [{idx+1}/{len(parsed_urls)}]: "
                        f"{file_name}, chars={len(plain_text)}, "
                        f"elements={len(elements)}, pages={page_count}, "
                        f"耗时={parse_time}ms")

        except Exception as e:
            logger.error(f"[ocr] 文件处理失败 [{idx+1}]: {url}, error={e}", exc_info=True)
            file_results.append({
                "url": url,
                "file_name": _extract_filename_from_url(url),
                "status": "error",
                "error": str(e),
                "plain_text": "",
                "elements": [],
            })

    # 合并所有文件的 plain_text 作为 ocr_text
    combined_ocr_text = "\n\n".join(
        fr["plain_text"] for fr in file_results if fr.get("status") == "ok" and fr.get("plain_text")
    )

    response_data = {
        "session_id": session_id,
        "source": "vlm_extract",
        "ocr_text": combined_ocr_text,
        "file_count": len(parsed_urls),
        "total_chars": total_chars,
        "total_pages": total_pages,
        "dpi": dpi,
        "max_pages_per_file": max_pages,
        "files": file_results,
    }

    logger.info(f"[ocr] 多模态识别完成: session_id={session_id}, "
                f"files={len(parsed_urls)}, "
                f"total_chars={total_chars}, total_pages={total_pages}")

    return {"code": 200, "message": "ok", "data": response_data}


@router.post("/chat/vision", summary="多模态视觉问答（上传 PDF/图片，VL 模型直接识别）", include_in_schema=False)
async def file_chat_vision(
        query: str = Form(..., description="用户问题"),
        file: UploadFile = File(..., description="上传的 PDF 或图片文件"),
        dpi: int = Form(150, description="PDF 渲染 DPI（越高越清晰，但 token 消耗越大）"),
        max_pages: int = Form(20, description="最大转换页数"),
        history: Optional[str] = Form("", description="历史会话记录（超过3000字时自动用大模型提取摘要）"),
):
    """
    **多模态视觉问答 - 流式接口（SSE）**

    将 PDF 的每一页渲染为图片，直接发送给多模态 VL 模型（如 Qwen2.5-VL）进行视觉理解。
    无需经过文本解析器，模型直接“看”文档的排版、表格、图表、公式等内容。

    **支持格式：** .pdf / .jpg / .jpeg / .png / .bmp / .tif / .tiff / .webp

    **与 /chat/upload 的区别：**
    - `/chat/upload`: 文件 → VLM 多模态解析为纯文本 → 文本 LLM 回答
    - `/chat/vision`:  文件 → 转为页面图片 → 多模态 VL 模型直接视觉理解

    **请求示例（multipart/form-data）：**
    - `query`: "这份报告中图表展示了什么趋势？"
    - `file`: 上传的 PDF 文件
    - `dpi`: 150（可选，默认 150）
    - `max_pages`: 20（可选，默认 20 页）

    **注意：** 需要部署多模态 VL 模型（如 Qwen2.5-VL），
    通过环境变量 `VLM_MODEL_NAME` 配置模型名称。
    """
    temp_dir = tempfile.mkdtemp(prefix="filechat_vision_")

    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return StreamingResponse(
                iter([sse_event("error", {"message": "文件内容为空"}),
                      sse_event("done", {"status": "error"})]),
                media_type="text/event-stream",
            )

        file_name = file.filename or "未命名文件"
        temp_file_path = os.path.join(temp_dir, file_name)
        with open(temp_file_path, "wb") as f:
            f.write(raw_bytes)

        logger.info(f"[file_chat_vision] 文件上传: {file_name} "
                    f"({len(raw_bytes)} bytes, dpi={dpi}, max_pages={max_pages})")

        async def event_stream():
            async for event in _vision_stream_generator(
                    temp_file_path, file_name, query, dpi=dpi, max_pages=max_pages
            ):
                yield event

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except Exception as e:
        logger.error(f"[file_chat_vision] 处理失败: {e}", exc_info=True)
        return StreamingResponse(
            iter([sse_event("error", {"message": f"文件处理失败: {str(e)}"}),
                  sse_event("done", {"status": "error"})]),
            media_type="text/event-stream",
        )


# ─── 网络搜索问答 ─────────────────────────────────────────────────────────────

async def web_search_stream_generator(req: WebSearchChatRequest):
    """
    网络搜索问答 SSE 流式生成器：
    1. 调用博查搜索引擎获取网页结果
    2. 将搜索结果拼接为上下文
    3. LLM 流式生成带 <sup>N</sup> 引用的回答
    4. 仿照 flow_agent 的方式发射 sup/sources 事件

    Yields:
        SSE 事件字符串
    """
    start_time = time.perf_counter()
    query = req.query.strip()

    yield sse_event("start", {"status": "searching", "query": query})
    logger.info(f"[web_search] 开始网络搜索: query='{query[:80]}...'")

    # ── 1. 博查网络搜索 ──
    try:
        search_results = await _run_bocha_search(query, req.count, req.freshness)
    except Exception as e:
        logger.error(f"[web_search] 博查搜索失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"网络搜索失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    search_elapsed = round(time.perf_counter() - start_time, 2)
    logger.info(f"[web_search] 博查搜索完成: {len(search_results)} 条结果, 耗时={search_elapsed}s")

    # 发送搜索事件（网页列表）
    links = [{
        "title": r["title"],
        "url": r["url"],
        "snippet": r["snippet"],
        "site_name": r["site_name"],
        "date_published": r["date_published"],
    } for r in search_results]
    yield sse_event("search", {"links": links, "total": len(search_results)})

    # 搜索结果为空
    if not search_results:
        yield sse_event("answer", {"content": f"未搜索到与「{query}」相关的网页内容，请尝试更换关键词后重试。", "done": True})
        yield sse_event("sources", {"sources": [], "total_sources": 0})
        yield sse_event("done", {"status": "ok", "total_length": 0})
        return

    # ── 2. 构建上下文 + 编号映射 ──
    # 参考编号 → 网页来源（仿照 flow_agent 的 _index_to_source）
    index_to_source: Dict[int, Dict[str, Any]] = {}
    for idx, r in enumerate(search_results, 1):
        index_to_source[idx] = {
            "source_file": r["title"],
            "url": r["url"],
            "site_name": r["site_name"],
            "snippet": r["snippet"],
            "date_published": r["date_published"],
            "source_type": "web",
        }

    context = build_web_context(search_results)
    if not context:
        yield sse_event("answer", {"content": f"搜索到的网页均无有效内容，无法回答「{query}」。", "done": True})
        yield sse_event("sources", {"sources": [], "total_sources": 0})
        yield sse_event("done", {"status": "ok", "total_length": 0})
        return

    history_text = f"历史会话记录：{req.history[:3000]}\n\n---\n\n" if req.history and req.history.strip() else ""
    system_msg = WEB_SEARCH_SYSTEM_PROMPT.format(context=context, history=history_text)
    logger.info(f"[web_search] 开始生成回答，上下文长度: {len(context)}")

    yield sse_event("start", {
        "status": "generating",
        "search_results": len(search_results),
        "context_length": len(context),
    })

    # ── 3. LLM 流式生成 + SupTagFilter 处理引用 ──
    _sup_filter = SupTagFilter()
    # 旧编号 → 新编号（按答案中首次出现顺序 1..K 重编号）
    _renum: Dict[str, int] = {}
    _last_sup_num = ""
    _consecutive_sup_count = 0
    full_response = ""

    def _emit_sup(old_num: str) -> Optional[str]:
        """sup 事件发射：旧编号→新编号重映射 + 连续同源去重"""
        nonlocal _last_sup_num, _consecutive_sup_count
        src_info = index_to_source.get(int(old_num) if str(old_num).isdigit() else -1)
        if not src_info:
            logger.warning(f"[web_search] 引用编号 {old_num} 未匹配到来源，跳过")
            return None
        if old_num not in _renum:
            _renum[old_num] = len(_renum) + 1
        content = str(_renum[old_num])
        if content == _last_sup_num:
            _consecutive_sup_count += 1
            if _consecutive_sup_count > 2:
                return None  # 连续同一来源第 3 次起不再发射
        else:
            _last_sup_num = content
            _consecutive_sup_count = 1
        return sse_event("sup", {
            "content": content,
            "file_index": content,
            "source_file": src_info["source_file"],
            "url": src_info["url"],
            "site_name": src_info.get("site_name", ""),
            "content_preview": src_info.get("snippet", ""),
            "source_type": "web",
        })

    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        stream = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": query},
            ],
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                if not (isinstance(token, str) and token):
                    continue
                # 通过 SupTagFilter 分离干净文本与 <sup> 引用
                for evt in _sup_filter.feed(token):
                    if evt["type"] == "text":
                        full_response += evt["content"]
                        yield sse_event("answer", {"content": evt["content"], "done": False})
                    elif evt["type"] == "sup":
                        sup_sse = _emit_sup(evt["content"])
                        if sup_sse:
                            yield sup_sse

    except Exception as e:
        logger.error(f"[web_search] LLM 调用失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"LLM 调用失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    # 冲刷过滤器缓冲区
    for evt in _sup_filter.flush():
        if evt["type"] == "text":
            full_response += evt["content"]
            yield sse_event("answer", {"content": evt["content"], "done": False})
        elif evt["type"] == "sup":
            sup_sse = _emit_sup(evt["content"])
            if sup_sse:
                yield sup_sse

    logger.info(f"[web_search] 生成完成: 引用={_sup_filter.citations}, 答案长度={len(full_response)}")

    # ── 4. sources 事件（只发被引用的网页，按新编号 1..K） ──
    all_sources = []
    for _old, _new in sorted(_renum.items(), key=lambda kv: kv[1]):
        _info = index_to_source.get(int(_old), {})
        if _info:
            all_sources.append({
                "file_index": _new,
                "source_file": _info["source_file"],
                "source_type": "web",
                "url": _info["url"],
                "site_name": _info.get("site_name", ""),
                "date_published": _info.get("date_published", ""),
                "content_preview": _info.get("snippet", ""),
            })

    citations = [{"number": s["file_index"], "source_file": s["source_file"], "url": s["url"]}
                 for s in all_sources]
    yield sse_event("sources", {"sources": all_sources, "total_sources": len(all_sources), "citations": citations})

    total_s = round(time.perf_counter() - start_time, 2)
    yield sse_event("done", {
        "status": "ok",
        "total_length": len(full_response),
        "search_results": len(search_results),
        "cited_sources": len(all_sources),
        "total_seconds": total_s,
    })
    logger.info(f"[web_search] 完成: 引用={len(citations)}, 来源={len(all_sources)}, 总耗时={total_s}s")


async def _run_bocha_search(query: str, count: int = 10, freshness: str = "noLimit") -> List[Dict[str, Any]]:
    """在线程池中执行同步的博查搜索调用"""
    import asyncio
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None, bocha_web_search, query, count, freshness
    )
    return results


@router.post("/chat/web-search", summary="网络搜索问答（博查搜索 + SSE 流式 + 网页引用）", deprecated=True)
async def web_search_chat_stream(req: WebSearchChatRequest):
    """
    **网络搜索问答流式接口（SSE）**

    收到查询后调用博查（BochaAI）搜索引擎获取网页结果，
    基于搜索结果生成回答，引用角标对应参考网页链接。

    **流程：**
    1. 调用博查网络搜索，获取网页 title/url/snippet/摘要
    2. 将搜索结果拼接为带编号的上下文
    3. LLM 流式生成带 `<sup>N</sup>` 引用的回答
    4. 仿照 flow_agent 的方式发射 sup/sources 事件

    **SSE 事件协议：**
    - `start`   → 开始搜索 / 开始生成
    - `search`  → 网页列表 links（title/url/snippet/site_name）
    - `answer`  → 流式回答文本（不含引用标签的干净文本）
    - `sup`     → 引用角标（含 url 字段，即参考网页链接）
    - `sources` → 被引用网页列表（含 url，回答结束后）
    - `done`    → 完成
    - `error`   → 错误

    **请求示例：**
    ```json
    {
      "query": "今日香港天气如何",
      "count": 10,
      "freshness": "oneDay"
    }
    ```
    """
    return StreamingResponse(
        web_search_stream_generator(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
