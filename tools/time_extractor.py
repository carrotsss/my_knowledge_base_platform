"""
time_extractor.py - 文档时间提取工具

从文件名或文件内容中提取文档相关的时间信息。

策略：
  1. 优先从文件名中正则提取日期（快速、无成本）
  2. 文件名无日期时，使用多模态 VLM 模型分析文件首页图片提取时间
  3. VLM 失败时回退到 LLM 分析文本内容提取时间
"""

import re
import os
import json
import logging
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)


# ===================== 【文件名正则提取】 =====================

# 常见日期模式（按优先级排列）
_DATE_PATTERNS = [
    # 2024年03月15日 / 2024年3月15日
    (r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日', '%Y-%m-%d'),
    # 2024-03-15 / 2024/03/15
    (r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})', '%Y-%m-%d'),
    # 20240315 (8位连续数字)
    (r'(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)', '%Y-%m-%d'),
    # 2024.03.15
    (r'(\d{4})\.(\d{1,2})\.(\d{1,2})', '%Y-%m-%d'),
    # 2024年03月 / 2024年3月 (只有年月)
    (r'(\d{4})\s*年\s*(\d{1,2})\s*月', '%Y-%m'),
    # 202403 (6位年月)
    (r'(?<!\d)(\d{4})(\d{2})(?!\d)', '%Y-%m'),
    # 2024年
    (r'(\d{4})\s*年', '%Y'),
]


def extract_time_from_filename(filename: str) -> Optional[str]:
    """
    从文件名中提取日期。

    Args:
        filename: 文件名（含或不含路径均可）

    Returns:
        日期字符串（如 "2024-03-15"、"2024-03"、"2024"），未找到返回 None
    """
    basename = os.path.basename(filename)

    for pattern, fmt in _DATE_PATTERNS:
        match = re.search(pattern, basename)
        if match:
            groups = match.groups()
            try:
                if len(groups) == 3:
                    year, month, day = groups
                    return f"{year}-{int(month):02d}-{int(day):02d}"
                elif len(groups) == 2:
                    year, month = groups
                    return f"{year}-{int(month):02d}"
                elif len(groups) == 1:
                    return groups[0]
            except (ValueError, IndexError):
                continue

    return None


# ===================== 【VLM 多模态提取】 =====================

_VLM_TIME_PROMPT = """请仔细观察这张文档页面图片，提取文档中明确标注的日期/时间信息（如发文日期、发布日期、签署日期等）。

要求：
1. 只提取文档中明确标注的日期，不要猜测
2. 优先提取正式的发文日期或签署日期
3. 如果有多个日期，优先提取最早的（通常是发文日期）
4. 返回 JSON 格式，不要包含其他文本

返回格式：
{"date": "YYYY-MM-DD 或 YYYY-MM 或 YYYY", "source": "日期来源说明"}
如果未找到日期，返回：{"date": null, "source": "未找到日期信息"}"""


def _extract_time_with_vlm(file_path: str) -> Optional[str]:
    """
    使用多模态 VLM 模型分析文件首页图片提取时间。

    支持 PDF（渲染首页为图片）和图片文件（直接发送）。

    Args:
        file_path: 文件绝对路径

    Returns:
        日期字符串，未找到或失败返回 None
    """
    ext = Path(file_path).suffix.lower()
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}

    try:
        from rag.llm_client import encode_image_to_base64

        # 构建图片 base64 列表
        images_b64 = []

        if ext == ".pdf":
            # PDF: 渲染第一页为图片
            try:
                import pymupdf
                doc = pymupdf.open(file_path)
                if len(doc) > 0:
                    page = doc[0]
                    pix = page.get_pixmap(dpi=150)
                    img_bytes = pix.tobytes("png")
                    import base64
                    images_b64.append(base64.b64encode(img_bytes).decode("utf-8"))
                doc.close()
            except Exception as e:
                logger.warning(f"[时间提取] PDF 转图片失败: {e}")
                return None

        elif ext in image_exts:
            # 图片文件: 直接编码
            images_b64.append(encode_image_to_base64(file_path))

        else:
            # 其他格式: 尝试用 pymupdf 或 LibreOffice 转 PDF 再取首页
            logger.info(f"[时间提取] 非 PDF/图片格式 ({ext})，跳过 VLM 提取")
            return None

        if not images_b64:
            return None

        # 调用 VLM
        from config.service_config import VLM_BASE_URL, VLM_MODEL_NAME, VLM_API_KEY
        import openai

        vlm_client = openai.OpenAI(base_url=VLM_BASE_URL, api_key=VLM_API_KEY)

        content_parts = [{"type": "text", "text": _VLM_TIME_PROMPT}]
        for b64 in images_b64:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })

        messages = [{"role": "user", "content": content_parts}]

        response = vlm_client.chat.completions.create(
            model=VLM_MODEL_NAME,
            messages=messages,
            max_tokens=256,
            temperature=0.1,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        result_text = response.choices[0].message.content or ""
        logger.info(f"[时间提取] VLM 返回: {result_text[:200]}")

        # 解析 JSON 响应
        result = _parse_time_response(result_text)
        return result

    except Exception as e:
        logger.warning(f"[时间提取] VLM 调用失败: {e}")
        return None


# ===================== 【LLM 文本提取（回退方案）】 =====================

_LLM_TIME_PROMPT = """请从以下文档内容中提取明确的日期/时间信息（如发文日期、发布日期、签署日期等）。

要求：
1. 只提取文档中明确标注的日期，不要猜测
2. 优先提取正式的发文日期或签署日期
3. 返回 JSON 格式，不要包含其他文本

返回格式：
{"date": "YYYY-MM-DD 或 YYYY-MM 或 YYYY", "source": "日期来源说明"}
如果未找到日期，返回：{"date": null, "source": "未找到日期信息"}

文档内容（前2000字符）：
{content}"""


def _extract_time_with_llm(text_content: str) -> Optional[str]:
    """
    使用 LLM 从文本内容中提取时间（回退方案）。

    Args:
        text_content: 文档文本内容

    Returns:
        日期字符串，未找到或失败返回 None
    """
    if not text_content or not text_content.strip():
        return None

    try:
        from rag.llm_client import call_llm

        prompt = _LLM_TIME_PROMPT.format(content=text_content[:2000])
        result_text = call_llm(
            prompt=prompt,
            max_tokens=256,
            temperature=0.1,
        )

        logger.info(f"[时间提取] LLM 返回: {result_text[:200]}")
        return _parse_time_response(result_text)

    except Exception as e:
        logger.warning(f"[时间提取] LLM 调用失败: {e}")
        return None


# ===================== 【响应解析】 =====================

def _parse_time_response(response_text: str) -> Optional[str]:
    """解析 VLM/LLM 返回的 JSON 响应，提取日期字段"""
    if not response_text:
        return None

    # 尝试提取 JSON
    try:
        # 先尝试直接解析
        result = json.loads(response_text.strip())
    except json.JSONDecodeError:
        # 尝试从文本中提取 JSON 块
        json_match = re.search(r'\{[^}]+\}', response_text)
        if json_match:
            try:
                result = json.loads(json_match.group())
            except json.JSONDecodeError:
                return None
        else:
            return None

    date_value = result.get("date")
    if date_value and date_value != "null":
        return str(date_value).strip()

    return None


# ===================== 【主入口函数】 =====================

def extract_document_time(file_path: str, filename: str = "") -> Optional[str]:
    """
    从文件名或文件内容中提取文档时间。

    策略：
      1. 先从文件名正则提取（快速）
      2. 文件名无日期 → VLM 多模态分析首页图片
      3. VLM 失败 → LLM 分析文本内容（仅对非二进制文件）

    Args:
        file_path: 文件绝对路径
        filename: 文件名（用于正则提取，不传则从 file_path 提取）

    Returns:
        日期字符串（如 "2024-03-15"），未找到返回 None
    """
    if not filename:
        filename = os.path.basename(file_path)

    # 策略1: 文件名正则提取
    time_from_name = extract_time_from_filename(filename)
    if time_from_name:
        logger.info(f"[时间提取] 从文件名提取到时间: {time_from_name}")
        return time_from_name

    logger.info(f"[时间提取] 文件名无日期信息，尝试多模态分析: {filename}")

    # 策略2: VLM 多模态分析
    time_from_vlm = _extract_time_with_vlm(file_path)
    if time_from_vlm:
        logger.info(f"[时间提取] VLM 提取到时间: {time_from_vlm}")
        return time_from_vlm

    # 策略3: LLM 文本分析（仅对可读文件）
    text_exts = {".txt", ".md", ".csv", ".html", ".htm", ".rst", ".rtf"}
    ext = Path(file_path).suffix.lower()
    if ext in text_exts:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text_content = f.read(5000)
            time_from_llm = _extract_time_with_llm(text_content)
            if time_from_llm:
                logger.info(f"[时间提取] LLM 提取到时间: {time_from_llm}")
                return time_from_llm
        except Exception as e:
            logger.warning(f"[时间提取] 读取文本内容失败: {e}")

    logger.info(f"[时间提取] 未能从文件中提取到时间: {filename}")
    return None
