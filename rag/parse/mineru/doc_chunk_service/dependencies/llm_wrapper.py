"""
LLM 调用封装（业务层）
=====================

把 llm_client.call_llm 包装成两个业务函数：
1. multimodal_gen_caption: 图片 → 中文描述（看图说话）
2. gen_chunk_summary: 文档块文本 → 摘要

设计要点：
- llm_client 缺失时不抛异常，LLM_CLIENT_AVAILABLE=False，业务函数返回兜底文案
- 业务异常也兜底（return CHUNK_SUMMARY_FAIL / IMAGE_CAPTION_FAIL）
- 保证流水线不中断，但摘要质量会差
"""
from config import IMAGE_CAPTION_PROMPT, IMAGE_CAPTION_FAIL, CHUNK_SUMMARY_PROMPT_TPL, CHUNK_SUMMARY_FAIL, \
    LLM_GEN_MAX_TOKENS, TABLE_SUMMARY_PROMPT_TPL, TABLE_SUMMARY_FAIL, TABLE_SUMMARY_TARGET_WORDS, \
    TABLE_HTML_MAX_LENGTH, IMAGE_CAPTION_MAX_TOKENS


# ====================================================================================
# 探测 llm_client 是否可用
# ====================================================================================
# import 时探测，不可用就让两个业务函数都走兜底
LLM_CLIENT_AVAILABLE = False
call_llm = None
try:
    from llm_client import call_llm
    LLM_CLIENT_AVAILABLE = True
    print("✅ LLM客户端加载成功")
except ImportError:
    print("⚠️ llm_client 缺失，摘要/图注功能禁用")


def gen_image_summary(img_path: str, enabled: bool = True) -> str:
    """
    图片 → 中文描述（image_summary / chart_summary 共用）。
    enabled=False 时直接返回空串（不调 LLM），用于按需关闭图片/图表摘要。
    其他失败/不可用都返回 IMAGE_CAPTION_FAIL 占位字符串。
    被 element_parser._get_image_summary_with_cache 调用（image 和 chart 元素共用）。
    """
    if not enabled:
        return ""
    if not img_path or not LLM_CLIENT_AVAILABLE:
        return IMAGE_CAPTION_FAIL
    try:
        res = call_llm(
            prompt=IMAGE_CAPTION_PROMPT,
            image_path_list=[img_path],
            stream=False,
            max_tokens=IMAGE_CAPTION_MAX_TOKENS,
        )
        return res if res else IMAGE_CAPTION_FAIL
    except Exception:
        # 业务兜底：不让单张图片失败影响整个文档处理
        return IMAGE_CAPTION_FAIL


def gen_chunk_summary(chunk_text: str, chunk_total_token: int, enabled: bool = True) -> str:
    """
    文档块文本 → 摘要。
    enabled=False 时直接返回空串（不调 LLM），用于按需关闭父块摘要。

    摘要目标字数公式：
        target_words = max(MIN_WORDS, min(token × SCALE_RATIO, MAX_WORDS))
        即父块越短摘要越短，封顶 600 字，保底 50 字
    """
    if not enabled:
        return ""
    if not chunk_text.strip():
        return "当前文档块无有效内容"
    if not LLM_CLIENT_AVAILABLE:
        return CHUNK_SUMMARY_FAIL

    # 按公式算目标字数（函数内 import 避免循环依赖，这几个常量只在摘要场景用）
    from config import CHUNK_SUMMARY_MIN_WORDS, CHUNK_SUMMARY_MAX_WORDS, CHUNK_SUMMARY_SCALE_RATIO
    base_words = int(chunk_total_token * CHUNK_SUMMARY_SCALE_RATIO)
    target_words = max(CHUNK_SUMMARY_MIN_WORDS, min(base_words, CHUNK_SUMMARY_MAX_WORDS))

    prompt = CHUNK_SUMMARY_PROMPT_TPL.format(target_words=target_words, content=chunk_text)
    try:
        res = call_llm(prompt=prompt, stream=False, max_tokens=LLM_GEN_MAX_TOKENS)
        return res if res else CHUNK_SUMMARY_FAIL
    except Exception:
        return CHUNK_SUMMARY_FAIL


def gen_table_summary(html: str, caption: str, footnote: str) -> str:
    """
    表格 html + caption + footnote → 中文摘要。
    基于 html 走纯文本 LLM 接口，比看图说话更准确（保留数字和单元格关系）。
    关闭开关（ENABLE_TABLE_SUMMARY=False）时返回空串。
    失败/不可用都返回 TABLE_SUMMARY_FAIL 占位字符串。
    被 element_parser.convert_single_element(table) 调用。
    """
    from config import ENABLE_TABLE_SUMMARY
    if not ENABLE_TABLE_SUMMARY:
        return ""
    if not (html.strip() or caption.strip() or footnote.strip()):
        return ""
    if not LLM_CLIENT_AVAILABLE:
        return TABLE_SUMMARY_FAIL
    # 超大表格的 html 单独限长，避免撑爆 LLM 输入
    # caption/footnote 通常很短，不需要单独限长
    if len(html) > TABLE_HTML_MAX_LENGTH:
        html = html[:TABLE_HTML_MAX_LENGTH] + "..."
    parts = []
    if caption: parts.append(f"表格标题：{caption}")
    if html:    parts.append(f"表格内容：{html}")
    if footnote: parts.append(f"表格注释：{footnote}")
    content = "\n".join(parts)
    prompt = TABLE_SUMMARY_PROMPT_TPL.format(
        target_words=TABLE_SUMMARY_TARGET_WORDS,
        content=content,
    )
    try:
        res = call_llm(prompt=prompt, stream=False, max_tokens=LLM_GEN_MAX_TOKENS)
        return res if res else TABLE_SUMMARY_FAIL
    except Exception:
        return TABLE_SUMMARY_FAIL
