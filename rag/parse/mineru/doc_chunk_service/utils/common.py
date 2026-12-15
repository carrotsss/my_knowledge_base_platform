"""
通用文本工具函数
================

4 个纯函数，不依赖外部服务：
- safe_strip: 容错的 str 转换 + strip
- join_span_text: MinerU spans 列表 → 纯文本
- strip_html_tags: 去 html 标签 + html 注释
- split_sentences: 中文句子切分
"""
from typing import Any, List


def safe_strip(value: Any) -> str:
    """
    容错的字符串化 + strip。
    MinerU 数据里字段可能是 None / str / list（list of spans），统一处理。
    """
    if value is None:
        return ""
    if isinstance(value, list):
        # list 情况：把每个元素 str 化后拼接
        return "".join(str(item) for item in value).strip()
    return str(value).strip()


def join_span_text(span_list: List[dict]) -> str:
    """
    MinerU 的文本通常存在 [{content: "xxx"}, {content: "yyy"}] 这种 spans 列表里。
    这个函数把它们拼成纯字符串。
    """
    return "".join(str(span.get("content", "")) for span in span_list).strip()


def strip_html_tags(text: str) -> str:
    """
    去 HTML 标签 + HTML 注释，只留文字。
    用于 table.html → 纯文本（给检索用）。
    注意：先去注释再去标签，否则注释里的 '<' '>' 会被标签正则误吃。
    """
    if not text:
        return ""
    import re
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)   # 先去注释
    text = re.sub(r'<[^>]+>', '', text, flags=re.DOTALL)      # 再去标签
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """
    中文句子切分（用于 split_text_by_sentences）。
    切分符号：。！？；…… 加上闭合引号 ”’」）)

    没有切分符号的尾部残留也作为一句返回（不丢数据）。
    """
    if not text.strip():
        return []
    import re
    # 匹配「非结束符 + 结束符 + 可选闭合引号」
    pattern = r'[^。！？；……]*[。！？；……][”’」）)]*'
    sentences = re.findall(pattern, text)
    # 把没被正则匹配上的尾部残留补回（如最后一句话没句号）
    remaining = re.sub(pattern, '', text).strip()
    if remaining:
        sentences.append(remaining)
    return [s.strip() for s in sentences if s.strip()]
