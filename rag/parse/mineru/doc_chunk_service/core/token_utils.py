"""
token 计数 + 文本切分工具
========================

提供 3 个核心能力：
1. count_tokens: 优先 transformers 精确计数，回退 jieba 近似计数，最后字符数
2. split_text_by_tokens: 按 token 数硬切
3. split_text_by_sentences: 按句子切后再按 token 配额打包（优先保证语义完整）

依赖：transformers + Qwen3.6 tokenizer（路径在 config.TOKENIZER_PATH）
      或 jieba（本地分词器，近似 token 计数）
"""
from typing import List

from config import TOKENIZER_PATH
from utils.common import split_sentences


# ====================================================================================
# tokenizer 加载（模块级，import 时执行一次）
# 优先级：transformers（精确）> jieba（近似）> 字符数（兜底）
# ====================================================================================
tokenizer = None
TOKENIZER_AVAILABLE = False
_tokenizer_mode = "none"  # "transformers" | "jieba" | "none"

try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    TOKENIZER_AVAILABLE = True
    _tokenizer_mode = "transformers"
    print("✅ 分词器加载成功（transformers）")
except Exception as e:
    print(f"⚠️ transformers 分词器加载失败: {str(e)}")
    try:
        import jieba
        _tokenizer_mode = "jieba"
        TOKENIZER_AVAILABLE = True
        print("✅ 回退到 jieba 分词器（近似 Token 计量）")
    except ImportError:
        _tokenizer_mode = "none"
        TOKENIZER_AVAILABLE = False
        print("⚠️ jieba 也不可用，回退到字符长度模式")


def count_tokens(text: str) -> int:
    """
    返回 text 的 token 数。
    精度：transformers（精确）> jieba（按词切分）> 字符数（兜底）
    """
    if not text.strip():
        return 0
    if _tokenizer_mode == "transformers":
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    if _tokenizer_mode == "jieba":
        import jieba
        return len(list(jieba.cut(text)))
    return len(text)


def split_text_by_tokens(text: str, max_tokens: int) -> List[str]:
    """
    按 token 数硬切（不保证句子完整）。
    精度：transformers > jieba > 字符切分
    """
    if not text.strip():
        return [text]
    if _tokenizer_mode == "transformers":
        try:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) <= max_tokens:
                return [text]
            chunks = []
            for i in range(0, len(tokens), max_tokens):
                chunks.append(tokenizer.decode(tokens[i:i + max_tokens]))
            return chunks
        except Exception:
            pass
    if _tokenizer_mode == "jieba":
        import jieba
        words = list(jieba.cut(text))
        if len(words) <= max_tokens:
            return [text]
        chunks = []
        current = []
        current_len = 0
        for w in words:
            if current_len + 1 > max_tokens:
                chunks.append("".join(current))
                current = [w]
                current_len = 1
            else:
                current.append(w)
                current_len += 1
        if current:
            chunks.append("".join(current))
        return chunks
    # 兜底：按字符切
    return [text[i:i + max_tokens] for i in range(0, len(text), max_tokens)]


def split_text_by_sentences(text: str, max_tokens: int) -> List[str]:
    """
    优先按句子切，每个 chunk 不超过 max_tokens token。
    若单个句子本身超 max_tokens，对该句再走 split_text_by_tokens 兜底硬切。

    策略：尽量保留完整句子（语义不被切断），是文本类元素拆分的首选。
    """
    if not text.strip():
        return [text]
    sentences = split_sentences(text)
    if not sentences:
        return [text]

    # 句子装箱
    chunks = []
    current_chunk = []
    current_len = 0
    for sent in sentences:
        sent_len = count_tokens(sent)
        if current_len == 0:
            current_chunk.append(sent)
            current_len = sent_len
        elif current_len + sent_len <= max_tokens:
            current_chunk.append(sent)
            current_len += sent_len
        else:
            # 装不下：封箱，开新块
            chunks.append("".join(current_chunk))
            current_chunk = [sent]
            current_len = sent_len
    if current_chunk:
        chunks.append("".join(current_chunk))

    # 二次校验：单句超长时再硬切
    final = []
    for ck in chunks:
        if count_tokens(ck) <= max_tokens:
            final.append(ck)
        else:
            final.extend(split_text_by_tokens(ck, max_tokens))
    return final
