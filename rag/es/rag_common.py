"""
RAG 查询脚本共用模块
=====================
es_father_query.py 和 es_fine_query.py 共用的配置、客户端、工具函数、流程函数。

各自脚本里保留：
- 索引档位配置（_CONTEXT_PRESETS、CONTEXT_PROFILE）
- BM25 / 向量 / 重排的具体实现
- 聚合 / 选块 / 打印业务表
- run_rag / main
"""

import re
import base64
from typing import List, Dict

import requests
from elasticsearch import Elasticsearch
from openai import OpenAI

from config.service_config import ES_HOST


# ===================== 共用配置 =====================

# 向量模型
VLLM_BASE_URL = "http://10.20.2.11:7002/v1"
VLLM_API_KEY = "EMPTY"
EMBED_MODEL = "bge-m3"

# 重排模型
RERANKER_URL = "http://10.20.2.11:7001/v1/rerank"
RERANKER_MODEL = "bge-reranker-v2-m3"

# 大模型
LLM_MODEL_NAME = "Qwen3.6-27B-FP8"
LLM_BASE_URL = "http://10.20.2.11:8006/v1/"
LLM_API_KEY = "none"

# Token 估算
TOKEN_PER_IMAGE = 1500
CHARS_PER_TOKEN = 1.6
SYSTEM_PROMPT_TOKENS = 500

# 混合检索通用参数
RRF_K = 20
MIN_SHOULD_MATCH = "50%"

ENABLE_QUERY_REWRITE = False


# ===================== 全局客户端 =====================
es = Elasticsearch([ES_HOST])
embed_client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
llm_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


# ===================== 显示对齐（中文宽度） =====================
def _display_width(s) -> int:
    w = 0
    for ch in str(s):
        w += 2 if ord(ch) > 127 else 1
    return w


def _pad(s, width: int, align: str = 'left') -> str:
    s = str(s)
    cur = _display_width(s)
    pad = width - cur
    if pad < 0:
        while _display_width(s) > width - 2:
            s = s[:-1]
        return s + ".."
    return (' ' * pad + s) if align == 'right' else s + ' ' * pad


# ===================== 工具函数 =====================
def get_embedding(text: str) -> List[float]:
    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def strip_html_tags(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text, flags=re.DOTALL)
    return text.strip()


def count_image_elements(struct: List[Dict]) -> int:
    """统计 content_struct 里所有会发给 LLM 的图片元素数量（普通图/图表/表格图）"""
    img_types = ("image", "chart", "table")
    return sum(1 for e in struct
               if e.get("type") in img_types and e.get("image_source"))


def extract_titles(content_struct: List[Dict]) -> List[str]:
    if not content_struct:
        return []
    return [
        item.get("content", "").strip()
        for item in content_struct
        if item.get("type") == "title" and item.get("content", "").strip()
    ]


# ===================== 0. 查询改写 =====================
def rewrite_query(user_query: str) -> str:
    prompt = f"""
你是一个专业的检索查询改写助手。
请把用户的自然语言问题，改写成适合文档检索的核心关键词。
要求：
1. 去掉语气词、口语化表达、废话
2. 提取真正有检索价值的核心词、专业术语
3. 多个关键词用空格分隔
4. 只输出关键词，不要解释，不要其他文字
5. 保留原问题中的关键概念，不要扩写不要加词

用户问题：{user_query}

检索关键词：
""".strip()

    try:
        resp = llm_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=100,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}}
        )
        result = resp.choices[0].message.content.strip()
        result = re.sub(r'[，。、]', ' ', result)
        result = re.sub(r'\s+', ' ', result).strip()
        return result if result else user_query
    except Exception as e:
        print(f"   ⚠️  查询改写失败，使用原查询：{e}")
        return user_query


# ===================== 分词分析（参数化 index） =====================
def analyze_query_and_match(query: str, index: str):
    """打印 IK 分词结果和最低匹配数。index 指定用哪个索引的 analyzer。"""
    body = {"analyzer": "ik_search", "text": query}
    resp = es.indices.analyze(index=index, body=body)

    tokens = [t["token"] for t in resp["tokens"]]
    seen = set()
    unique_tokens = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique_tokens.append(t)

    total = len(unique_tokens)

    if isinstance(MIN_SHOULD_MATCH, str) and "%" in MIN_SHOULD_MATCH:
        pct = int(MIN_SHOULD_MATCH.replace("%", ""))
        need = max(1, int(total * pct / 100))
        match_desc = f"{MIN_SHOULD_MATCH}（至少 {need} 个词）"
    else:
        need = int(MIN_SHOULD_MATCH)
        match_desc = f"固定 {need} 个词"

    print(f"\n🔍 查询词分析")
    print(f"   原始查询：{query}")
    print(f"   分词结果：{' / '.join(unique_tokens)}")
    print(f"   共 {total} 个独立词，最低匹配：{match_desc}")

    return unique_tokens, need


# ===================== 构建多模态 Prompt（参数化 show_hit_count / system_prompt） =====================
DEFAULT_SYSTEM_PROMPT = (
    "你是一个专业的文档问答助手，请根据下面提供的参考文档回答用户问题。\n"
    "要求：\n"
    "1. 严格基于参考文档内容（包括文字、表格、图片等）回答，不要编造\n"
    "2. 如果参考文档里没有相关信息，直接说明无法回答\n"
    "3. 回答时在关键结论后标注来源，格式：「[参考文档X]」，X是文档编号\n"
    "4. 回答结束后，单独用「--- 参考原文 ---」开头，列出你实际用到的原文片段\n"
    "   格式：\n"
    "   【参考文档X】文档名\n"
    "   原文：……（摘录实际用到的句子，不要自己改写）\n"
    "5. 没有用到的参考文档不要列出来\n"
    "6. 回答清晰有条理，重点突出\n"
    "7. 以下共有 {n_chunks} 段参考文档，按相关度排序\n\n"
)


def build_multimodal_content(chunks: List[Dict],
                             user_query: str,
                             show_hit_count: bool = False,
                             system_prompt: str = None) -> List[Dict]:
    """
    构建多模态 Prompt。

    参数：
        chunks: 父块列表，每个 chunk["source"] 是 ES 的 _source
        user_query: 原始用户问题
        show_hit_count: 是否在 header 显示「命中子块数」（fine_query 用）
        system_prompt: 自定义系统提示词；None 则用 DEFAULT_SYSTEM_PROMPT
    """
    content = []

    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT.format(n_chunks=len(chunks))
    content.append({"type": "text", "text": system_prompt})

    for idx, chunk in enumerate(chunks, 1):
        src = chunk["source"]
        header_lines = [
            f"\n{'='*40}",
            f"【参考文档{idx}】",
            f"文档名：{src['doc_name']}",
            f"块ID：{src['chunk_id']}",
        ]
        if show_hit_count:
            header_lines.append(f"命中子块数：{chunk.get('hit_count', 0)}")
        header_lines.append(f"{'='*40}\n")
        content.append({"type": "text", "text": "\n".join(header_lines) + "\n"})

        for elem in src.get("content_struct", []):
            elem_type = elem.get("type", "")

            if elem_type == "title":
                text = elem.get("content", "")
                if text:
                    content.append({"type": "text", "text": f"\n{text}\n"})

            elif elem_type == "paragraph":
                text = elem.get("content", "")
                if text:
                    content.append({"type": "text", "text": f"{text}\n"})

            elif elem_type in ("list", "index"):
                text = elem.get("content", "")
                if text:
                    content.append({"type": "text", "text": f"【列表】\n{text}\n"})

            elif elem_type == "table":
                parts = ["【表格】"]
                if elem.get("table_caption"):
                    parts.append(f"标题：{elem['table_caption']}")
                if elem.get("html"):
                    plain = strip_html_tags(elem["html"])
                    parts.append(f"内容：\n{plain}")
                if elem.get("table_summary"):
                    parts.append(f"摘要：{elem['table_summary']}")
                if elem.get("table_footnote"):
                    parts.append(f"脚注：{elem['table_footnote']}")
                content.append({"type": "text", "text": "\n".join(parts) + "\n"})

                # 表格原图
                img_path = elem.get("image_source", "")
                if img_path:
                    try:
                        b64 = encode_image_to_base64(img_path)
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}
                        })
                    except Exception as e:
                        content.append({"type": "text", "text": f"（表格图片加载失败：{e}）\n"})

            elif elem_type == "image":
                img_path = elem.get("image_source", "")
                caption = elem.get("image_caption", "")
                desc = "\n【图片】\n"
                if caption:
                    desc += f"图片标题：{caption}\n"
                content.append({"type": "text", "text": desc})
                if img_path:
                    try:
                        b64 = encode_image_to_base64(img_path)
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}
                        })
                    except Exception as e:
                        content.append({"type": "text", "text": f"（图片加载失败：{e}）\n"})

            elif elem_type == "chart":
                parts = ["【图表】"]
                if elem.get("chart_caption"):
                    parts.append(f"标题：{elem['chart_caption']}")
                if elem.get("content"):
                    parts.append(f"数据：{elem['content']}")
                if elem.get("chart_footnote"):
                    parts.append(f"脚注：{elem['chart_footnote']}")
                content.append({"type": "text", "text": "\n".join(parts) + "\n"})
                img_path = elem.get("image_source", "")
                if img_path:
                    try:
                        b64 = encode_image_to_base64(img_path)
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}
                        })
                    except Exception as e:
                        content.append({"type": "text", "text": f"（图表图片加载失败：{e}）\n"})

            elif elem_type == "equation_interline":
                text = elem.get("content", "")
                if text:
                    content.append({"type": "text", "text": f"{text}\n"})

            elif elem_type in ("code", "algorithm"):
                parts = []
                if elem.get("caption"):
                    parts.append(elem['caption'])
                if elem.get("content"):
                    parts.append(elem['content'])
                if parts:
                    content.append({"type": "text", "text": "\n".join(parts) + "\n"})

    content.append({
        "type": "text",
        "text": f"\n\n{'='*40}\n用户问题：{user_query}\n\n请根据以上参考文档回答："
    })

    return content


# ===================== 打印完整 Prompt =====================
def print_full_prompt(content: List[Dict]):
    print(f"\n{'='*70}")
    print(f"📨 发给大模型的完整 Prompt（共 {len(content)} 段）")
    print(f"{'='*70}\n")

    total_chars = 0
    img_count = 0

    for item in content:
        if item["type"] == "text":
            text = item["text"]
            total_chars += len(text)
            print(text, end="")
        elif item["type"] == "image_url":
            img_count += 1
            url = item["image_url"]["url"]
            if url.startswith("data:image"):
                size_kb = round(len(url) / 1024, 1)
                print(f"\n🖼️  [图片 {img_count}] base64 编码（{size_kb} KB，已省略）\n")
            else:
                print(f"\n🖼️  [图片 {img_count}] {url}\n")

    print(f"\n{'='*70}")
    print(f"📊 Prompt 统计：文字约 {total_chars} 字 | 图片 {img_count} 张")
    print(f"{'='*70}\n")


# ===================== 大模型流式回答 =====================
def ask_llm_stream(messages_content: List[Dict]) -> str:
    stream = llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": messages_content}],
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    full = ""
    for chunk in stream:
        # 防御：最后一个 chunk 的 choices 可能为空（vLLM 偶尔会）
        if chunk.choices and chunk.choices[0].delta.content:
            t = chunk.choices[0].delta.content
            print(t, end="", flush=True)
            full += t
    return full
