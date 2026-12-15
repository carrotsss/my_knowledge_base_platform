"""
根据 gen_father_chunk.py 文件的内容，这是一个知识库文档分块处理系统，其整体功能与流程如下：

主要功能
该脚本负责将原始文档解析数据转换为结构化的父块和细粒度子块，以便后续的向量化索引和检索使用。


核心流程
1. 配置初始化
设定输入输出路径（原始JSON文件、父块目录、子块目录等）
设置分块阈值（父块最小合并阈值1200字符，子块目标长度512 Token）
配置LLM参数和提示词模板
初始化分词器（用于准确的Token计算）
2. 文档元素标准化
将原始文档元素（标题、段落、表格、图片、图表等）转换为统一的标准格式
对不同类型的元素进行专门处理，如图片和图表会调用多模态模型生成摘要
3. 父块生成
按标题对文档元素进行拆分
对小块进行合并，确保达到最小阈值（1200字符）
为每个父块生成动态长度的摘要（基于内容Token数的25%，范围50-600字）
4. 细粒度子块生成
将父块进一步拆分为细粒度子块，目标长度为512 Token
使用贪心算法进行拼接，避免过度分割
对超长元素进行特殊拆分处理
实现尾块合并策略，避免产生过小的残留块
5. 输出与索引
生成父块JSON文件，包含摘要、元数据等
生成细粒度子块文件，便于精确检索
创建索引文件，记录块之间的关系


关键特性
1、智能分块策略
基于标题的语义边界拆分
动态合并小块以满足最小长度要求
贪心算法优化子块长度
2、多层次内容处理
支持多种文档元素类型（文本、表格、图片、图表等）
对不同类型元素采用专门的处理策略
保留元素间的结构关系
3、优化的检索准备
生成用于检索的纯文本版本
提取标题链和摘要信息
为向量化索引构建做准备
4、适应性设计
支持Token和字符两种长度计算方式
可配置的分块参数
异常处理和容错机制


这个系统是知识库检索系统的重要组成部分，它将原始文档转换为适合向量检索的结构化块，既保持了文档的语义完整性，又提供了精确的检索能力。
"""

import json
import os
import re
from typing import List, Dict, Any, Optional

from llm_client import call_llm

# ===================== 【全局配置区 - 最终定型参数】 =====================

# ---------- 输入输出 ----------
JSON_FILE_PATH = "浙商中拓集团物流科技有限公司考核管理办法_content_list_v2.json"   # 原始解析JSON
OUTPUT_FOLDER = "father_chunk"                           # 父块输出目录
FATHER_TEXT_FOLDER = "father_chunk_text"                 # 父块纯检索文本目录（供 BM25 模式 A 使用）
FINE_OUTPUT_FOLDER = "fine_chunk"                       # 细粒度块输出目录

# ---------- 分块阈值配置 ----------
MIN_CHUNK_MERGE_THRESHOLD = 1200   # 父块最小合并阈值，单位：字符  1200 字符对应约 780 Token，
FINE_CHUNK_TARGET_LENGTH = 512       # 细粒度分块目标长度，单位：Token
MIN_TAIL_RATIO = 0.4      # 尾块最小长度阈值，可按需调整，建议 0.5~0.7 之间，调到 0.4（205 Token），只合并特别小的残片，
                            # 调到 0.7（358 Token），宁可前一块超一些，也不留短块。


# ---------- 【新增：动态摘要字数缩放配置】 ----------
# 摘要字数 = 父块总Token * SCALE_RATIO
CHUNK_SUMMARY_SCALE_RATIO = 0.25     # 摘要字数占原文Token比例
CHUNK_SUMMARY_MIN_WORDS = 50         # 摘要最低字数下限
CHUNK_SUMMARY_MAX_WORDS = 600        # 摘要最高字数上限

# ---------- 分词器配置（Token计量用） ----------
TOKENIZER_PATH = '/data/modelscope/Qwen3.6-27B-FP8'  # 建议替换为本地模型目录，保证Token计数完全对齐

# ---------- 全局过滤元素 ----------
FILTER_ELEMENT_TYPES = {"page_header", "page_footer", "page_number"}

# ---------- 本脚本特有的 LLM 推理参数（max_tokens 较大，用于摘要生成） ----------
LLM_GEN_MAX_TOKENS = 5120

# ---------- 提示词模板（删除固定300字，改为占位符注入动态字数） ----------
IMAGE_CAPTION_PROMPT = ("请详细描述这张图片的内容，包括并不限于图片中的文字、数据、结构、流程等信息，必须是中文，"
                        "根据图片本身的内容来决定输出多少内容，可多可少，但最多2048字")
# 动态摘要模板：{target_words} 运行时替换为计算出的目标字数
CHUNK_SUMMARY_PROMPT_TPL = ("请总结下面文档内容包含的全部核心信息，输出纯中文，后续会依靠这份摘要快速判断文档是否需要精读。"
                           "输出字数控制在 {target_words} 字以内，禁止编造不存在内容；若原文简短无实质信息，摘要可简短。文档内容如下：\n##############\n{content}\n#############")

# ---------- 异常兜底文案 ----------
IMAGE_CAPTION_FAIL = "图片摘要生成失败"
CHUNK_SUMMARY_FAIL = "文档块摘要生成失败"

# ---------- 父块摘要文本截断配置 ----------
MAX_CHUNK_TEXT_LENGTH = 50000
ELEM_TRUNCATE_LENGTH = 500

# ===================== 【分词器初始化 - Token计量核心】 =====================
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    TOKENIZER_AVAILABLE = True
    print(f"✅ 分词器加载成功，细粒度分块使用 Token 计量")
except Exception as e:
    print(f"⚠️ 分词器加载失败，细粒度分块回退到字符长度模式: {str(e)}")
    tokenizer = None
    TOKENIZER_AVAILABLE = False

# ===================== 【基础工具函数】 =====================
def safe_strip(value: Any) -> str:
    """安全转字符串并去空白，兼容所有类型"""
    if value is None:
        return ""
    if isinstance(value, list):
        return "".join(str(item) for item in value).strip()
    return str(value).strip()


def join_span_text(span_list: List[Dict[str, Any]]) -> str:
    """拼接MinerU span列表为完整文本"""
    return "".join(str(span.get("content", "")) for span in span_list).strip()


def count_tokens(text: str) -> int:
    """计算文本Token数，分词器不可用时回退字符数"""
    if not TOKENIZER_AVAILABLE or not text.strip():
        return len(text)
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return len(text)


def split_text_by_tokens(text: str, max_tokens: int) -> List[str]:
    """按Token数拆分文本，异常回退字符拆分"""
    if not TOKENIZER_AVAILABLE:
        return [text[i:i+max_tokens] for i in range(0, len(text), max_tokens)]
    if not text.strip():
        return [text]
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i+max_tokens]
            chunks.append(tokenizer.decode(chunk_tokens))
        return chunks
    except Exception:
        return [text[i:i+max_tokens] for i in range(0, len(text), max_tokens)]


def split_sentences(text: str) -> List[str]:
    """
    中文智能分句：以句号、问号、感叹号、分号、省略号为句末标志
    兼容句末带引号、括号的场景（如"xxx。"），保留完整句子+标点
    """
    if not text.strip():
        return []

    # 正则匹配完整句子：非句末标点的任意字符 + 句末标点 + 可选闭合符号
    sentence_pattern = r'[^。！？；……]*[。！？；……][”’」）)]*'
    sentences = re.findall(sentence_pattern, text)

    # 处理末尾没有句末标点的剩余文本
    remaining = re.sub(sentence_pattern, '', text).strip()
    if remaining:
        sentences.append(remaining)

    # 过滤空串并返回
    return [s.strip() for s in sentences if s.strip()]


def split_text_by_sentences(text: str, max_tokens: int) -> List[str]:
    """
    句子粒度拆分文本：优先拼接完整句子，接近 max_tokens 则闭合
    单句超长时自动回退 Token 硬切兜底
    """
    if not text.strip():
        return [text]

    sentences = split_sentences(text)
    if not sentences:
        return [text]

    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent_len = count_tokens(sent)

        # 空缓冲区直接入队
        if current_len == 0:
            current_chunk.append(sent)
            current_len = sent_len
            continue

        # 加这句还没到阈值，继续拼
        if current_len + sent_len <= max_tokens:
            current_chunk.append(sent)
            current_len += sent_len
        else:
            # 再加就超了，闭合当前块，开启新块
            chunks.append("".join(current_chunk))
            current_chunk = [sent]
            current_len = sent_len

    # 处理最后一块
    if current_chunk:
        chunks.append("".join(current_chunk))

    # 兜底：如果某一块单句就远超阈值，对这块单独做硬切
    final_chunks = []
    for chunk in chunks:
        if count_tokens(chunk) <= max_tokens:
            final_chunks.append(chunk)
        else:
            # 超长单句回退硬切
            final_chunks.extend(split_text_by_tokens(chunk, max_tokens))

    return final_chunks
# ===================== 【LLM客户端与多模态调用 - 由 llm_client 提供】 =====================
# call_llm / encode_image_to_base64 / client 均来自 llm_client.py
# 本脚本通过 LLM_GEN_MAX_TOKENS 控制输出长度


def multimodal_gen_caption(img_path: str) -> str:
    """多模态生成图片/图表摘要"""
    if not img_path:
        return IMAGE_CAPTION_FAIL
    res = call_llm(
        prompt=IMAGE_CAPTION_PROMPT,
        image_path_list=[img_path],
        stream=False,
        max_tokens=LLM_GEN_MAX_TOKENS,
    )
    return res if res else IMAGE_CAPTION_FAIL

# ===================== 【文本提取核心 - 统一长度计算口径】 =====================
def _extract_elem_text(elem: Dict[str, Any], elem_type: str) -> str:
    """提取单个元素的完整有效文本，用于长度计算和内容拼接"""
    # 纯文本类（ref_text 已在转换阶段统一为 list 类型，此处移除冗余分支）
    if elem_type in ("title", "paragraph", "list", "index",
                     "page_footnote", "page_aside_text"):
        return safe_strip(elem.get("content"))

    # 表格
    if elem_type == "table":
        parts = []
        cap = safe_strip(elem.get("table_caption"))
        html = safe_strip(elem.get("html"))
        foot = safe_strip(elem.get("table_footnote"))
        if cap: parts.append(f"表格标题：{cap}")
        if html: parts.append(f"表格内容：{html}")
        if foot: parts.append(f"表格注释：{foot}")
        return "\n".join(parts)

    # 图片
    if elem_type == "image":
        parts = []
        cap = safe_strip(elem.get("image_caption"))
        summary = safe_strip(elem.get("image_summary"))
        foot = safe_strip(elem.get("image_footnote"))
        if cap: parts.append(f"图片说明：{cap}")
        if summary: parts.append(f"图片摘要：{summary}")
        if foot: parts.append(f"图片注释：{foot}")
        return "\n".join(parts)

    # 图表
    if elem_type == "chart":
        parts = []
        cap = safe_strip(elem.get("chart_caption"))
        data = safe_strip(elem.get("content"))
        summary = safe_strip(elem.get("chart_summary"))
        foot = safe_strip(elem.get("chart_footnote"))
        if cap: parts.append(f"图表标题：{cap}")
        if data: parts.append(f"图表数据：{data}")
        if summary: parts.append(f"图表摘要：{summary}")
        if foot: parts.append(f"图表注释：{foot}")
        return "\n".join(parts)

    # 公式
    if elem_type == "equation_interline":
        eq = safe_strip(elem.get("content"))
        return f"公式：{eq}" if eq else ""

    # 代码/算法
    if elem_type in ("code", "algorithm"):
        parts = []
        cap = safe_strip(elem.get("caption"))
        code = safe_strip(elem.get("content"))
        if cap: parts.append(f"代码标题：{cap}")
        if code: parts.append(f"代码内容：{code}")
        return "\n".join(parts)

    return ""


def extract_chunk_all_text(chunk: List[Dict[str, Any]]) -> str:
    """提取父块全部文本（字符口径，用于生成摘要），超长截断"""
    pieces = []
    for elem in chunk:
        text = _extract_elem_text(elem, elem.get("type", ""))
        if text:
            pieces.append(text)

    total = sum(len(p) for p in pieces)
    if total <= MAX_CHUNK_TEXT_LENGTH:
        return "\n".join(pieces)

    truncated = []
    for p in pieces:
        if len(p) > ELEM_TRUNCATE_LENGTH:
            truncated.append(p[:ELEM_TRUNCATE_LENGTH] + "...")
        else:
            truncated.append(p)
    return "\n".join(truncated)


def get_chunk_char_length(chunk: List[Dict[str, Any]]) -> int:
    """父块字符长度计算（合并阈值用）"""
    total = 0
    for elem in chunk:
        text = _extract_elem_text(elem, elem.get("type", ""))
        if text:
            total += len(text)
    return total

# ===================== 【新增：父块总Token统计函数】 =====================
def get_chunk_total_tokens(chunk: List[Dict[str, Any]]) -> int:
    """计算整个父块所有元素累加总Token数，用于动态摘要字数计算"""
    total_tok = 0
    for elem in chunk:
        elem_tok = get_elem_token_length(elem)
        total_tok += elem_tok
    return total_tok


def get_elem_token_length(elem: Dict[str, Any]) -> int:
    """单个元素Token长度计算（细粒度拆分用），与最终输出纯文本口径对齐"""
    text = _extract_plain_text(elem, elem.get("type", ""))
    return count_tokens(text) if text else 0

# ===================== 【元素标准化解析器】 =====================
def process_image(ori_img: Dict[str, Any]) -> Dict[str, Any]:
    """解析图片元素并生成多模态摘要"""
    ori_content = ori_img.get("content", {})
    img_path = ori_content.get("image_source", {}).get("path", "")
    caption = join_span_text(ori_content.get("image_caption", []))
    footnote = join_span_text(ori_content.get("image_footnote", []))
    summary = multimodal_gen_caption(img_path) if img_path else ""

    res = {
        "type": "image",
        "image_caption": caption,
        "image_summary": summary,
        "image_source": img_path
    }
    if footnote:
        res["image_footnote"] = footnote
    return res


def convert_single_element(ori_block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """原始区块转标准元素类型"""
    block_type = ori_block.get("type", "")
    if not block_type:
        return None

    if block_type == "title":
        text = join_span_text(ori_block.get("content", {}).get("title_content", []))
        return {"type": "title", "content": text}

    elif block_type == "paragraph":
        text = join_span_text(ori_block.get("content", {}).get("paragraph_content", []))
        return {"type": "paragraph", "content": text}

    elif block_type == "table":
        c = ori_block.get("content", {})
        img_path = c.get("image_source", {}).get("path", "")
        return {
            "type": "table",
            "html": c.get("html", ""),
            "table_caption": join_span_text(c.get("table_caption", [])),
            "table_footnote": join_span_text(c.get("table_footnote", [])),
            "image_source": img_path
        }

    elif block_type == "image":
        return process_image(ori_block)

    elif block_type == "chart":
        c = ori_block.get("content", {})
        img_path = c.get("image_source", {}).get("path", "")
        summary = multimodal_gen_caption(img_path) if img_path else ""
        return {
            "type": "chart",
            "content": c.get("content", ""),
            "chart_caption": join_span_text(c.get("chart_caption", [])),
            "chart_footnote": join_span_text(c.get("chart_footnote", [])),
            "chart_summary": summary,
            "image_source": img_path
        }

    elif block_type in ("equation", "equation_interline"):
        c = ori_block.get("content", {})
        return {"type": "equation_interline", "content": c.get("math_content", "")}

    elif block_type == "list":
        c = ori_block.get("content", {})
        items = [join_span_text(item.get("item_content", [])) for item in c.get("list_items", [])]
        return {"type": "list", "content": "\n".join(items)}

    elif block_type == "index":
        c = ori_block.get("content", {})
        lines = [f"{item.get('prefix','')}{join_span_text(item.get('item_content', []))}" for item in c.get("list_items", [])]
        return {"type": "index", "content": "\n".join(lines)}

    elif block_type == "code":
        c = ori_block.get("content", {})
        return {"type": "code", "content": join_span_text(c.get("code_content", [])), "caption": join_span_text(c.get("code_caption", []))}

    elif block_type == "algorithm":
        c = ori_block.get("content", {})
        return {"type": "algorithm", "content": join_span_text(c.get("algorithm_content", [])), "caption": join_span_text(c.get("algorithm_caption", []))}

    elif block_type == "page_header":
        text = join_span_text(ori_block.get("content", {}).get("page_header_content", []))
        return {"type": "page_header", "content": text}

    elif block_type in ("footer", "page_footer"):
        text = join_span_text(ori_block.get("content", {}).get("page_footer_content", []))
        return {"type": "page_footer", "content": text}

    elif block_type == "page_number":
        c = ori_block.get("content", {})
        text = join_span_text(c.get("page_number_content", [])) if isinstance(c, dict) else str(c)
        return {"type": "page_number", "content": text}

    elif block_type == "page_footnote":
        text = join_span_text(ori_block.get("content", {}).get("page_footnote_content", []))
        return {"type": "page_footnote", "content": text}

    elif block_type == "aside_text":
        text = join_span_text(ori_block.get("content", {}).get("page_aside_text_content", []))
        return {"type": "page_aside_text", "content": text}

    elif block_type == "ref_text":
        text = ori_block.get("content", "") or ori_block.get("text", "")
        return {"type": "list", "list_type": "reference_list", "content": text}

    return None

# ===================== 【父块拆分与合并】 =====================
def split_by_exist_title(elements: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """按标题单次遍历拆分，无额外切片拷贝"""
    chunks = []
    if not elements:
        return chunks

    current = []
    first_title_seen = False

    for elem in elements:
        is_title = elem.get("type") == "title"
        if is_title:
            if current:
                chunks.append(current)
            current = [elem]
            first_title_seen = True
        else:
            if current or not first_title_seen:
                current.append(elem)

    if current:
        chunks.append(current)
    return chunks


def merge_small_chunks(chunks: List[List[Dict[str, Any]]], min_threshold: int) -> List[List[Dict[str, Any]]]:
    """字符口径合并短父块，达到阈值则闭合"""
    if not chunks:
        return []

    result = []
    buffer = []
    buffer_len = 0

    for chunk in chunks:
        chunk_len = get_chunk_char_length(chunk)
        buffer.extend(chunk)
        buffer_len += chunk_len

        if buffer_len >= min_threshold:
            result.append(buffer)
            buffer = []
            buffer_len = 0

    if buffer:
        result.append(buffer)
    return result

# ===================== 【超长元素拆分 - 最终定型规则】 =====================
def split_overlength_elem(elem: Dict[str, Any], max_tokens: int) -> List[Dict[str, Any]]:
    """
    按类型专属规则拆分超长元素，拆分后单元素完整Token数严格≤max_tokens
    通用标记：is_split / split_index / split_total
    """
    elem_type = elem.get("type", "")
    if not elem_type:
        return [elem]

    # 先判断完整长度是否超限
    full_len = get_elem_token_length(elem)
    if full_len <= max_tokens:
        return [elem]

    result = []

    # ---------- 1. 纯文本类 ----------
    if elem_type in ("title", "paragraph", "list", "index",
                     "page_footnote", "page_aside_text", "equation_interline"):
        content = safe_strip(elem.get("content"))
        if not content:
            return [elem]
        # 改为句子粒度拆分，优先保语义完整，长度接近目标值
        chunks = split_text_by_sentences(content, max_tokens)
        for idx, chunk in enumerate(chunks):
            new_elem = elem.copy()
            new_elem["content"] = chunk
            new_elem["is_split"] = True
            new_elem["split_index"] = idx
            new_elem["split_total"] = len(chunks)
            result.append(new_elem)
        return result

    # ---------- 2. 表格 ----------
    elif elem_type == "table":
        cap = safe_strip(elem.get("table_caption"))
        foot = safe_strip(elem.get("table_footnote"))
        html = safe_strip(elem.get("html"))
        if not html:
            return [elem]

        fixed_parts = []
        if cap:
            fixed_parts.append(f"表格标题：{cap}")
        fixed_parts.append("表格内容：")
        if foot:
            fixed_parts.append(f"表格注释：{foot}")
        fixed_text = "\n".join(fixed_parts)
        fixed_tokens = count_tokens(fixed_text)

        if fixed_tokens >= max_tokens:
            return [elem]

        available = max_tokens - fixed_tokens
        chunks = split_text_by_tokens(html, available)

        for idx, chunk in enumerate(chunks):
            new_elem = elem.copy()
            new_elem["html"] = chunk
            new_elem["is_split"] = True
            new_elem["split_index"] = idx
            new_elem["split_total"] = len(chunks)
            result.append(new_elem)
        return result

    # ---------- 3. 图片 ----------
    elif elem_type == "image":
        cap = safe_strip(elem.get("image_caption"))
        foot = safe_strip(elem.get("image_footnote"))
        summary = safe_strip(elem.get("image_summary"))
        if not summary:
            return [elem]

        fixed_parts = []
        if cap:
            fixed_parts.append(f"图片说明：{cap}")
        fixed_parts.append("图片摘要：")
        if foot:
            fixed_parts.append(f"图片注释：{foot}")
        fixed_text = "\n".join(fixed_parts)
        fixed_tokens = count_tokens(fixed_text)

        if fixed_tokens >= max_tokens:
            return [elem]

        available = max_tokens - fixed_tokens
        chunks = split_text_by_tokens(summary, available)

        for idx, chunk in enumerate(chunks):
            new_elem = elem.copy()
            new_elem["image_summary"] = chunk
            new_elem["is_split"] = True
            new_elem["split_index"] = idx
            new_elem["split_total"] = len(chunks)
            result.append(new_elem)
        return result

    # ---------- 4. 图表 ----------
    elif elem_type == "chart":
        cap = safe_strip(elem.get("chart_caption"))
        foot = safe_strip(elem.get("chart_footnote"))
        content_text = safe_strip(elem.get("content"))
        summary_text = safe_strip(elem.get("chart_summary"))

        fixed_parts = []
        if cap:
            fixed_parts.append(f"图表标题：{cap}")
        if content_text:
            fixed_parts.append("图表数据：")
        if summary_text:
            fixed_parts.append("图表摘要：")
        if foot:
            fixed_parts.append(f"图表注释：{foot}")
        fixed_text = "\n".join(fixed_parts)
        fixed_tokens = count_tokens(fixed_text)

        if fixed_tokens >= max_tokens:
            return [elem]

        available_var = max_tokens - fixed_tokens
        if available_var <= 0:
            return [elem]

        content_tokens = count_tokens(content_text) if content_text else 0
        summary_tokens = count_tokens(summary_text) if summary_text else 0
        total_var_tokens = content_tokens + summary_tokens
        if total_var_tokens == 0:
            return [elem]

        content_quota = max(1, int(available_var * content_tokens / total_var_tokens))
        summary_quota = max(1, available_var - content_quota)

        content_chunks_needed = (content_tokens + content_quota - 1) // content_quota if content_tokens > 0 else 0
        summary_chunks_needed = (summary_tokens + summary_quota - 1) // summary_quota if summary_tokens > 0 else 0
        total_chunks = max(content_chunks_needed, summary_chunks_needed, 1)

        if total_chunks == 1:
            return [elem]

        per_content_tokens = max(1, content_tokens // total_chunks) if content_tokens > 0 else 0
        per_summary_tokens = max(1, summary_tokens // total_chunks) if summary_tokens > 0 else 0

        content_chunks = split_text_by_tokens(content_text, per_content_tokens) if content_text else []
        summary_chunks = split_text_by_tokens(summary_text, per_summary_tokens) if summary_text else []

        while len(content_chunks) < total_chunks:
            content_chunks.append("")
        while len(summary_chunks) < total_chunks:
            summary_chunks.append("")

        for idx in range(total_chunks):
            new_elem = elem.copy()
            new_elem["content"] = content_chunks[idx]
            new_elem["chart_summary"] = summary_chunks[idx]
            new_elem["is_split"] = True
            new_elem["split_index"] = idx
            new_elem["split_total"] = total_chunks
            result.append(new_elem)

        return result

    # ---------- 5. 代码/算法 ----------
    elif elem_type in ("code", "algorithm"):
        cap = safe_strip(elem.get("caption"))
        code = safe_strip(elem.get("content"))
        if not code:
            return [elem]

        prefix = "代码标题：" if elem_type == "code" else "算法标题："
        content_prefix = "代码内容：" if elem_type == "code" else "算法内容："
        fixed_parts = []
        if cap:
            fixed_parts.append(f"{prefix}{cap}")
        fixed_parts.append(content_prefix)
        fixed_text = "\n".join(fixed_parts)
        fixed_tokens = count_tokens(fixed_text)

        if fixed_tokens >= max_tokens:
            return [elem]

        available = max_tokens - fixed_tokens
        chunks = split_text_by_tokens(code, available)

        for idx, chunk in enumerate(chunks):
            new_elem = elem.copy()
            new_elem["content"] = chunk
            new_elem["is_split"] = True
            new_elem["split_index"] = idx
            new_elem["split_total"] = len(chunks)
            result.append(new_elem)
        return result

    else:
        return [elem]
# ===================== 【细粒度贪心分块】 =====================
def fine_grained_chunk(elements: List[Dict[str, Any]], target_tokens: int) -> List[List[Dict[str, Any]]]:
    """Token口径贪心拼接 + 尾块兜底合并，避免碎片块"""
    if not elements:
        return []

    all_frags = []
    for elem in elements:
        all_frags.extend(split_overlength_elem(elem, target_tokens))

    chunks = []
    current = []
    current_len = 0

    for frag in all_frags:
        frag_len = get_elem_token_length(frag)

        if current_len == 0:
            current.append(frag)
            current_len += frag_len
            continue

        if current_len + frag_len <= target_tokens:
            current.append(frag)
            current_len += frag_len
        else:
            chunks.append(current)
            current = [frag]
            current_len = frag_len

    if current:
        chunks.append(current)

    # ========== 新增：尾块兜底合并 ==========

    min_tail_tokens = int(target_tokens * MIN_TAIL_RATIO)

    if len(chunks) >= 2:
        last_chunk = chunks[-1]
        last_len = sum(get_elem_token_length(elem) for elem in last_chunk)

        if last_len < min_tail_tokens:
            # 把最后一块合并到前一块
            chunks[-2].extend(chunks[-1])
            chunks.pop()
    # =======================================

    return chunks


def build_fine_chunk_content(elements: List[Dict[str, Any]]) -> str:
    """按规则拼接细粒度块完整文本，与父块纯检索语料格式对齐"""
    parts = []
    for elem in elements:
        if elem.get("type") == "summary":
            continue
        text = _extract_plain_text(elem, elem.get("type", ""))
        if text:
            parts.append(text)
    return "\n".join(parts)


# ===================== 【父块纯检索文本 - 供 BM25 模式 A 使用】 =====================
def strip_html_tags(text: str) -> str:
    """去除 HTML 标签，兼容多行标签与注释"""
    if not text:
        return ""
    # 先移除HTML注释，再移除标签，兼容换行场景
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text, flags=re.DOTALL)
    return text.strip()


def _extract_plain_text(elem: Dict[str, Any], elem_type: str) -> str:
    """提取元素的纯文本（无前缀、表格 HTML 去标签），用于 BM25 检索语料。

    与 _extract_elem_text 的差异：
    - 不加 "表格标题："、"图片摘要：" 等前缀
    - 表格 HTML 去除 <table><tr><td> 等标签
    - 跳过 summary 节点（外层 build_father_chunk_text 控制）
    """
    # ref_text 已在转换阶段统一为 list 类型，此处移除冗余分支
    if elem_type in ("title", "paragraph", "list", "index",
                     "page_footnote", "page_aside_text"):
        return safe_strip(elem.get("content"))

    if elem_type == "table":
        parts = []
        cap = safe_strip(elem.get("table_caption"))
        html = strip_html_tags(safe_strip(elem.get("html")))
        foot = safe_strip(elem.get("table_footnote"))
        if cap: parts.append(cap)
        if html: parts.append(html)
        if foot: parts.append(foot)
        return "\n".join(parts)

    if elem_type == "image":
        parts = []
        cap = safe_strip(elem.get("image_caption"))
        summary = safe_strip(elem.get("image_summary"))
        foot = safe_strip(elem.get("image_footnote"))
        if cap: parts.append(cap)
        if summary: parts.append(summary)
        if foot: parts.append(foot)
        return "\n".join(parts)

    if elem_type == "chart":
        parts = []
        cap = safe_strip(elem.get("chart_caption"))
        data = safe_strip(elem.get("content"))
        summary = safe_strip(elem.get("chart_summary"))
        foot = safe_strip(elem.get("chart_footnote"))
        if cap: parts.append(cap)
        if data: parts.append(data)
        if summary: parts.append(summary)
        if foot: parts.append(foot)
        return "\n".join(parts)

    if elem_type == "equation_interline":
        return safe_strip(elem.get("content"))

    if elem_type in ("code", "algorithm"):
        parts = []
        cap = safe_strip(elem.get("caption"))
        code = safe_strip(elem.get("content"))
        if cap: parts.append(cap)
        if code: parts.append(code)
        return "\n".join(parts)

    return ""


def build_father_chunk_text(chunk: List[Dict[str, Any]]) -> str:
    """构建父块纯检索文本：不含 summary 节点，按元素原始顺序拼接"""
    pieces = []
    for elem in chunk:
        if elem.get("type") == "summary":
            continue
        text = _extract_plain_text(elem, elem.get("type", ""))
        if text:
            pieces.append(text)
    return "\n".join(pieces)

# ===================== 【摘要生成 - 改造为动态字数】 =====================
def gen_chunk_summary(chunk_text: str, chunk_total_token: int) -> str:
    """根据父块纯文本Token数动态计算摘要目标字数，带上下限约束，与元数据口径对齐"""
    if not chunk_text.strip():
        return "当前文档块无有效内容"

    # 直接使用传入的纯文本Token数（与父块元数据 total_token_count 完全一致）
    base_words = int(chunk_total_token * CHUNK_SUMMARY_SCALE_RATIO)
    # 上下限裁剪
    target_words = max(CHUNK_SUMMARY_MIN_WORDS, min(base_words, CHUNK_SUMMARY_MAX_WORDS))
    # 填充动态提示词模板
    prompt = CHUNK_SUMMARY_PROMPT_TPL.format(target_words=target_words, content=chunk_text)
    res = call_llm(prompt=prompt, stream=False, max_tokens=LLM_GEN_MAX_TOKENS)
    return res if res else CHUNK_SUMMARY_FAIL

# ===================== 【主流程】 =====================
def run_process(raw_data: List[Any]):
    """gen_father_chunk 主流程：读取 MinerU JSON → 标准化 → 父块拆分 → 摘要 → 细粒度分块 → 导出"""
    # 1. 合并页面元素
    raw_elements = []
    if isinstance(raw_data, list):
        for page in raw_data:
            if isinstance(page, list):
                raw_elements.extend(page)
            else:
                raw_elements.append(page)
    else:
        raw_elements = [raw_data]

    # 2. 预过滤无效元素，再标准化解析 + 多模态摘要生成（减少无用计算）
    before_filter = len(raw_elements)
    raw_elements = [e for e in raw_elements if e.get("type") not in FILTER_ELEMENT_TYPES]
    print(f"🧹 预过滤无效元素：{before_filter} → {len(raw_elements)} 条（过滤：{FILTER_ELEMENT_TYPES}）")

    converted = []
    for elem in raw_elements:
        res = convert_single_element(elem)
        if res:
            converted.append(res)

    if not converted:
        print("⚠️ 无有效文档内容")
        return

    # 3. 父块拆分与合并
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(FATHER_TEXT_FOLDER, exist_ok=True)
    title_chunks = split_by_exist_title(converted)
    father_chunks = merge_small_chunks(title_chunks, MIN_CHUNK_MERGE_THRESHOLD)
    print(f"✅ 父块：按标题拆分 {len(title_chunks)} 块，合并后共 {len(father_chunks)} 块（阈值 {MIN_CHUNK_MERGE_THRESHOLD} 字符）")

    # 4. 导出父块【空块自动跳过 + 元数据基于纯检索文本计算】
    valid_father_chunks = []  # 记录有效父块，用于后续细粒度分块
    valid_father_chunk_ids = []  # 对应有效父块的 chunk_id（无后缀）
    for idx, chunk in enumerate(father_chunks):
        num = idx + 1
        file_name = f"{num:05d}.json"
        save_path = os.path.join(OUTPUT_FOLDER, file_name)

        title_count = sum(1 for e in chunk if e.get("type") == "title")
        # 预计算纯检索文本，用于空块判断和元数据统计
        plain_content = build_father_chunk_text(chunk)
        if not plain_content.strip():
            print(f"⚠️ 跳过空父块 {file_name}，无有效检索文本")
            continue

        # 元数据基于纯检索文本计算，与content字段严格对应
        total_char_count = len(plain_content)
        total_token_count = count_tokens(plain_content)

        if title_count == 0:
            merge_type = "no_title_prefix"
        elif title_count == 1:
            merge_type = "single_title"
        else:
            merge_type = "multi_title_merged"

        text = extract_chunk_all_text(chunk)
        # 动态生成摘要
        summary_text = gen_chunk_summary(text, total_token_count)

        summary_node = {
            "type": "summary",
            "content": summary_text,
            "title_count": title_count,
            "merge_type": merge_type,
            "total_char_count": total_char_count,
            "total_token_count": total_token_count
        }
        output = [summary_node] + chunk

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        # 同步写一份纯检索文本（供 BM25 模式 A 直接读 content，无需解析父块 JSON）
        titles = [
            e.get("content", "").strip()
            for e in chunk
            if e.get("type") == "title" and e.get("content", "").strip()
        ]
        father_text_obj = {
            "type": "father_chunk_text",
            "file_name": file_name,
            "chunk_id": file_name.replace(".json", ""),
            "content": plain_content,
            "titles": titles,
            "summary": summary_text,
            "total_char_count": total_char_count,
            "total_token_count": total_token_count,
            "merge_type": merge_type,
        }
        text_save_path = os.path.join(FATHER_TEXT_FOLDER, file_name)
        with open(text_save_path, "w", encoding="utf-8") as f:
            json.dump(father_text_obj, f, ensure_ascii=False, indent=2)

        # 记录有效父块，用于细粒度分块
        valid_father_chunks.append(chunk)
        valid_father_chunk_ids.append(file_name.replace(".json", ""))

        print(f"📄 父块 {file_name} | 类型：{merge_type} | 字符：{total_char_count} | Token：{total_token_count} | 标题数：{title_count}")

    # 更新为有效父块列表
    father_chunks = valid_father_chunks
    father_chunk_ids = valid_father_chunk_ids
    print(f"✅ 有效父块共 {len(father_chunks)} 个（已跳过空块）")

    # 5. 细粒度分块导出
    os.makedirs(FINE_OUTPUT_FOLDER, exist_ok=True)
    global_idx = 1
    fine_index_list = []
    unit = "token" if TOKENIZER_AVAILABLE else "字符"
    print(f"\n✅ 细粒度分块：目标 {FINE_CHUNK_TARGET_LENGTH} {unit}，按父块逐一生成")

    for father_idx, father_chunk in enumerate(father_chunks):
        father_id = father_chunk_ids[father_idx]  # 与父块chunk_id保持一致，无.json后缀
        fine_chunks = fine_grained_chunk(father_chunk, FINE_CHUNK_TARGET_LENGTH)

        for local_idx, fine_chunk in enumerate(fine_chunks):
            file_name = f"{global_idx:05d}.json"
            save_path = os.path.join(FINE_OUTPUT_FOLDER, file_name)

            content_text = build_fine_chunk_content(fine_chunk)
            actual_len = count_tokens(content_text)

            output_obj = {
                "type": "chunk_meta",
                "father_chunk_id": father_id,  # 与父块chunk_id一致，保证BM25模式B匹配正常
                "fine_global_index": global_idx,
                "fine_local_index": local_idx + 1,
                "target_length": FINE_CHUNK_TARGET_LENGTH,
                "length_unit": unit,
                "actual_length": actual_len,
                "content": content_text
            }

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(output_obj, f, ensure_ascii=False, indent=2)

            fine_index_list.append({
                "fine_global_index": global_idx,
                "file_name": file_name,
                "father_chunk_id": father_id,  # 索引文件同步统一ID格式
                "fine_local_index": local_idx + 1,
                "actual_length": actual_len,
                "length_unit": unit,
                "element_count": len(fine_chunk)
            })

            print(f"📄 细粒度 {file_name} | 父块 {father_id} | 实际 {actual_len} {unit}")
            global_idx += 1

    # 6. 生成全局索引
    index_path = os.path.join(FINE_OUTPUT_FOLDER, "index.json")
    index_data = {
        "target_length": FINE_CHUNK_TARGET_LENGTH,
        "length_unit": unit,
        "total_father_chunks": len(father_chunks),
        "total_fine_chunks": len(fine_index_list),
        "chunks": fine_index_list
    }
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)

    print(f"\n📑 细粒度索引已生成：{index_path}")
    print(f"✅ 全部处理完成，总计 {len(fine_index_list)} 个细粒度块")

# ===================== 入口 =====================
if __name__ == "__main__":
    try:
        with open(JSON_FILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"📂 读取文件：{JSON_FILE_PATH}")
        run_process(data)
    except FileNotFoundError:
        print(f"❌ 文件不存在：{JSON_FILE_PATH}")
    except json.JSONDecodeError:
        print(f"❌ JSON格式错误：{JSON_FILE_PATH}")
    except Exception as e:
        print(f"❌ 运行异常：{str(e)}")