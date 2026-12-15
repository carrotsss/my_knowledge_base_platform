"""
gen_chunk_utils.py - gen_* 系列分块器共享工具模块

提供基于 unstructured 解析格式 JSON 的通用输出流水线：
  - 分词器初始化与 Token 计量
  - 父块合并小块
  - LLM 摘要生成
  - 细粒度子块拆分（贪心 + 尾块合并）
  - 文件导出与索引生成

供 gen_design_chunker / gen_semantic_chunker / gen_hierarchy_chunker 复用。
与 gen_father_chunk.py 完全独立，仅思路参考。
"""

import json
import os
import re
from typing import List, Dict, Any

from llm_client import call_llm

# ===================== 【全局配置】 =====================

# 分块阈值
MIN_CHUNK_MERGE_THRESHOLD = 1200   # 父块最小合并阈值（字符）
FINE_CHUNK_TARGET_LENGTH = 512     # 细粒度分块目标长度（Token）
MIN_TAIL_RATIO = 0.4               # 尾块最小长度比例

# 分词器路径（自动检测运行环境）
import platform
if platform.system() == "Linux":
    TOKENIZER_PATH = '/data/modelscope/Qwen3.6-27B-FP8'
else:
    # Windows 本地开发环境：按优先级搜索常见位置
    _CANDIDATE_PATHS = [
        r'D:\models\Qwen3.6-27B-FP8',
        r'C:\models\Qwen3.6-27B-FP8',
        os.path.join(os.path.expanduser('~'), '.cache', 'modelscope', 'Qwen3.6-27B-FP8'),
    ]
    TOKENIZER_PATH = next((p for p in _CANDIDATE_PATHS if os.path.isdir(p)), None)

# 过滤元素类型
FILTER_ELEMENT_TYPES = {"page_header", "page_footer", "page_number"}

# LLM 配置
LLM_GEN_MAX_TOKENS = 5120
CHUNK_SUMMARY_SCALE_RATIO = 0.25
CHUNK_SUMMARY_MIN_WORDS = 50
CHUNK_SUMMARY_MAX_WORDS = 600
CHUNK_SUMMARY_PROMPT_TPL = (
    "请总结下面文档内容包含的全部核心信息，输出纯中文，后续会依靠这份摘要快速判断文档是否需要精读。"
    "输出字数控制在 {target_words} 字以内，禁止编造不存在内容；若原文简短无实质信息，摘要可简短。"
    "文档内容如下：\n##############\n{content}\n#############"
)
CHUNK_SUMMARY_FAIL = "文档块摘要生成失败"

# 文本截断配置
MAX_CHUNK_TEXT_LENGTH = 50000
ELEM_TRUNCATE_LENGTH = 500

# ===================== 【分词器初始化】 =====================
tokenizer = None
TOKENIZER_AVAILABLE = False

if TOKENIZER_PATH and os.path.isdir(TOKENIZER_PATH):
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
        TOKENIZER_AVAILABLE = True
        print(f"✅ 分词器加载成功: {TOKENIZER_PATH}，细粒度分块使用 Token 计量")
    except Exception as e:
        print(f"⚠️ 分词器加载失败，细粒度分块回退到字符长度模式: {str(e)}")
else:
    print(f"⚠️ 分词器路径不存在: {TOKENIZER_PATH}，细粒度分块回退到字符长度模式")
    print(f"   提示: 如需精确 Token 计量，请将 Qwen3.6-27B-FP8 模型下载到本地，并修改 TOKENIZER_PATH")


# ===================== 【基础工具函数】 =====================

def count_tokens(text: str) -> int:
    """计算文本 Token 数，分词器不可用时回退字符数"""
    if not TOKENIZER_AVAILABLE or not text.strip():
        return len(text)
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return len(text)


def split_text_by_tokens(text: str, max_tokens: int) -> List[str]:
    """按 Token 数拆分文本，异常回退字符拆分"""
    if not TOKENIZER_AVAILABLE:
        return [text[i:i + max_tokens] for i in range(0, len(text), max_tokens)]
    if not text.strip():
        return [text]
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i + max_tokens]
            chunks.append(tokenizer.decode(chunk_tokens))
        return chunks
    except Exception:
        return [text[i:i + max_tokens] for i in range(0, len(text), max_tokens)]


# 大文本快速拆分阈值：超过此长度的文本跳过正则分句，直接按长度切分
FAST_SPLIT_THRESHOLD = 8000
# 句末标点密度阈值：每 N 个字符至少有 1 个句末标点才走正则分句
SENTENCE_DENSITY_THRESHOLD = 200


def split_sentences(text: str) -> List[str]:
    """中文智能分句（大文本自动降级为按长度切，避免正则回溯卡死）"""
    if not text.strip():
        return []
    # 大文本快速路径：标点稀疏时跳过正则，直接按固定长度切
    if len(text) > FAST_SPLIT_THRESHOLD:
        punct_count = sum(1 for c in text if c in '。！？；……')
        density = len(text) / max(punct_count, 1)
        if density > SENTENCE_DENSITY_THRESHOLD:
            # 标点太稀疏，正则极慢，回退到按长度切分
            return [text[i:i + FAST_SPLIT_THRESHOLD] for i in range(0, len(text), FAST_SPLIT_THRESHOLD)]
    sentence_pattern = "[^。！？；……]*[。！？；……][""''」）)]*"
    sentences = re.findall(sentence_pattern, text)
    remaining = re.sub(sentence_pattern, '', text).strip()
    if remaining:
        sentences.append(remaining)
    return [s.strip() for s in sentences if s.strip()]


def split_text_by_sentences(text: str, max_tokens: int) -> List[str]:
    """句子粒度拆分文本，优先拼接完整句子；大文本自动降级"""
    if not text.strip():
        return [text]
    # 超大文本直接走按长度切分，完全跳过正则
    if len(text) > FAST_SPLIT_THRESHOLD:
        punct_count = sum(1 for c in text if c in '。！？；……')
        density = len(text) / max(punct_count, 1)
        if density > SENTENCE_DENSITY_THRESHOLD:
            return split_text_by_tokens(text, max_tokens)
    sentences = split_sentences(text)
    if not sentences:
        return [text]
    chunks = []
    current_chunk = []
    current_len = 0
    for sent in sentences:
        sent_len = count_tokens(sent)
        if current_len == 0:
            current_chunk.append(sent)
            current_len = sent_len
            continue
        if current_len + sent_len <= max_tokens:
            current_chunk.append(sent)
            current_len += sent_len
        else:
            chunks.append("".join(current_chunk))
            current_chunk = [sent]
            current_len = sent_len
    if current_chunk:
        chunks.append("".join(current_chunk))
    final_chunks = []
    for chunk in chunks:
        if count_tokens(chunk) <= max_tokens:
            final_chunks.append(chunk)
        else:
            final_chunks.extend(split_text_by_tokens(chunk, max_tokens))
    return final_chunks


# ===================== 【元素文本提取】 =====================

def extract_elem_text(elem: Dict[str, Any]) -> str:
    """提取单个元素的纯文本内容（unstructured 格式，简化版）"""
    return elem.get("content", "").strip()


def get_elem_token_length(elem: Dict[str, Any]) -> int:
    """单个元素 Token 长度"""
    text = extract_elem_text(elem)
    return count_tokens(text) if text else 0


def get_chunk_char_length(chunk: List[Dict[str, Any]]) -> int:
    """父块字符长度（合并阈值用）"""
    return sum(len(extract_elem_text(e)) for e in chunk)


def extract_chunk_all_text(chunk: List[Dict[str, Any]]) -> str:
    """提取父块全部文本（用于摘要生成），超长截断"""
    pieces = []
    for elem in chunk:
        text = extract_elem_text(elem)
        if text:
            if len(text) > ELEM_TRUNCATE_LENGTH:
                text = text[:ELEM_TRUNCATE_LENGTH] + "..."
            pieces.append(text)
    total = sum(len(p) for p in pieces)
    if total > MAX_CHUNK_TEXT_LENGTH:
        result = []
        acc = 0
        for p in pieces:
            if acc + len(p) > MAX_CHUNK_TEXT_LENGTH:
                result.append(p[:MAX_CHUNK_TEXT_LENGTH - acc] + "...")
                break
            result.append(p)
            acc += len(p)
        return "\n".join(result)
    return "\n".join(pieces)


def build_father_chunk_text(chunk: List[Dict[str, Any]]) -> str:
    """构建父块纯检索文本"""
    pieces = []
    for elem in chunk:
        text = extract_elem_text(elem)
        if text:
            pieces.append(text)
    return "\n".join(pieces)


# ===================== 【父块拆分与合并】 =====================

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


# ===================== 【超长元素拆分】 =====================

def split_overlength_elem(elem: Dict[str, Any], max_tokens: int) -> List[Dict[str, Any]]:
    """拆分超长元素（句子粒度），标注 is_split"""
    content = extract_elem_text(elem)
    if not content or count_tokens(content) <= max_tokens:
        return [elem]
    chunks = split_text_by_sentences(content, max_tokens)
    result = []
    for idx, chunk in enumerate(chunks):
        new_elem = elem.copy()
        new_elem["content"] = chunk
        new_elem["is_split"] = True
        new_elem["split_index"] = idx
        new_elem["split_total"] = len(chunks)
        result.append(new_elem)
    return result


# ===================== 【细粒度贪心分块】 =====================

def fine_grained_chunk(elements: List[Dict[str, Any]], target_tokens: int) -> List[List[Dict[str, Any]]]:
    """Token 口径贪心拼接 + 尾块兜底合并"""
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
    # 尾块兜底合并
    min_tail_tokens = int(target_tokens * MIN_TAIL_RATIO)
    if len(chunks) >= 2:
        last_len = sum(get_elem_token_length(e) for e in chunks[-1])
        if last_len < min_tail_tokens:
            chunks[-2].extend(chunks[-1])
            chunks.pop()
    return chunks


def build_fine_chunk_content(elements: List[Dict[str, Any]]) -> str:
    """拼接细粒度块内容文本"""
    parts = []
    for elem in elements:
        text = extract_elem_text(elem)
        if text:
            parts.append(text)
    return "\n".join(parts)


# ===================== 【LLM 摘要生成】 =====================

def gen_chunk_summary(chunk_text: str, chunk_total_token: int) -> str:
    """根据父块 Token 数动态计算摘要目标字数，调用 LLM 生成"""
    if not chunk_text.strip():
        return "当前文档块无有效内容"
    base_words = int(chunk_total_token * CHUNK_SUMMARY_SCALE_RATIO)
    target_words = max(CHUNK_SUMMARY_MIN_WORDS, min(base_words, CHUNK_SUMMARY_MAX_WORDS))
    prompt = CHUNK_SUMMARY_PROMPT_TPL.format(target_words=target_words, content=chunk_text)
    print(f"  📞 调用 LLM 生成摘要 (目标字数: {target_words}, token: {chunk_total_token})")
    res = call_llm(prompt=prompt, stream=False, max_tokens=LLM_GEN_MAX_TOKENS)
    if res:
        print(f"  ✅ 摘要生成成功: {res[:50]}...")
    else:
        print(f"  ❌ LLM 返回空，使用失败兜底")
    return res if res else CHUNK_SUMMARY_FAIL


# ===================== 【共享输出流水线】 =====================

def run_output_pipeline(
    elements: List[Dict[str, Any]],
    groups: List[List[Dict[str, Any]]],
    output_folder: str,
    father_text_folder: str,
    fine_output_folder: str,
    min_merge_threshold: int = MIN_CHUNK_MERGE_THRESHOLD,
    fine_target_length: int = FINE_CHUNK_TARGET_LENGTH,
):
    """
    共享输出流水线：父块合并 → LLM 摘要 → 细粒度子块 → 文件导出 + 索引

    Args:
        elements: 标准化后的元素列表（unstructured 格式）
        groups: 预分组结果（来自各分块策略的章节切分）
        output_folder: 父块输出目录
        father_text_folder: 父块纯检索文本目录
        fine_output_folder: 细粒度块输出目录
        min_merge_threshold: 父块最小合并阈值（字符）
        fine_target_length: 细粒度分块目标长度
    """
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(father_text_folder, exist_ok=True)

    # 1. 合并小块
    father_chunks = merge_small_chunks(groups, min_merge_threshold)
    print(f"✅ 父块：分组 {len(groups)} 块，合并后共 {len(father_chunks)} 块（阈值 {min_merge_threshold} 字符）")

    # 2. 导出父块 + 生成摘要
    valid_father_chunks = []
    valid_father_chunk_ids = []

    for idx, chunk in enumerate(father_chunks):
        num = idx + 1
        file_name = f"{num:05d}.json"
        save_path = os.path.join(output_folder, file_name)

        title_count = sum(1 for e in chunk if e.get("type") == "title")
        plain_content = build_father_chunk_text(chunk)
        if not plain_content.strip():
            print(f"⚠️ 跳过空父块 {file_name}，无有效检索文本")
            continue

        total_char_count = len(plain_content)
        total_token_count = count_tokens(plain_content)

        if title_count == 0:
            merge_type = "no_title_prefix"
        elif title_count == 1:
            merge_type = "single_title"
        else:
            merge_type = "multi_title_merged"

        # 生成 LLM 摘要
        text = extract_chunk_all_text(chunk)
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

        # 纯检索文本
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
        text_save_path = os.path.join(father_text_folder, file_name)
        with open(text_save_path, "w", encoding="utf-8") as f:
            json.dump(father_text_obj, f, ensure_ascii=False, indent=2)

        valid_father_chunks.append(chunk)
        valid_father_chunk_ids.append(file_name.replace(".json", ""))
        print(f"📄 父块 {file_name} | 类型：{merge_type} | 字符：{total_char_count} | Token：{total_token_count} | 标题数：{title_count}")

    father_chunks = valid_father_chunks
    father_chunk_ids = valid_father_chunk_ids
    print(f"✅ 有效父块共 {len(father_chunks)} 个（已跳过空块）")

    # 3. 细粒度分块导出
    os.makedirs(fine_output_folder, exist_ok=True)
    global_idx = 1
    fine_index_list = []
    unit = "token" if TOKENIZER_AVAILABLE else "字符"
    print(f"\n✅ 细粒度分块：目标 {fine_target_length} {unit}，按父块逐一生成")

    for father_idx, father_chunk in enumerate(father_chunks):
        father_id = father_chunk_ids[father_idx]
        fine_chunks = fine_grained_chunk(father_chunk, fine_target_length)

        for local_idx, fine_chunk in enumerate(fine_chunks):
            file_name = f"{global_idx:05d}.json"
            save_path = os.path.join(fine_output_folder, file_name)

            content_text = build_fine_chunk_content(fine_chunk)
            actual_len = count_tokens(content_text)

            # 为细粒度块生成 LLM 摘要
            fine_summary = gen_chunk_summary(content_text, actual_len)

            output_obj = {
                "type": "chunk_meta",
                "father_chunk_id": father_id,
                "fine_global_index": global_idx,
                "fine_local_index": local_idx + 1,
                "target_length": fine_target_length,
                "length_unit": unit,
                "actual_length": actual_len,
                "content": content_text,
                "summary": fine_summary
            }

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(output_obj, f, ensure_ascii=False, indent=2)

            fine_index_list.append({
                "fine_global_index": global_idx,
                "file_name": file_name,
                "father_chunk_id": father_id,
                "fine_local_index": local_idx + 1,
                "actual_length": actual_len,
                "length_unit": unit,
                "element_count": len(fine_chunk)
            })

            print(f"📄 细粒度 {file_name} | 父块 {father_id} | 实际 {actual_len} {unit}")
            global_idx += 1

    # 4. 生成全局索引
    index_path = os.path.join(fine_output_folder, "index.json")
    index_data = {
        "target_length": fine_target_length,
        "length_unit": unit,
        "total_father_chunks": len(father_chunks),
        "total_fine_chunks": len(fine_index_list),
        "chunks": fine_index_list
    }
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)

    print(f"\n📑 细粒度索引已生成：{index_path}")
    print(f"✅ 全部处理完成，总计 {len(fine_index_list)} 个细粒度块")
