"""
父块导入脚本（结构化完整版）
======================
- doc_name 参与全文检索（多字段：keyword + text）
- content_text 检索用 + content_struct 拼装用
- 图片存绝对路径
- 导入前打印 ES 原始数据样例
"""

import os
import json
import re
import time
from typing import List, Dict, Any

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from openai import OpenAI


# ===================== 配置区 =====================
ES_HOST = "http://10.20.2.11:9200"
INDEX_NAME = "doc_father_chunk_hybrid"

# 文档根目录（递归查找 father_chunk 子目录）
ROOT_DIR = "/root/lgc/aaaaaaa_new_rag/file_20260717"
FATHER_CHUNK_SUBDIR = "father_chunk"

# 是否重建索引
REBUILD_INDEX = True

# 向量模型配置
VECTOR_DIM = 1024
VLLM_BASE_URL = "http://10.20.2.11:7002/v1"
VLLM_API_KEY = "EMPTY"
EMBED_MODEL = "bge-m3"
EMBED_BATCH_SIZE = 8

# 单条文本最大字符数（防止超 8192 token）
MAX_CHARS = 5000

# 导入前打印几个样例
PRINT_SAMPLE_COUNT = 2

# =================================================================


# ===================== 向量客户端（延迟初始化） =====================
_embed_client = None


def get_embed_client():
    global _embed_client
    if _embed_client is None:
        _embed_client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    return _embed_client


def get_embeddings(texts: List[str]) -> List[List[float]]:
    client = get_embed_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


# ===================== 工具函数 =====================
def strip_html_tags(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', '', text, flags=re.DOTALL)
    return text.strip()


def strip_html_tags_keep_table(text: str) -> str:
    """去除 HTML 标签，但保留表格相关标签（table/tr/td/th/thead/tbody/tfoot/caption/colgroup/col）"""
    if not text:
        return ""
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    # 保留表格相关标签，去除其他标签
    table_tags = r'<\s*/?\s*(table|tr|td|th|thead|tbody|tfoot|caption|colgroup|col)(\s[^>]*)?>'
    # 先提取所有标签，判断是否为表格标签
    def _replace_tag(match):
        tag_content = match.group(0)
        # 匹配到的是表格相关标签，保留
        if re.match(table_tags, tag_content, re.IGNORECASE):
            return tag_content
        # 非表格标签，去除
        return ''
    text = re.sub(r'<[^>]+>', _replace_tag, text, flags=re.DOTALL)
    return text.strip()


def safe_strip(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


# ===================== 索引 Mapping =====================
INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 3,
        "number_of_replicas": 0,
        "analysis": {
            "analyzer": {
                "ik_index": {"type": "custom", "tokenizer": "standard"},
                "ik_search": {"type": "custom", "tokenizer": "standard"}
            }
        },
    },
    "mappings": {
        "properties": {
            "chunk_id":          {"type": "keyword"},
            "file_id":           {"type": "keyword"},

            # doc_name 多字段：keyword 精确匹配 + text 全文检索
            "doc_name": {
                "type": "keyword",
                "fields": {
                    "text": {
                        "type": "text",
                        "analyzer": "ik_index",
                        "search_analyzer": "ik_search",
                    }
                }
            },

            "merge_type":        {"type": "keyword"},
            "title_count":       {"type": "integer"},
            "total_token_count": {"type": "integer"},
            "total_char_count":  {"type": "integer"},

            "summary": {
                "type": "text",
                "analyzer": "ik_index",
                "search_analyzer": "ik_search",
            },

            "content_text": {
                "type": "text",
                "analyzer": "ik_index",
                "search_analyzer": "ik_search",
            },

            # 结构化内容（只存不索引，含图片绝对路径）
            "content_struct": {"type": "object", "enabled": False},

            "content_vector": {
                "type": "dense_vector",
                "dims": VECTOR_DIM,
                "index": True,
                "similarity": "cosine"
            },

            "file_directory":    {"type": "keyword"},
            "extracted_time":    {"type": "keyword"},

            "create_time": {"type": "date", "format": "epoch_second"}
        }
    }
}


# ===================== 索引操作 =====================
def create_index(es: Elasticsearch, force: bool = False, index_name: str = None, mapping: dict = None):
    """创建或重建 ES 索引（可指定索引名称和 mapping，默认使用父块配置）"""
    _name = index_name or INDEX_NAME
    _mapping = mapping or INDEX_MAPPING
    exists = es.indices.exists(index=_name)
    if exists and force:
        es.indices.delete(index=_name)
        print(f"🗑️  已删除旧索引：{_name}")
    if not es.indices.exists(index=_name):
        es.indices.create(index=_name, body=_mapping)
        print(f"✅ 索引创建成功：{_name}")
    else:
        print(f"ℹ️  索引已存在：{_name}")


# ===================== 结构化数组 → 纯文本（用于检索） =====================
def build_content_text(content_struct: List[Dict]) -> str:
    parts = []
    for elem in content_struct:
        t = elem.get("type", "")

        if t in ("title", "paragraph", "list", "index",
                 "page_footnote", "page_aside_text"):
            text = safe_strip(elem.get("content"))
            if text:
                parts.append(text)

        elif t == "table":
            cap = safe_strip(elem.get("table_caption"))
            html = strip_html_tags_keep_table(safe_strip(elem.get("html")))
            summary = safe_strip(elem.get("table_summary"))
            foot = safe_strip(elem.get("table_footnote"))
            if cap: parts.append(cap)
            if html: parts.append(html)
            if summary: parts.append(summary)
            if foot: parts.append(foot)

        elif t == "image":
            cap = safe_strip(elem.get("image_caption"))
            summary = safe_strip(elem.get("image_summary"))
            foot = safe_strip(elem.get("image_footnote"))
            if cap: parts.append(cap)
            if summary: parts.append(summary)
            if foot: parts.append(foot)

        elif t == "chart":
            cap = safe_strip(elem.get("chart_caption"))
            data = safe_strip(elem.get("content"))
            summary = safe_strip(elem.get("chart_summary"))
            foot = safe_strip(elem.get("chart_footnote"))
            if cap: parts.append(cap)
            if data: parts.append(data)
            if summary: parts.append(summary)
            if foot: parts.append(foot)

        elif t == "equation_interline":
            text = safe_strip(elem.get("content"))
            if text:
                parts.append(text)

        elif t in ("code", "algorithm"):
            cap = safe_strip(elem.get("caption"))
            code = safe_strip(elem.get("content"))
            if cap: parts.append(cap)
            if code: parts.append(code)

    return "\n".join(parts)


# ===================== 递归读取所有父块 =====================
def load_all_father_chunks(root_dir: str) -> List[Dict]:
    all_chunks = []
    doc_count = 0

    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"根目录不存在：{root_dir}")

    for dirpath, _, filenames in os.walk(root_dir):
        if os.path.basename(dirpath) != FATHER_CHUNK_SUBDIR:
            continue

        doc_name = os.path.basename(os.path.dirname(dirpath))
        doc_dir = os.path.dirname(dirpath)  # 文档根目录，用于拼图片绝对路径
        doc_chunks = 0

        for fname in sorted(filenames):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(dirpath, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)  # 数组，第一个是 summary

            summary_node = data[0]

            # 新结构：[summary, chunk_text, elem1, elem2, ...]
            # - chunk_text 节点存父块纯文本正文（chunk service 写盘时已经拼好）
            # - 其他元素是原始标准化元素
            content_text = ""
            content_struct = []
            for elem in data[1:]:
                etype = elem.get("type", "")
                if etype == "chunk_text":
                    content_text = elem.get("content", "")
                else:
                    content_struct.append(elem)

            # 老格式兼容：如果没找到 chunk_text 节点（老产物），从 summary_node 读或重新拼
            if not content_text:
                content_text = summary_node.get("content_text", "") or build_content_text(content_struct)

            # ===== 图片相对路径 → 绝对路径 =====
            for elem in content_struct:
                if elem.get("type") == "image" and elem.get("image_source"):
                    rel_path = elem["image_source"]
                    abs_path = os.path.abspath(os.path.join(doc_dir, rel_path))
                    elem["image_source"] = abs_path
            # =================================

            chunk_id = fname.replace(".json", "")

            all_chunks.append({
                "chunk_id": chunk_id,
                "doc_name": doc_name,
                "merge_type": summary_node.get("merge_type", ""),
                "title_count": summary_node.get("title_count", 0),
                "total_token_count": summary_node.get("total_token_count", 0),
                "total_char_count": summary_node.get("total_char_count", 0),
                "summary": summary_node.get("content", ""),
                "content_text": content_text,
                "content_struct": content_struct,  # 含绝对路径
                "create_time": int(time.time())
            })
            doc_chunks += 1

        if doc_chunks > 0:
            print(f"   📄 {doc_name}：{doc_chunks} 个父块")
            doc_count += 1

    print(f"\n📂 共扫描到 {doc_count} 个文档，{len(all_chunks)} 个父块")
    return all_chunks


# ===================== 打印 ES 原始数据样例 =====================
def print_samples(chunks: List[Dict], count: int = PRINT_SAMPLE_COUNT):
    """打印前 N 条 ES 原始格式数据，向量和长字段做缩略"""
    print(f"\n{'='*70}")
    print(f"📋 ES 原始数据样例（前 {min(count, len(chunks))} 条，长字段已缩略）")
    print(f"{'='*70}")

    for i, c in enumerate(chunks[:count], 1):
        print(f"\n{'─'*60}")
        print(f"【样例 {i}】_id = {c['doc_name']}_{c['chunk_id']}")
        print(f"{'─'*60}")

        sample = {}
        for k, v in c.items():
            if k == "content_vector":
                if v and len(v) > 0:
                    sample[k] = f"[ {v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f}, ... ]  (共 {len(v)} 维)"
                else:
                    sample[k] = "[]  (尚未生成)"
            elif k == "content_struct":
                sample[k] = v
            elif k in ("content_text", "summary"):
                if len(v) > 300:
                    sample[k] = v[:300] + f"... (共{len(v)}字，已截断)"
                else:
                    sample[k] = v
            else:
                sample[k] = v

        print(json.dumps(sample, ensure_ascii=False, indent=2))

    print(f"\n{'='*70}\n")


# ===================== 批量生成向量（含 doc_name） =====================
def add_vectors_to_chunks(chunks: List[Dict]) -> List[Dict]:
    print(f"\n🧠 开始生成向量（模型：{EMBED_MODEL}，维度：{VECTOR_DIM}）...")
    start = time.time()

    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i:i+EMBED_BATCH_SIZE]
        texts = []
        for c in batch:
            # 文件名 + 摘要 + 正文，一起生成向量，语义更全
            full_text = c["doc_name"] + "\n" + c["summary"] + "\n" + c["content_text"]
            if len(full_text) > MAX_CHARS:
                full_text = full_text[:MAX_CHARS]
            texts.append(full_text)

        try:
            vectors = get_embeddings(texts)
            for c, vec in zip(batch, vectors):
                c["content_vector"] = vec
        except Exception as e:
            print(f"   ⚠️  批次 {i} 批量失败，逐条重试：{e}")
            for idx, c in enumerate(batch):
                try:
                    single_text = texts[idx][:MAX_CHARS]
                    vec = get_embeddings([single_text])[0]
                    c["content_vector"] = vec
                except Exception as e2:
                    print(f"      ❌ {c['doc_name']}/{c['chunk_id']} 生成失败：{e2}")
                    c["content_vector"] = [0.0] * VECTOR_DIM

        done = min(i + EMBED_BATCH_SIZE, len(chunks))
        if done % 20 == 0 or done == len(chunks):
            print(f"   已生成 {done}/{len(chunks)}")

    print(f"✅ 向量生成完成，耗时 {time.time()-start:.2f}s")
    return chunks


# ===================== 批量导入 ES =====================
def bulk_import(es: Elasticsearch, chunks: List[Dict], index_name: str = None) -> int:
    _index = index_name or INDEX_NAME
    actions = []
    for c in chunks:
        actions.append({
            "_index": _index,
            "_id": f"{c['doc_name']}_{c['chunk_id']}",
            "_source": c
        })

    success, failed = bulk(es, actions, chunk_size=100, refresh=True)
    if failed:
        print(f"⚠️  失败 {len(failed)} 条")
    print(f"✅ 导入完成：成功 {success} 条")
    return success


# ===================== 主入口 =====================
def main():
    es = Elasticsearch([ES_HOST])
    print(f"🔗 连接 ES：{ES_HOST}")
    print(f"   状态：{es.ping()}")

    create_index(es, force=REBUILD_INDEX)

    print(f"\n📂 扫描目录：{ROOT_DIR}")
    chunks = load_all_father_chunks(ROOT_DIR)

    if not chunks:
        print("❌ 没有找到任何父块 JSON")
        return

    # 向量生成前打印样例
    print_samples(chunks)

    chunks = add_vectors_to_chunks(chunks)

    # 向量生成后再打印一次样例
    print_samples(chunks)

    bulk_import(es, chunks)

    print(f"\n🎉 父块全部导入完成")
    print(f"   ✅ doc_name 参与全文检索（权重最高）")
    print(f"   ✅ 向量包含文件名语义")
    print(f"   ✅ 图片存绝对路径，可直接读取")


if __name__ == "__main__":
    main()