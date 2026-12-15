"""
细粒度子块导入脚本
读取 fine_chunk/ 目录，导入到 doc_fine_chunk_hybrid 索引
"""

import os
import json
import sys
from typing import List, Dict

from elasticsearch import Elasticsearch
from openai import OpenAI


# ===================== 配置 =====================
ES_HOST = "http://10.20.2.11:9200"
FINE_INDEX = "doc_fine_chunk_hybrid"
FATHER_INDEX = "doc_father_chunk_hybrid"

# DATA_ROOT = "/root/lgc/aaaaaaa_new_rag/解析文件0710"
DATA_ROOT = "/root/lgc/aaaaaaa_new_rag/file_20260717"

VLLM_BASE_URL = "http://10.20.2.11:7002/v1"
VLLM_API_KEY = "EMPTY"
EMBED_MODEL = "bge-m3"
MAX_CHARS = 3000       # 子块短，截断阈值小一点
EMBED_BATCH_SIZE = 16

# 是否重建索引（True：索引存在时先删除再创建；False：索引存在就跳过创建）
REBUILD_INDEX = True


# =================================================

es = Elasticsearch([ES_HOST])


# ===================== 向量客户端（延迟初始化） =====================
_embed_client = None


def get_embed_client():
    global _embed_client
    if _embed_client is None:
        _embed_client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    return _embed_client


INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 3,
        "number_of_replicas": 0,
        "analysis": {
            "analyzer": {
                "ik_index": {"type": "custom", "tokenizer": "standard"},
                "ik_search": {"type": "custom", "tokenizer": "standard"},
            }
        },
    },
    "mappings": {
        "properties": {
            "fine_chunk_id":   {"type": "keyword"},
            "file_id":         {"type": "keyword"},
            "doc_name":        {
                "type": "keyword",
                "fields": {"text": {"type": "text", "analyzer": "ik_index",
                                     "search_analyzer": "ik_search"}}
            },
            "father_chunk_id": {"type": "keyword"},
            "fine_global_index": {"type": "integer"},
            "fine_local_index":  {"type": "integer"},
            "target_length":   {"type": "integer"},
            "actual_length":   {"type": "integer"},
            "content":         {"type": "text", "analyzer": "ik_index",
                                "search_analyzer": "ik_search"},
            "content_vector":  {"type": "dense_vector", "dims": 1024,
                                "index": True, "similarity": "cosine"},
            "file_directory":   {"type": "keyword"},
            "extracted_time":   {"type": "keyword"},
            "create_time":     {"type": "date", "format": "epoch_second"},
        }
    }
}


def get_embedding_batch(texts: List[str]) -> List[List[float]]:
    client = get_embed_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def truncate_text(text: str, max_chars: int = MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def scan_all_fine_chunks() -> List[Dict]:
    """递归扫描所有文档的 fine_chunk 目录"""
    all_chunks = []

    for root, dirs, files in os.walk(DATA_ROOT):
        if os.path.basename(root) == "fine_chunk":
            doc_dir = os.path.dirname(root)
            doc_name = os.path.basename(doc_dir)

            for fname in sorted(files):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    # 兼容不同结构，提取 content
                    content = ""
                    if isinstance(data, dict):
                        content = data.get("content", "")
                        if not content and "chunks" in data:
                            # 可能是列表包了一层
                            for chunk in data["chunks"]:
                                if chunk.get("type") == "chunk_meta":
                                    content = chunk.get("content", "")
                                    break

                    fine_id = data.get("fine_chunk_id") or fname.replace(".json", "")
                    father_id = data.get("father_chunk_id", "unknown")
                    global_idx = data.get("fine_global_index", 0)
                    local_idx = data.get("fine_local_index", 0)
                    target_len = data.get("target_length", 0)
                    actual_len = data.get("actual_length", len(content))

                    all_chunks.append({
                        "fine_chunk_id": fine_id,
                        "doc_name": doc_name,
                        "father_chunk_id": str(father_id),
                        "fine_global_index": global_idx,
                        "fine_local_index": local_idx,
                        "target_length": target_len,
                        "actual_length": actual_len,
                        "content": content,
                    })
                except Exception as e:
                    print(f"⚠️  读取失败 {fpath}: {e}")

    return all_chunks


def create_index():
    if es.indices.exists(index=FINE_INDEX):
        if REBUILD_INDEX:
            es.indices.delete(index=FINE_INDEX)
            print(f"🗑️  已删除旧索引：{FINE_INDEX}")
        else:
            print(f"索引 {FINE_INDEX} 已存在，跳过创建")
            return
    es.indices.create(index=FINE_INDEX, body=INDEX_MAPPING)
    print(f"✅ 创建索引 {FINE_INDEX}")


def batch_import(chunks: List[Dict]):
    total = len(chunks)
    print(f"\n📦 共 {total} 个子块，开始生成向量并导入...")

    import_time = 0
    for i in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[i:i + EMBED_BATCH_SIZE]
        texts = [truncate_text(c["content"]) for c in batch]

        try:
            vectors = get_embedding_batch(texts)
        except Exception as e:
            print(f"⚠️  批次 {i} 向量生成失败，逐条重试: {e}")
            vectors = []
            for t in texts:
                try:
                    vectors.append(get_embedding_batch([t])[0])
                except:
                    vectors.append([0.0] * 1024)

        # 批量写入 ES
        bulk_body = []
        for j, c in enumerate(batch):
            doc_id = f"{c['doc_name']}_{c['father_chunk_id']}_{c['fine_local_index']}"
            doc = {
                **c,
                "content_vector": vectors[j],
                "create_time": int(__import__("time").time()),
            }
            bulk_body.append({"index": {"_id": doc_id}})
            bulk_body.append(doc)

        resp = es.bulk(index=FINE_INDEX, body=bulk_body)
        if resp.get("errors"):
            print(f"⚠️  批次 {i} 有错误")

        import_time += len(batch)
        if import_time % 64 == 0 or i + EMBED_BATCH_SIZE >= total:
            print(f"   已导入 {min(import_time, total)}/{total}")

    es.indices.refresh(index=FINE_INDEX)
    count = es.count(index=FINE_INDEX)["count"]
    print(f"\n✅ 导入完成，索引共 {count} 条")


def main():
    if not es.ping():
        print("❌ ES 连接失败")
        sys.exit(1)

    print(f"🔗 ES: {ES_HOST} | 索引: {FINE_INDEX}")
    print(f"📂 数据根目录: {DATA_ROOT}")
    print(f"🤖 向量模型: {EMBED_MODEL}")

    create_index()

    print("\n🔍 扫描子块文件...")
    chunks = scan_all_fine_chunks()
    print(f"   找到 {len(chunks)} 个子块")

    if not chunks:
        print("❌ 没有找到子块文件，请检查 DATA_ROOT 路径")
        return

    # ===== 打印 ES 原始文档格式样例 =====
    print(f"\n📋 ES 文档格式样例（第 1 条，向量仅显示前 5 维）：")
    print(f"   {'='*60}")
    sample = chunks[0]
    doc_id = f"{sample['doc_name']}_{sample['father_chunk_id']}_{sample['fine_local_index']}"
    print(f"   _id: {doc_id}")
    print(f"   _source: {{")
    for k, v in sample.items():
        if k == "content_vector":
            continue
        val_str = str(v)
        if len(val_str) > 60:
            val_str = val_str[:60] + "..."
        print(f"     {k}: {val_str}")
    print(f"     content_vector: [0.1234, -0.5678, 0.9012, ...]  (共 {1024} 维)")
    print(f"   }}")
    print(f"   {'='*60}")

    confirm = input("\n确认格式没问题就开始导入？(y/n): ").strip().lower()
    if confirm not in ('y', 'yes', ''):
        print("已取消")
        return

    batch_import(chunks)

    # ===== 导入后从 ES 查一条验证 =====
    print(f"\n🔍 导入验证：从 ES 读取第 1 条")
    try:
        doc_id = f"{chunks[0]['doc_name']}_{chunks[0]['father_chunk_id']}_{chunks[0]['fine_local_index']}"
        resp = es.get(index=FINE_INDEX, id=doc_id)
        src = resp["_source"]
        print(f"   _id: {resp['_id']}")
        print(f"   found: {resp['found']}")
        print(f"   _source 字段: {list(src.keys())}")
        print(f"   content 前50字: {src.get('content', '')[:50]}...")
        vec = src.get("content_vector", [])
        print(f"   content_vector 维度: {len(vec)} | 前3维: {vec[:3]}")
        print(f"   ✅ ES 数据格式验证通过")
    except Exception as e:
        print(f"   ⚠️  验证失败: {e}")

if __name__ == "__main__":
    main()