"""
增强版多模态 RAG 查询脚本（父块直查版，动态Token预算版）
=========================================================
共用代码（配置、工具、查询改写、build_multimodal_content 等）在 rag_common.py。
本脚本只保留父块粒度特有的：档位配置、父块 BM25/向量/混合召回、父块重排、选块、流程编排。
"""


import sys
import re
from typing import List, Dict

import requests

from rag_common import (
    # 客户端
    es,
    # 配置
    EMBED_MODEL, RERANKER_MODEL, RERANKER_URL, LLM_MODEL_NAME,
    TOKEN_PER_IMAGE, CHARS_PER_TOKEN, SYSTEM_PROMPT_TOKENS,
    RRF_K, MIN_SHOULD_MATCH, ENABLE_QUERY_REWRITE,
    # 工具
    _pad, get_embedding, count_image_elements, extract_titles,
    # 流程函数
    rewrite_query, analyze_query_and_match,
    build_multimodal_content, print_full_prompt, ask_llm_stream,
)


# ===================== 配置区（父块特有） =====================
FATHER_INDEX = "doc_father_chunk_hybrid"

CONTEXT_PROFILE = 'medium'

# 各档位参数表（父块粒度粗，数量比子块少）
_CONTEXT_PRESETS = {
    'small': {
        'desc': '8K 上下文（轻量模型 / 快速问答）',
        'recall_top_k': 30,
        'rerank_top_k_display': 15,
        'min_chunk_count': 1,
        'rerank_min_score': 0.05,
        'max_total_tokens': 6000,
    },
    'medium': {
        'desc': '32K 上下文（常规模型）',
        'recall_top_k': 50,
        'rerank_top_k_display': 20,
        'min_chunk_count': 2,
        'rerank_min_score': 0.03,
        'max_total_tokens': 20000,
    },
    'large': {
        'desc': '128K 上下文（大上下文模型）',
        'recall_top_k': 100,
        'rerank_top_k_display': 30,
        'min_chunk_count': 2,
        'rerank_min_score': 0.02,
        'max_total_tokens': 80000,
    },
    'xlarge': {
        'desc': '200K+ 上下文（超大上下文模型）',
        'recall_top_k': 150,
        'rerank_top_k_display': 50,
        'min_chunk_count': 3,
        'rerank_min_score': 0.02,
        'max_total_tokens': 140000,
    },
}

_p = _CONTEXT_PRESETS[CONTEXT_PROFILE]

RECALL_TOP_K = _p['recall_top_k']
RERANK_TOP_K_DISPLAY = _p['rerank_top_k_display']
MIN_CHUNK_COUNT = _p['min_chunk_count']
RERANK_MIN_SCORE = _p['rerank_min_score']
MAX_TOTAL_TOKENS = _p['max_total_tokens']

# 父块档位相关
ratio = 1.5
CANDIDATE_SIZE = int(RECALL_TOP_K * ratio)
RERANK_MAX_CHARS = 1500   # 父块长，重排截断放宽到 1500


# ===================== 估算单个块的 token 数 =====================
def estimate_chunk_tokens(chunk: Dict) -> int:
    """估算一个父块送给大模型需要多少 token（文字 + 图片折算 + overhead）"""
    src = chunk["source"]
    text_chars = len(src.get("summary", "")) + len(src.get("content_text", ""))
    text_tokens = int(text_chars / CHARS_PER_TOKEN)
    struct = src.get("content_struct", [])
    img_tokens = count_image_elements(struct) * TOKEN_PER_IMAGE
    overhead = 200   # 文档头、类型标注等
    return text_tokens + img_tokens + overhead


# ===================== 动态选择给大模型的块 =====================
def select_chunks_for_llm(reranked: List[Dict]) -> List[Dict]:
    """
    1. 前 MIN_CHUNK_COUNT 个硬保底，无条件保留
    2. 第 N+1 个起：分数达标 + 总 token 不超上限 → 保留
    3. 当前块装不下就跳过，继续试下一个更小的
    """
    if not reranked:
        return []

    selected = []
    total_tokens = SYSTEM_PROMPT_TOKENS

    for i, chunk in enumerate(reranked):
        chunk_tokens = estimate_chunk_tokens(chunk)

        if i < MIN_CHUNK_COUNT:
            selected.append(chunk)
            total_tokens += chunk_tokens
            continue

        if chunk.get("rerank_score", 0) < RERANK_MIN_SCORE:
            continue

        if total_tokens + chunk_tokens > MAX_TOTAL_TOKENS:
            continue

        selected.append(chunk)
        total_tokens += chunk_tokens

    return selected


# ===================== BM25 检索 =====================
def search_bm25(query: str, size: int = CANDIDATE_SIZE) -> Dict[str, Dict]:
    body = {
        "query": {
            "bool": {
                "must": [{
                    "multi_match": {
                        "query": query,
                        "fields": ["doc_name.text^3", "summary^2", "content_text"],
                        "type": "best_fields",
                        "tie_breaker": 0.3,
                        "minimum_should_match": MIN_SHOULD_MATCH
                    }
                }]
            }
        },
        "size": size,
        "_source": ["chunk_id", "doc_name", "summary", "content_text",
                     "content_struct", "merge_type", "total_token_count"],
        "highlight": {
            "fields": {
                "doc_name.text": {"number_of_fragments": 0},
                "summary":      {"number_of_fragments": 1, "fragment_size": 150},
                "content_text": {"number_of_fragments": 2, "fragment_size": 120}
            },
            "pre_tags": ["【"],
            "post_tags": ["】"]
        }
    }
    resp = es.search(index=FATHER_INDEX, body=body)

    results = {}
    for hit in resp["hits"]["hits"]:
        cid = f"{hit['_source']['doc_name']}_{hit['_source']['chunk_id']}"
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"],
            "highlight": hit.get("highlight", {})
        }
    return results


# ===================== 向量检索 =====================
def search_vector(query_vector: List[float], size: int = CANDIDATE_SIZE) -> Dict[str, Dict]:
    body = {
        "knn": {
            "field": "content_vector",
            "query_vector": query_vector,
            "k": size,
            "num_candidates": size * 2,
        },
        "size": size,
        "_source": ["chunk_id", "doc_name", "summary", "content_text",
                     "content_struct", "merge_type", "total_token_count"]
    }
    resp = es.search(index=FATHER_INDEX, body=body)

    results = {}
    for hit in resp["hits"]["hits"]:
        cid = f"{hit['_source']['doc_name']}_{hit['_source']['chunk_id']}"
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"]
        }
    return results


# ===================== RRF 混合召回 =====================
def hybrid_recall(query: str, query_vector: List[float], size: int = RECALL_TOP_K) -> List[Dict]:
    bm25_results = search_bm25(query)
    vec_results = search_vector(query_vector)

    bm25_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(bm25_results.keys(), key=lambda x: bm25_results[x]["score"], reverse=True)
    )}
    vec_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(vec_results.keys(), key=lambda x: vec_results[x]["score"], reverse=True)
    )}

    all_ids = set(bm25_ranks.keys()) | set(vec_ranks.keys())
    scored = []
    for cid in all_ids:
        ranks = []
        if cid in bm25_ranks:
            ranks.append(bm25_ranks[cid])
        if cid in vec_ranks:
            ranks.append(vec_ranks[cid])
        rrf = sum(1.0 / (RRF_K + r) for r in ranks)
        scored.append((cid, rrf))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_ids = [cid for cid, _ in scored[:size]]
    score_map = dict(scored)

    results = []
    for cid in top_ids:
        src = bm25_results.get(cid, vec_results.get(cid))["source"]
        results.append({
            "chunk_id": src["chunk_id"],
            "doc_name": src["doc_name"],
            "source": src,
            "bm25_score": bm25_results[cid]["score"] if cid in bm25_results else None,
            "vector_score": vec_results[cid]["score"] if cid in vec_results else None,
            "rrf_score": round(score_map[cid], 6),
            "highlight": bm25_results[cid].get("highlight", {}) if cid in bm25_results else {}
        })
    return results


# ===================== 重排 =====================
def rerank_chunks(query: str, chunks: List[Dict]) -> List[Dict]:
    if not chunks:
        return []

    documents = []
    for c in chunks:
        src = c["source"]
        text = f"文档名：{src['doc_name']}\n"
        text += f"标题：{' / '.join(extract_titles(src.get('content_struct', [])))}\n"
        text += f"摘要：{src.get('summary', '')}\n"
        text += f"正文：{src.get('content_text', '')[:RERANK_MAX_CHARS]}"
        documents.append(text)

    data = {
        "model": RERANKER_MODEL,
        "query": query,
        "documents": documents,
        "normalize": True
    }
    resp = requests.post(RERANKER_URL, json=data, timeout=30)
    resp.raise_for_status()
    result = resp.json()

    for item in result["results"]:
        chunks[item["index"]]["rerank_score"] = round(item["relevance_score"], 6)

    ranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    return ranked


# ===================== 打印召回表格 =====================
def print_recall_detail(chunks: List[Dict], label: str, show_rerank: bool = False, max_show: int = 20):
    display = chunks[:max_show]

    cols = [
        {'key': 'rank',    'name': '排名', 'width': 4,  'align': 'left'},
        {'key': 'doc',     'name': '文档', 'width': 28, 'align': 'left'},
        {'key': 'bm25',    'name': 'BM25', 'width': 6,  'align': 'right'},
        {'key': 'vec',     'name': '向量', 'width': 7,  'align': 'right'},
        {'key': 'rrf',     'name': 'RRF',  'width': 9,  'align': 'right'},
    ]
    if show_rerank:
        cols.append({'key': 'rerank', 'name': '重排', 'width': 9, 'align': 'right'})
    cols.append({'key': 'hl', 'name': '命中高亮', 'width': 45, 'align': 'left'})

    total_width = sum(c['width'] for c in cols) + len(cols) - 1

    print(f"\n{'=' * total_width}")
    print(f"📊 {label}（共 {len(chunks)} 条，显示前 {len(display)} 条）")
    print(f"{'=' * total_width}")
    print(' '.join(_pad(c['name'], c['width'], c['align']) for c in cols))
    print(' '.join('-' * c['width'] for c in cols))

    for i, c in enumerate(display, 1):
        bm25 = f"{c['bm25_score']:.1f}" if c['bm25_score'] is not None else "-"
        vec = f"{c['vector_score']:.4f}" if c['vector_score'] is not None else "-"
        rrf = f"{c['rrf_score']:.6f}"

        hl_dict = c.get("highlight", {})
        if hl_dict:
            snips = []
            for field, s_list in hl_dict.items():
                for s in s_list[:2]:
                    s_clean = re.sub(r'\s+', ' ', s).strip()
                    snips.append(s_clean)
            hl_text = " | ".join(snips[:2])
        else:
            hl_text = "（纯向量命中）"

        row = {
            'rank': str(i),
            'doc': c['doc_name'],
            'bm25': bm25,
            'vec': vec,
            'rrf': rrf,
            'hl': hl_text,
        }
        if show_rerank:
            rrk = c.get('rerank_score', '-')
            row['rerank'] = f"{rrk:.6f}" if isinstance(rrk, float) else str(rrk)

        print(' '.join(_pad(row.get(c['key'], ''), c['width'], c['align']) for c in cols))

    print()


# ===================== 打印父块统计 + token估算 =====================
def print_chunks_stats(chunks: List[Dict]):
    cols = [
        {'key': 'idx',     'name': '#',      'width': 3,  'align': 'left'},
        {'key': 'doc',     'name': '文档',   'width': 28, 'align': 'left'},
        {'key': 'chars',   'name': '字数',   'width': 6,  'align': 'right'},
        {'key': 'img',     'name': '图片',   'width': 4,  'align': 'right'},
        {'key': 'tokens',  'name': '估算token', 'width': 10, 'align': 'right'},
        {'key': 'score',   'name': '重排分', 'width': 10, 'align': 'right'},
    ]
    total_width = sum(c['width'] for c in cols) + len(cols) - 1

    print(f"\n{'=' * total_width}")
    print(f"📦 送给大模型的 {len(chunks)} 个父块（Token 预算 {MAX_TOTAL_TOKENS}）")
    print(f"{'=' * total_width}")
    print(' '.join(_pad(c['name'], c['width'], c['align']) for c in cols))
    print(' '.join('-' * c['width'] for c in cols))

    total_chars = 0
    total_images = 0
    total_tokens = SYSTEM_PROMPT_TOKENS

    for i, c in enumerate(chunks, 1):
        src = c["source"]
        struct = src.get("content_struct", [])

        char_count = len(src.get("summary", "")) + len(src.get("content_text", ""))
        img_count = count_image_elements(struct)
        est_tokens = estimate_chunk_tokens(c)
        total_tokens += est_tokens

        rrk = c.get('rerank_score', '-')
        rrk_str = f"{rrk:.6f}" if isinstance(rrk, float) else str(rrk)

        row = {
            'idx': str(i),
            'doc': src['doc_name'],
            'chars': str(char_count),
            'img': str(img_count),
            'tokens': str(est_tokens),
            'score': rrk_str,
        }
        print(' '.join(_pad(row[c['key']], c['width'], c['align']) for c in cols))

        total_chars += char_count
        total_images += img_count

    print(' '.join('-' * c['width'] for c in cols))
    total_row = {
        'idx': '',
        'doc': '合计',
        'chars': str(total_chars),
        'img': str(total_images),
        'tokens': str(total_tokens),
        'score': '',
    }
    print(' '.join(_pad(total_row.get(c['key'], ''), c['width'], c['align']) for c in cols))
    print()


# ===================== 主流程 =====================
def run_rag(user_query: str):
    print(f"\n🔍 用户问题：{user_query}")

    # Step 0: 查询改写
    search_query = user_query
    if ENABLE_QUERY_REWRITE:
        print(f"\n📌 Step 0/5：大模型查询改写...")
        search_query = rewrite_query(user_query)
        print(f"   原始问题：{user_query}")
        print(f"   检索关键词：{search_query}")

    # Step 1: 查询向量 + 分词分析
    print(f"\n📌 Step 1/5：生成查询向量 + 分词分析...")
    q_vec = get_embedding(search_query)
    analyze_query_and_match(search_query, index=FATHER_INDEX)

    # Step 2: 混合召回
    print(f"\n📌 Step 2/5：混合检索召回 Top {RECALL_TOP_K} ...")
    recalled = hybrid_recall(search_query, q_vec, size=RECALL_TOP_K)
    print_recall_detail(recalled, "混合检索召回结果", show_rerank=False, max_show=20)

    # Step 3: 重排
    print(f"📌 Step 3/5：Reranker 重排 ...")
    reranked_all = rerank_chunks(search_query, recalled)
    print_recall_detail(reranked_all, f"重排结果（分数从高到低）", show_rerank=True, max_show=RERANK_TOP_K_DISPLAY)

    # Step 4: 动态选择给大模型的块
    print(f"📌 Step 4/5：动态筛选给大模型的块（保底{MIN_CHUNK_COUNT}个 + token预算{MAX_TOTAL_TOKENS}）...")
    top_chunks = select_chunks_for_llm(reranked_all)
    print_chunks_stats(top_chunks)

    # Step 5: 构建 Prompt + 大模型回答
    print(f"📌 Step 5/5：拼装多模态 Prompt + 调用大模型回答...\n")
    multimodal_content = build_multimodal_content(top_chunks, user_query)
    print_full_prompt(multimodal_content)  # 调试时打开

    print("=" * 70)
    print("💬 回答：\n")

    answer = ask_llm_stream(multimodal_content)

    print(f"\n\n✅ 回答完成，总字数：{len(answer)}")
    return answer


def main():
    print(f"🔗 ES 索引：{FATHER_INDEX}")
    p = _CONTEXT_PRESETS[CONTEXT_PROFILE]
    print(f"⚙️  当前档位：{CONTEXT_PROFILE}（{p['desc']}）")
    print(f"   召回: {RECALL_TOP_K} | 保底: {MIN_CHUNK_COUNT}个 | 分数门: ≥{RERANK_MIN_SCORE}")
    print(f"   Token上限: {MAX_TOTAL_TOKENS} | 查询改写: {'开' if ENABLE_QUERY_REWRITE else '关'}")
    print(f"   向量：{EMBED_MODEL} | 重排：{RERANKER_MODEL} | 大模型：{LLM_MODEL_NAME}")
    if not es.ping():
        print("❌ ES 连接失败！")
        sys.exit(1)

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_rag(query)
        return

    print(f"\n💡 输入问题开始问答，输入 q 退出\n")
    while True:
        try:
            query = input("\n❓ 请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break
        if query.lower() in ("q", "quit", "exit"):
            print("👋 再见")
            break
        if not query:
            continue
        run_rag(query)
        print(f"\n{'-'*80}\n")


if __name__ == "__main__":
    main()
