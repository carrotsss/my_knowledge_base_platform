"""
子块混合检索 + 父块聚合 查询脚本
================================
流程：子块召回 → 子块重排+分数过滤 → 全量聚合父块 → 回查详情 → 动态选块 → 大模型回答

共用代码（配置、工具、查询改写、build_multimodal_content 等）在 rag_common.py。
本脚本只保留子块粒度特有的：子块 BM25/向量/混合召回、子块分批重排、聚合、mget 回查、选块、流程编排。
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
    _pad, get_embedding, count_image_elements,
    # 流程函数
    rewrite_query, analyze_query_and_match,
    build_multimodal_content, print_full_prompt, ask_llm_stream,
)


# ===================== 配置区（子块特有） =====================
FINE_INDEX = "doc_fine_chunk_hybrid"
FATHER_INDEX = "doc_father_chunk_hybrid"

CONTEXT_PROFILE = 'xlarge'

# 各档位参数表
_CONTEXT_PRESETS = {
    'small': {
        'desc': '8K 上下文（轻量模型 / 快速问答）',
        'max_total_tokens': 6000,
        'min_chunk_count': 1,
        'fine_recall_top_k': 50,
        'fine_rerank_top_k': 20,
        'rerank_min_score': 0.05,
    },
    'medium': {
        'desc': '32K 上下文（常规模型）',
        'max_total_tokens': 24000,
        'min_chunk_count': 2,
        'fine_recall_top_k': 200,
        'fine_rerank_top_k': 100,
        'rerank_min_score': 0.03,
    },
    'large': {
        'desc': '128K 上下文（大上下文模型）',
        'max_total_tokens': 90000,
        'min_chunk_count': 2,
        'fine_recall_top_k': 400,
        'fine_rerank_top_k': 200,
        'rerank_min_score': 0.02,
    },
    'xlarge': {
        'desc': '200K+ 上下文（超大上下文模型）',
        'max_total_tokens': 150000,
        'min_chunk_count': 3,
        'fine_recall_top_k': 600,
        'fine_rerank_top_k': 300,
        'rerank_min_score': 0.02,
    },
}

_p = _CONTEXT_PRESETS[CONTEXT_PROFILE]

FINE_RECALL_TOP_K = _p['fine_recall_top_k']
FINE_RERANK_TOP_K = _p['fine_rerank_top_k']
RERANK_MIN_SCORE = _p['rerank_min_score']
MIN_CHUNK_COUNT = _p['min_chunk_count']
MAX_TOTAL_TOKENS = _p['max_total_tokens']

# 子块档位相关
ratio = 1.5
CANDIDATE_SIZE = int(FINE_RECALL_TOP_K * ratio)
RERANK_MAX_CHARS = 800   # 子块短，重排截断用 800


# ===================== 1. 子块 BM25 检索 =====================
def fine_search_bm25(query: str, size: int = CANDIDATE_SIZE) -> Dict[str, Dict]:
    body = {
        "query": {
            "bool": {
                "must": [{
                    "multi_match": {
                        "query": query,
                        "fields": ["doc_name.text^2", "content"],
                        "type": "best_fields",
                        "minimum_should_match": MIN_SHOULD_MATCH
                    }
                }]
            }
        },
        "size": size,
        "_source": ["fine_chunk_id", "doc_name", "father_chunk_id",
                     "fine_local_index", "content"],
        "highlight": {
            "fields": {"content": {"number_of_fragments": 1, "fragment_size": 100}},
            "pre_tags": ["【"], "post_tags": ["】"]
        }
    }
    resp = es.search(index=FINE_INDEX, body=body)
    results = {}
    for hit in resp["hits"]["hits"]:
        cid = hit["_id"]
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"],
            "highlight": hit.get("highlight", {})
        }
    return results


# ===================== 2. 子块向量检索 =====================
def fine_search_vector(query_vector: List[float], size: int = CANDIDATE_SIZE) -> Dict[str, Dict]:
    body = {
        "knn": {
            "field": "content_vector",
            "query_vector": query_vector,
            "k": size,
            "num_candidates": size * 2,
        },
        "size": size,
        "_source": ["fine_chunk_id", "doc_name", "father_chunk_id",
                     "fine_local_index", "content"]
    }
    resp = es.search(index=FINE_INDEX, body=body)
    results = {}
    for hit in resp["hits"]["hits"]:
        cid = hit["_id"]
        results[cid] = {
            "score": round(hit["_score"], 4),
            "source": hit["_source"]
        }
    return results


# ===================== 3. 子块 RRF 混合召回 =====================
def fine_hybrid_recall(query: str, query_vector: List[float], size: int = FINE_RECALL_TOP_K) -> List[Dict]:
    bm25 = fine_search_bm25(query)
    vec = fine_search_vector(query_vector)

    bm25_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(bm25.keys(), key=lambda x: bm25[x]["score"], reverse=True))}
    vec_ranks = {cid: i+1 for i, cid in enumerate(
        sorted(vec.keys(), key=lambda x: vec[x]["score"], reverse=True))}

    all_ids = set(bm25_ranks) | set(vec_ranks)
    scored = []
    for cid in all_ids:
        ranks = []
        if cid in bm25_ranks: ranks.append(bm25_ranks[cid])
        if cid in vec_ranks: ranks.append(vec_ranks[cid])
        scored.append((cid, sum(1.0 / (RRF_K + r) for r in ranks)))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_ids = [cid for cid, _ in scored[:size]]
    score_map = dict(scored)

    results = []
    for cid in top_ids:
        src = bm25.get(cid, vec.get(cid))["source"]
        results.append({
            "fine_id": cid,
            "doc_name": src["doc_name"],
            "father_chunk_id": src["father_chunk_id"],
            "source": src,
            "bm25_score": bm25[cid]["score"] if cid in bm25 else None,
            "vector_score": vec[cid]["score"] if cid in vec else None,
            "rrf_score": round(score_map[cid], 6),
            "highlight": bm25[cid].get("highlight", {}) if cid in bm25 else {}
        })
    return results


# ===================== 4. 子块重排（分批 + 分数过滤） =====================
def fine_rerank(query: str, chunks: List[Dict], top_k: int = FINE_RERANK_TOP_K) -> List[Dict]:
    """分批重排，避免一次性发太多文档超时/OOM"""
    BATCH_SIZE = 100  # 每批100个，稳定

    all_scores = {}  # index -> score

    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start:batch_start + BATCH_SIZE]
        documents = [c["source"].get("content", "")[:RERANK_MAX_CHARS] for c in batch]

        data = {
            "model": RERANKER_MODEL,
            "query": query,
            "documents": documents,
            "normalize": True
        }
        resp = requests.post(RERANKER_URL, json=data, timeout=60)
        resp.raise_for_status()
        result = resp.json()

        for item in result["results"]:
            global_idx = batch_start + item["index"]
            all_scores[global_idx] = round(item["relevance_score"], 6)

    # 回填分数
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = all_scores.get(i, 0.0)

    ranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    ranked = ranked[:top_k]

    # 分数过滤
    if RERANK_MIN_SCORE > 0:
        filtered = [c for c in ranked if c.get("rerank_score", 0) >= RERANK_MIN_SCORE]
        return filtered

    return ranked


# ===================== 5. 子块聚合为父块 =====================
def aggregate_to_father(fine_chunks: List[Dict]) -> List[Dict]:
    agg = {}

    for fc in fine_chunks:
        key = f"{fc['doc_name']}_{fc['father_chunk_id']}"
        score = fc.get("rerank_score") or fc.get("rrf_score", 0)

        if key not in agg:
            agg[key] = {
                "doc_name": fc["doc_name"],
                "father_chunk_id": fc["father_chunk_id"],
                "total_score": 0.0,
                "hit_count": 0,
                "highlights": [],
            }
        agg[key]["total_score"] += score
        agg[key]["hit_count"] += 1
        if fc.get("highlight", {}).get("content"):
            agg[key]["highlights"].extend(fc["highlight"]["content"][:1])

    ranked = sorted(agg.values(), key=lambda x: x["total_score"], reverse=True)
    return ranked


# ===================== 6. 批量回查父块详情（分批 mget） =====================
def fetch_father_chunks(agg_list: List[Dict]) -> List[Dict]:
    if not agg_list:
        return []

    BATCH_SIZE = 50
    ids = [f"{item['doc_name']}_{item['father_chunk_id']}" for item in agg_list]
    agg_map = {f"{item['doc_name']}_{item['father_chunk_id']}": item for item in agg_list}

    all_docs = []
    for batch_start in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[batch_start:batch_start + BATCH_SIZE]
        resp = es.mget(index=FATHER_INDEX, ids=batch_ids, _source=True)
        all_docs.extend(resp["docs"])

    results = []
    for doc in all_docs:
        if not doc.get("found"):
            continue
        src = doc["_source"]
        key = doc["_id"]
        agg_info = agg_map.get(key, {})
        results.append({
            "chunk_id": src["chunk_id"],
            "doc_name": src["doc_name"],
            "source": src,
            "agg_score": round(agg_info.get("total_score", 0), 6),
            "hit_count": agg_info.get("hit_count", 0),
            "highlights": agg_info.get("highlights", []),
        })

    results.sort(key=lambda x: x["agg_score"], reverse=True)
    return results


# ===================== 7. 估算 token + 动态选父块 =====================
def estimate_father_tokens(chunk: Dict) -> int:
    """估算一个父块的 token 数（文字 + 图片折算 + overhead）"""
    src = chunk["source"]
    text_chars = len(src.get("summary", "")) + len(src.get("content_text", ""))
    text_tokens = int(text_chars / CHARS_PER_TOKEN)
    struct = src.get("content_struct", [])
    img_count = count_image_elements(struct)
    return text_tokens + img_count * TOKEN_PER_IMAGE + 200


def select_chunks_for_llm(father_chunks: List[Dict]) -> List[Dict]:
    """
    1. 前 MIN_CHUNK_COUNT 个硬保底，无条件保留
    2. 后面的按顺序装，装不下就跳过当前块继续试下一个
    3. 父块层面不做分数过滤（分数过滤已经在子块阶段做完了）
    """
    selected = []
    total_tokens = SYSTEM_PROMPT_TOKENS

    for i, chunk in enumerate(father_chunks):
        tok = estimate_father_tokens(chunk)

        if i < MIN_CHUNK_COUNT:
            selected.append(chunk)
            total_tokens += tok
            continue

        if total_tokens + tok <= MAX_TOTAL_TOKENS:
            selected.append(chunk)
            total_tokens += tok

    return selected


# ===================== 📊 打印1：子块召回详情表 =====================
def print_fine_recall(chunks: List[Dict], label: str, show_rerank: bool = False, max_show: int = 50):
    display = chunks[:max_show]

    cols = [
        {'key': 'rank',  'name': '排名', 'width': 4,  'align': 'left'},
        {'key': 'doc',   'name': '文档', 'width': 24, 'align': 'left'},
        {'key': 'fid',   'name': '父块', 'width': 6,  'align': 'right'},
        {'key': 'bm25',  'name': 'BM25', 'width': 6,  'align': 'right'},
        {'key': 'vec',   'name': '向量', 'width': 7,  'align': 'right'},
        {'key': 'rrf',   'name': 'RRF',  'width': 9,  'align': 'right'},
    ]
    if show_rerank:
        cols.append({'key': 'rerank', 'name': '重排', 'width': 9, 'align': 'right'})
    cols.append({'key': 'hl', 'name': '命中高亮', 'width': 40, 'align': 'left'})

    total_width = sum(c['width'] for c in cols) + len(cols) - 1

    print(f"\n{'=' * total_width}")
    print(f"📊 {label}（共 {len(chunks)} 条，显示前 {len(display)} 条）")
    print(f"{'=' * total_width}")
    print(' '.join(_pad(c['name'], c['width'], c['align']) for c in cols))
    print(' '.join('-' * c['width'] for c in cols))

    for i, c in enumerate(display, 1):
        bm25 = f"{c['bm25_score']:.1f}" if c['bm25_score'] is not None else "-"
        vec = f"{c['vector_score']:.4f}" if c['vector_score'] is not None else "-"

        hl_dict = c.get("highlight", {})
        if hl_dict and hl_dict.get("content"):
            hl_text = re.sub(r'\s+', ' ', hl_dict["content"][0]).strip()
        else:
            hl_text = "（纯向量命中）"

        row = {
            'rank': str(i),
            'doc': c['doc_name'],
            'fid': c['father_chunk_id'],
            'bm25': bm25,
            'vec': vec,
            'rrf': f"{c['rrf_score']:.6f}",
            'hl': hl_text,
        }
        if show_rerank:
            rrk = c.get('rerank_score', '-')
            row['rerank'] = f"{rrk:.6f}" if isinstance(rrk, float) else str(rrk)

        print(' '.join(_pad(row[c['key']], c['width'], c['align']) for c in cols))

    print()


# ===================== 📊 打印2：聚合父块结果表 =====================
def print_agg_result(father_chunks: List[Dict]):
    cols = [
        {'key': 'rank',  'name': '#',      'width': 3,  'align': 'left'},
        {'key': 'doc',   'name': '文档',   'width': 28, 'align': 'left'},
        {'key': 'fid',   'name': '父块ID', 'width': 8,  'align': 'right'},
        {'key': 'hit',   'name': '命中子块', 'width': 8, 'align': 'right'},
        {'key': 'score', 'name': '聚合分', 'width': 10, 'align': 'right'},
    ]
    total_width = sum(c['width'] for c in cols) + len(cols) - 1

    print(f"\n{'=' * total_width}")
    print(f"📦 父块聚合结果（共 {len(father_chunks)} 个，按聚合分排序）")
    print(f"{'=' * total_width}")
    print(' '.join(_pad(c['name'], c['width'], c['align']) for c in cols))
    print(' '.join('-' * c['width'] for c in cols))

    for i, c in enumerate(father_chunks, 1):
        row = {
            'rank': str(i),
            'doc': c['doc_name'],
            'fid': c.get('chunk_id', c.get('father_chunk_id', '')),
            'hit': str(c.get('hit_count', 0)),
            'score': str(c.get('agg_score', 0)),
        }
        print(' '.join(_pad(row[c['key']], c['width'], c['align']) for c in cols))

        hls = c.get("highlights", [])
        if hls:
            for hl in hls[:2]:
                hl_clean = re.sub(r'\s+', ' ', hl).strip()
                if len(hl_clean) > 70:
                    hl_clean = hl_clean[:70] + "..."
                print(f"     💡 {hl_clean}")

    print()


# ===================== 📊 打印3：送给大模型的父块统计表 =====================
def print_father_stats(chunks: List[Dict]):
    cols = [
        {'key': 'idx',    'name': '#',      'width': 3,  'align': 'left'},
        {'key': 'doc',    'name': '文档',   'width': 26, 'align': 'left'},
        {'key': 'chars',  'name': '字数',   'width': 6,  'align': 'right'},
        {'key': 'title',  'name': '标题',   'width': 4,  'align': 'right'},
        {'key': 'img',    'name': '图片',   'width': 4,  'align': 'right'},
        {'key': 'hit',    'name': '命中子块', 'width': 7, 'align': 'right'},
        {'key': 'tokens', 'name': '估算token', 'width': 10, 'align': 'right'},
        {'key': 'score',  'name': '聚合分', 'width': 9,  'align': 'right'},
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
        titles = sum(1 for e in struct if e.get("type") == "title")
        imgs = count_image_elements(struct)
        char_count = len(src.get("summary", "")) + len(src.get("content_text", ""))
        est_tok = estimate_father_tokens(c)
        total_tokens += est_tok

        row = {
            'idx': str(i),
            'doc': src['doc_name'],
            'chars': str(char_count),
            'title': str(titles),
            'img': str(imgs),
            'hit': str(c.get('hit_count', 0)),
            'tokens': str(est_tok),
            'score': str(c.get('agg_score', 0)),
        }
        print(' '.join(_pad(row[c['key']], c['width'], c['align']) for c in cols))

        total_chars += char_count
        total_images += imgs

    print(' '.join('-' * c['width'] for c in cols))
    total_row = {
        'idx': '', 'doc': '合计', 'chars': str(total_chars),
        'title': '', 'img': str(total_images), 'hit': '',
        'tokens': str(total_tokens), 'score': '',
    }
    print(' '.join(_pad(total_row.get(c['key'], ''), c['width'], c['align']) for c in cols))
    print()


# ===================== 主流程 =====================
def run_rag(user_query: str):
    print(f"\n🔍 用户问题：{user_query}")

    # Step 0: 查询改写
    search_query = user_query
    if ENABLE_QUERY_REWRITE:
        print(f"\n📌 Step 0/7：大模型查询改写...")
        search_query = rewrite_query(user_query)
        print(f"   原始：{user_query}")
        print(f"   检索：{search_query}")

    # Step 1: 查询向量 + 分词分析
    print(f"\n📌 Step 1/7：生成查询向量 + 分词分析...")
    q_vec = get_embedding(search_query)
    analyze_query_and_match(search_query, index=FINE_INDEX)

    # Step 2: 子块混合召回
    print(f"\n📌 Step 2/7：子块混合召回 Top {FINE_RECALL_TOP_K} ...")
    fine_recalled = fine_hybrid_recall(search_query, q_vec, size=FINE_RECALL_TOP_K)
    print_fine_recall(fine_recalled, "子块混合召回结果（BM25 + 向量 + RRF）", max_show=50)

    # Step 3: 子块重排 + 分数过滤
    print(f"📌 Step 3/7：子块重排 Top {FINE_RERANK_TOP_K} + 分数过滤（≥ {RERANK_MIN_SCORE}）...")
    fine_reranked = fine_rerank(search_query, fine_recalled, top_k=FINE_RERANK_TOP_K)
    print_fine_recall(fine_reranked, "子块重排+过滤结果", show_rerank=True, max_show=30)

    if not fine_reranked:
        print("⚠️  子块全部低于分数阈值，无相关结果")
        return

    # Step 4: 聚合父块
    print(f"📌 Step 4/7：子块聚合成父块（{len(fine_reranked)} 个子块参与聚合）...")
    agg_result = aggregate_to_father(fine_reranked)

    # Step 5: 回查父块详情
    print(f"📌 Step 5/7：回查父块完整内容 ...")
    father_chunks = fetch_father_chunks(agg_result)
    print_agg_result(father_chunks)

    if not father_chunks:
        print("⚠️  未找到相关父块，无法回答")
        return

    # Step 6: 动态筛选 + 统计
    print(f"📌 Step 6/7：动态筛选（保底 {MIN_CHUNK_COUNT} 个，Token 上限 {MAX_TOTAL_TOKENS}）...")
    top_chunks = select_chunks_for_llm(father_chunks)
    print_father_stats(top_chunks)

    # Step 6.5: 拼装多模态 Prompt（show_hit_count=True，header 显示命中子块数）
    print(f"📌 Step 6.5/7：拼装多模态 Prompt...")
    multimodal = build_multimodal_content(top_chunks, user_query, show_hit_count=True)
    # print_full_prompt(multimodal)  # 调试时打开

    # Step 7: 大模型回答
    print(f"📌 Step 7/7：调用多模态大模型回答...\n")
    print("=" * 70)
    print("💬 回答：\n")
    answer = ask_llm_stream(multimodal)

    print(f"\n\n✅ 回答完成，共 {len(answer)} 字")
    return answer


def main():
    print(f"🔗 ES: 子块索引 {FINE_INDEX} | 父块索引 {FATHER_INDEX}")
    p = _CONTEXT_PRESETS[CONTEXT_PROFILE]
    print(f"⚙️  当前档位：{CONTEXT_PROFILE}（{p['desc']}）")
    print(f"   子召回: {FINE_RECALL_TOP_K} | 子重排: {FINE_RERANK_TOP_K} | 子过滤分: ≥{RERANK_MIN_SCORE}")
    print(f"   保底: {MIN_CHUNK_COUNT}个 | Token上限: {MAX_TOTAL_TOKENS}")
    print(f"   查询改写: {'开启' if ENABLE_QUERY_REWRITE else '关闭'}")
    print(f"   向量：{EMBED_MODEL} | 重排：{RERANKER_MODEL} | 大模型：{LLM_MODEL_NAME}")
    if not es.ping():
        print("❌ ES 连接失败")
        sys.exit(1)

    if len(sys.argv) > 1:
        run_rag(" ".join(sys.argv[1:]))
        return

    print(f"\n💡 输入问题开始问答，q 退出\n")
    while True:
        try:
            q = input("\n❓ 请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break
        if q.lower() in ("q", "quit", "exit"):
            print("👋 再见")
            break
        if q:
            run_rag(q)
            print(f"\n{'-'*80}\n")


if __name__ == "__main__":
    main()
