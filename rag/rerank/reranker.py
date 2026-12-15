"""
rerank.py - 重排脚本（BGE / Qwen 多模型支持）

功能：
  - 完全复用 vector_search.py 的检索逻辑（single / multi / fusion / hybrid）
  - 调用 TEI 重排服务 (http://10.20.2.11:7003) 对检索结果进行重排
  - 支持 BGE reranker 和 Qwen reranker 模型
  - 默认取 vector_search top-20 结果进行重排
  - 输出重排后的排序结果及分数

用法：
  python rerank.py
  python rerank.py --query "什么是供应链管理"
  python rerank.py --model bge
  python rerank.py --model qwen
  python rerank.py --top-n 20 --rerank-top-k 10
  python rerank.py --col 2 --strategy hybrid
"""

import json
import os
import sys
import time
import argparse
from typing import List, Dict, Optional

# ===================== 【环境变量 - 必须在所有 import 之前设置】 =====================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # 屏蔽 TF 日志
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"          # 关闭 oneDNN 警告
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像（下载/加载备用）

import requests

# 保证能导入项目模块
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _RAG_DIR)
sys.path.insert(0, os.path.join(_RAG_DIR, "search"))

# ===================== 【配置区】 =====================

# 默认使用的模型
DEFAULT_MODEL = os.environ.get("RERANK_MODEL", "bge")

# 从 vector_search 取多少条进行重排
DEFAULT_TOP_N = 20

# 重排后返回多少条
DEFAULT_RERANK_TOP_K = 10

# 运行时配置（避免 global 问题）
_RUNTIME_CFG = {
    "service_url": os.environ.get("RERANK_SERVICE_URL", "http://10.20.2.11:7001"),
}

# 支持的模型列表
RERANK_MODELS = {
    "bge": {
        "name": "bge-reranker-v2-m3",
        "description": "BGE 多语言重排模型（高精度，适合中英文）",
    },
    "qwen": {
        "name": "Qwen/Qwen3-Reranker-0.6B",
        "description": "Qwen 重排模型（轻量高效）",
    },
}

# 检索策略描述（与 vector_search 对齐）
STRATEGIES = {
    "single": "单向量检索 (text_vec)",
    "multi": "多向量分别检索",
    "fusion": "多策略融合检索 (RRF)",
    "hybrid": "关键词+向量混合检索",
}


# ===================== 【导入 vector_search 核心模块】 =====================

def _import_vector_search():
    """延迟导入 vector_search 模块，避免循环依赖"""
    from vector_search import (
        discover_collections,
        get_client_for_collection,
        search_single_vector,
        search_multi_strategy_fusion,
        search_keyword_hybrid,
        _deduplicate,
        encode_query,
        llm_rewrite_query,
        extract_keywords,
        STRATEGIES as VS_STRATEGIES,
    )
    return {
        "discover_collections": discover_collections,
        "get_client_for_collection": get_client_for_collection,
        "search_single_vector": search_single_vector,
        "search_multi_strategy_fusion": search_multi_strategy_fusion,
        "search_keyword_hybrid": search_keyword_hybrid,
        "_deduplicate": _deduplicate,
        "encode_query": encode_query,
        "llm_rewrite_query": llm_rewrite_query,
        "extract_keywords": extract_keywords,
    }


# ===================== 【重排 API 调用】 =====================
# 参考 bge-reranker.py 的调用方式：
#   - 端点: {service_url}/v1/rerank  (OpenAI 兼容格式)
#   - 请求体: { "model": "...", "query": "...", "documents": [...], "normalize": False }
#   - 响应体: { "results": [ { "index": 0, "relevance_score": 0.95 }, ... ] }

def get_service_url():
    """获取当前重排服务地址"""
    return _RUNTIME_CFG["service_url"]


def call_tei_rerank(
    query: str,
    documents: List[str],
    model: str = DEFAULT_MODEL,
    top_k: Optional[int] = None,
    service_url: Optional[str] = None,
) -> List[Dict]:
    """
    调用重排服务对文档列表进行重排（OpenAI 兼容 /v1/rerank 接口）

    Args:
        query: 查询文本
        documents: 待重排的文档文本列表
        model: 模型名称 ("bge" 或 "qwen")
        top_k: 返回前 K 条结果，None 则返回全部
        service_url: 重排服务地址

    Returns:
        重排结果列表，每项包含:
          - index: 原始文档索引
          - score: 重排分数 (relevance_score)
          - text: 文档文本
    """
    if not documents:
        return []

    if service_url is None:
        service_url = get_service_url()

    model_info = RERANK_MODELS.get(model, RERANK_MODELS[DEFAULT_MODEL])
    model_name = model_info["name"]

    # OpenAI 兼容重排端点: /v1/rerank
    url = f"{service_url}/v1/rerank"

    # 构建请求体（与 bge-reranker.py 格式一致）
    payload = {
        "model": model_name,
        "query": query,
        "documents": documents,
        "normalize": False,  # 返回原始分数
        "top_n": len(documents),  # 返回全部评分结果，由调用方控制截取数量
    }

    try:
        t0 = time.time()
        response = requests.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=60,
        )
        elapsed = time.time() - t0

        if response.status_code != 200:
            print(f"  ⚠️ 重排服务返回 {response.status_code}: {response.text[:500]}")
            # 尝试不带 model 参数重试（单模型部署时可能无需指定 model）
            payload.pop("model", None)
            response = requests.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60,
            )
            if response.status_code != 200:
                print(f"  ❌ 重排服务再次失败: {response.text[:500]}")
                return []

        resp_json = response.json()
        print(f"  重排完成 (模型={model_name}, 耗时={elapsed*1000:.0f}ms)")

        # 解析响应：results 数组，每项含 index + relevance_score
        raw_results = resp_json.get("results", [])

        # 标准化输出格式
        formatted = []
        for item in raw_results:
            idx = item.get("index", 0)
            formatted.append({
                "index": idx,
                "score": round(item.get("relevance_score", 0), 6),
                "text": documents[idx] if idx < len(documents) else "",
            })

        # 按分数降序排序
        formatted.sort(key=lambda x: x["score"], reverse=True)

        # 截取 top_k
        if top_k and len(formatted) > top_k:
            formatted = formatted[:top_k]

        return formatted

    except requests.exceptions.ConnectionError:
        print(f"  ❌ 无法连接重排服务: {service_url}")
        print(f"     请确认重排服务已启动")
        return []
    except requests.exceptions.Timeout:
        print(f"  ❌ 重排服务请求超时 (60s)")
        return []
    except Exception as e:
        print(f"  ❌ 重排调用失败: {e}")
        return []


def check_rerank_service(service_url: Optional[str] = None) -> bool:
    """检查重排服务是否可用"""
    if service_url is None:
        service_url = get_service_url()
    try:
        resp = requests.get(f"{service_url}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        try:
            resp = requests.get(service_url, timeout=5)
            return resp.status_code in (200, 404, 405)
        except Exception:
            return False


# ===================== 【检索逻辑（完全复用 vector_search）】 =====================

def execute_search_for_rerank(
    vs,
    client,
    coll_info: Dict,
    query: str,
    top_n: int = DEFAULT_TOP_N,
    strategy: str = "fusion",
    use_llm: bool = False,
    method: str = None,
    role: str = None,
    source: str = None,
) -> List[Dict]:
    """
    完全复用 vector_search.py 的检索逻辑，获取 top_n 条结果。
    与 vector_search.execute_query 逻辑一致，但抑制冗余输出。

    Args:
        vs: vector_search 模块字典
        client: Qdrant 客户端
        coll_info: collection 信息
        query: 查询文本
        top_n: 返回条数
        strategy: 检索策略
        use_llm: 是否 LLM 重写
        method: 分块方法过滤
        role: 角色过滤
        source: 来源过滤

    Returns:
        检索结果列表
    """
    named_vectors = coll_info.get("named_vectors", [])
    has_named = len(named_vectors) > 0

    print(f"  原始查询: {query}")

    # 1. LLM 查询重写（与 vector_search 一致）
    queries = [query]
    if use_llm:
        rewrites = vs["llm_rewrite_query"](query)
        if len(rewrites) > 1:
            queries = rewrites
            print(f"  LLM 重写 ({len(rewrites)} 条):")
            for i, rw in enumerate(rewrites, 1):
                print(f"    {i}. {rw}")
        else:
            print(f"  LLM 重写: 无有效改写，使用原始查询")

    # 2. 提取关键词（与 vector_search 一致）
    keywords = vs["extract_keywords"](query)
    print(f"  提取关键词: {keywords}")

    # 3. 执行检索（与 vector_search.execute_query 策略完全一致）
    t0 = time.time()
    all_results = []

    if strategy == "single":
        vec_name = "text_vec" if has_named else "text_vec"
        for q in queries:
            results = vs["search_single_vector"](
                client, coll_info, q, top_n, vec_name, method, role, source
            )
            all_results.extend(results)
        all_results = vs["_deduplicate"](all_results)

    elif strategy == "multi" and has_named:
        for vec_name in named_vectors[:5]:
            for q in queries[:1]:
                results = vs["search_single_vector"](
                    client, coll_info, q, top_n, vec_name, method, role, source
                )
        all_results = vs["search_single_vector"](
            client, coll_info, query, top_n, "text_vec", method, role, source
        )

    elif strategy == "fusion" and has_named:
        for q in queries:
            results = vs["search_multi_strategy_fusion"](
                client, coll_info, q, top_n, method, role, source
            )
            all_results.extend(results)
        all_results = vs["_deduplicate"](all_results)

    elif strategy == "hybrid":
        all_results = vs["search_keyword_hybrid"](
            client, coll_info, query, keywords, top_n, method, role, source
        )

    else:
        # 无命名向量时 fusion/multi 退化为 single
        for q in queries:
            results = vs["search_single_vector"](
                client, coll_info, q, top_n, "text_vec", method, role, source
            )
            all_results.extend(results)
        all_results = vs["_deduplicate"](all_results)

    elapsed_ms = (time.time() - t0) * 1000

    # 4. 去重并截取（与 vector_search 一致）
    all_results = vs["_deduplicate"](all_results)[:top_n]
    for i, r in enumerate(all_results):
        r["rank"] = i + 1

    strategy_label = STRATEGIES.get(strategy, strategy)
    print(f"  检索耗时: {elapsed_ms:.0f}ms | 返回 {len(all_results)} 条 | 策略: {strategy_label}")

    return all_results


# ===================== 【重排核心逻辑】 =====================

def rerank_search_results(
    query: str,
    search_results: List[Dict],
    model: str = DEFAULT_MODEL,
    top_k: int = DEFAULT_RERANK_TOP_K,
) -> List[Dict]:
    """
    对 vector_search 的检索结果进行重排

    Args:
        query: 查询文本
        search_results: vector_search 返回的结果列表
        model: 重排模型
        top_k: 重排后返回多少条
        service_url: TEI 服务地址

    Returns:
        重排后的结果列表（包含原始字段 + rerank_score + rerank_rank）
    """
    if not search_results:
        print("  ⚠️ 无检索结果可重排")
        return []

    # 提取文档文本用于重排（截取前 512 字符避免超长）
    documents = []
    for r in search_results:
        text = r.get("content", "") or r.get("text", "")
        if len(text) > 512:
            text = text[:512]
        documents.append(text if text.strip() else " ")

    # 调用 TEI 重排服务
    rerank_results = call_tei_rerank(
        query=query,
        documents=documents,
        model=model,
        top_k=top_k,
    )

    if not rerank_results:
        print("  ⚠️ 重排失败，返回原始结果")
        for i, r in enumerate(search_results[:top_k]):
            r["rerank_score"] = 0.0
            r["rerank_rank"] = i + 1
        return search_results[:top_k]

    # 将重排分数合并回原始结果
    reranked = []
    for rank, item in enumerate(rerank_results, 1):
        orig_idx = item["index"]
        if orig_idx < len(search_results):
            result = search_results[orig_idx].copy()
            result["rerank_score"] = item["score"]
            result["rerank_rank"] = rank
            reranked.append(result)

    return reranked


# ===================== 【结果输出】 =====================

def print_rerank_results(
    query: str,
    original_results: List[Dict],
    reranked_results: List[Dict],
    model: str,
):
    """格式化输出重排结果"""
    print()
    print("=" * 78)
    print(f"  重排结果 (模型: {RERANK_MODELS.get(model, {}).get('name', model)})")
    print(f"  查询: {query}")
    print("=" * 78)

    if not reranked_results:
        print("  无结果")
        return

    # 分数统计
    scores = [r["rerank_score"] for r in reranked_results]
    print(f"\n  重排分数分布: 最高={max(scores):.4f}  最低={min(scores):.4f}  "
          f"平均={sum(scores)/len(scores):.4f}")

    # 排序变化对比表
    print(f"\n  {'─' * 76}")
    print(f"  {'重排':>4}  {'原始':>4}  {'重排分':>8}  {'原始分':>8}  {'变化':>4}  {'来源文件':<18}  内容预览")
    print(f"  {'─' * 76}")

    for r in reranked_results:
        rerank_rank = r.get("rerank_rank", "-")
        orig_rank = r.get("rank", "-")
        rerank_score = r.get("rerank_score", 0)
        orig_score = r.get("score", 0)
        source = r.get("source_file", "")[:18]
        preview = (r.get("text", "") or "")[:50].replace("\n", " ")

        # 排序变化标记
        if isinstance(rerank_rank, int) and isinstance(orig_rank, int):
            diff = orig_rank - rerank_rank
            if diff > 0:
                arrow = f"↑{diff}"
            elif diff < 0:
                arrow = f"↓{abs(diff)}"
            else:
                arrow = "→"
        else:
            arrow = ""

        print(f"  {rerank_rank:>4}  {orig_rank:>4}  {rerank_score:>8.4f}  {orig_score:>8.4f}  "
              f"{arrow:>4}  {source:<18}  {preview}")

    print(f"  {'─' * 76}")

    # 详细输出前 5 条
    print(f"\n  Top-5 详细内容:")
    for r in reranked_results[:5]:
        print(f"\n  [{r.get('rerank_rank', '-')}] 重排分={r.get('rerank_score', 0):.4f}  "
              f"原始分={r.get('score', 0):.4f}  "
              f"来源={r.get('source_file', '')}")
        print(f"      标题: {r.get('title', '')}")
        content = (r.get("content", "") or r.get("text", ""))[:300]
        print(f"      内容: {content}{'...' if len(r.get('content', '') or r.get('text', '')) > 300 else ''}")


def print_collections_list(collections):
    """打印可用 Collection 列表（与 vector_search 格式一致）"""
    print(f"\n  可用 Collection ({len(collections)} 个):")
    print(f"  {'─' * 66}")
    for i, c in enumerate(collections, 1):
        label = c["qdrant_path"]
        nv = f"  命名向量: {', '.join(c['named_vectors'])}" if c.get("named_vectors") else ""
        print(f"  [{i}] {c['name']}")
        print(f"      数据点: {c['points_count']}  |  维度: {c['dimension']}  |  存储: {label}{nv}")
    print()


# ===================== 【直接重排模式（不依赖 vector_search）】 =====================

def rerank_standalone(
    query: str,
    documents: List[str],
    model: str = DEFAULT_MODEL,
    top_k: Optional[int] = None,
) -> List[Dict]:
    """
    独立重排模式：直接传入文档列表进行重排，不依赖 vector_search

    Args:
        query: 查询文本
        documents: 文档文本列表
        model: 重排模型
        top_k: 返回前 K 条

    Returns:
        重排结果列表
    """
    return call_tei_rerank(
        query=query, documents=documents, model=model, top_k=top_k,
    )


# ===================== 【主入口】 =====================

def main():
    parser = argparse.ArgumentParser(description="文档重排系统 - 支持 BGE / Qwen 重排模型")
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="查询文本（不指定则进入交互模式）")
    parser.add_argument("--model", "-m", type=str, default=DEFAULT_MODEL,
                        choices=list(RERANK_MODELS.keys()),
                        help=f"重排模型 (默认: {DEFAULT_MODEL})")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N,
                        help=f"从 vector_search 取多少条进行重排 (默认: {DEFAULT_TOP_N})")
    parser.add_argument("--rerank-top-k", type=int, default=DEFAULT_RERANK_TOP_K,
                        help=f"重排后返回多少条 (默认: {DEFAULT_RERANK_TOP_K})")
    parser.add_argument("--strategy", type=str, default="fusion",
                        choices=["single", "multi", "fusion", "hybrid"],
                        help="检索策略 (默认: fusion)")
    parser.add_argument("--col", type=int, default=1,
                        help="选择 Collection 编号 (默认: 1，启动时列出所有可选)")
    parser.add_argument("--no-llm-rewrite", action="store_true",
                        help="禁用 LLM 查询重写")
    parser.add_argument("--method", type=str, default=None,
                        help="过滤分块方法: design / hierarchy / semantic")
    parser.add_argument("--role", type=str, default=None,
                        help="过滤块角色: parent / child / search / chunk")
    parser.add_argument("--source", type=str, default=None,
                        help="过滤来源文件")
    parser.add_argument("--service-url", type=str, default=get_service_url(),
                        help=f"TEI 重排服务地址 (默认: {get_service_url()})")
    args = parser.parse_args()

    _RUNTIME_CFG["service_url"] = args.service_url

    print()
    print("=" * 78)
    print("       文档重排系统 - Reranker (BGE / Qwen)")
    print("=" * 78)
    print(f"  重排服务: {get_service_url()}")
    print(f"  重排模型: {RERANK_MODELS[args.model]['name']} ({RERANK_MODELS[args.model]['description']})")
    print(f"  检索 Top-N: {args.top_n}  →  重排 Top-K: {args.rerank_top_k}")
    print(f"  检索策略: {STRATEGIES.get(args.strategy, args.strategy)}")

    # 检查重排服务
    print(f"\n  检查重排服务...", end="", flush=True)
    available = check_rerank_service(get_service_url())
    if available:
        print(" ✅ 可用")
    else:
        print(" ❌ 不可用")
        print(f"  请确认 TEI 服务已启动: {get_service_url()}")

    # 导入 vector_search 模块
    try:
        vs = _import_vector_search()
    except Exception as e:
        print(f"\n  ❌ 导入 vector_search 失败: {e}")
        print(f"     请确保 vector_search.py 存在于: {os.path.join(_RAG_DIR, 'search')}")
        return

    # 发现 collections
    print(f"\n  扫描向量库...")
    collections = vs["discover_collections"]()
    if not collections:
        print("  ❌ 未找到任何 Collection，请先构建索引")
        return

    print_collections_list(collections)

    # 选择 collection
    col_idx = args.col - 1
    if col_idx < 0 or col_idx >= len(collections):
        print(f"  ❌ 无效 Collection 编号 {args.col}，请选择 1-{len(collections)}")
        return

    coll = collections[col_idx]
    print(f"  已选择: [{args.col}] {coll['name']} ({coll['points_count']} 条)")

    if args.query:
        _run_single_query(args, vs, coll)
    else:
        _run_interactive(args, vs, collections, col_idx)


def _run_single_query(args, vs, coll):
    """单次查询模式"""
    query = args.query
    print(f"\n  {'─' * 70}")
    print(f"  查询: {query}")
    print(f"  {'─' * 70}")

    # 获取客户端
    client = vs["get_client_for_collection"](coll)

    try:
        # Step 1: 向量检索（复用 vector_search 逻辑）
        print(f"\n  [Step 1] 向量检索 (Top-{args.top_n})...")
        search_results = execute_search_for_rerank(
            vs, client, coll, query,
            top_n=args.top_n,
            strategy=args.strategy,
            use_llm=not args.no_llm_rewrite,
            method=args.method,
            role=args.role,
            source=args.source,
        )

        if not search_results:
            print("  ❌ 未获取到检索结果")
            return

        print(f"  ✅ 获取到 {len(search_results)} 条检索结果")

        # Step 2: 重排
        print(f"\n  [Step 2] 重排 (模型={args.model})...")
        reranked = rerank_search_results(
            query=query,
            search_results=search_results,
            model=args.model,
            top_k=args.rerank_top_k,
        )

        # Step 3: 输出结果
        print_rerank_results(query, search_results, reranked, args.model)

        # Step 4: JSON 格式输出
        print(f"\n  JSON 格式结果 (Top-{args.rerank_top_k}):")
        json_output = []
        for r in reranked:
            json_output.append({
                "rerank_rank": r.get("rerank_rank"),
                "rerank_score": r.get("rerank_score"),
                "original_rank": r.get("rank"),
                "original_score": r.get("score"),
                "source_file": r.get("source_file", ""),
                "title": r.get("title", ""),
                "text_preview": (r.get("text", "") or "")[:200],
            })
        print(json.dumps(json_output, ensure_ascii=False, indent=2))

    finally:
        if client:
            client.close()


def _run_interactive(args, vs, collections, current_idx):
    """交互模式"""
    coll = collections[current_idx]
    client = vs["get_client_for_collection"](coll)

    model = args.model
    top_n = args.top_n
    rerank_top_k = args.rerank_top_k
    strategy = args.strategy
    method_filter = args.method
    role_filter = args.role
    source_filter = args.source

    print(f"\n  输入查询进行重排，输入 quit 退出")
    print(f"  命令: /model /col /strategy /topn /topk /status /help\n")

    try:
        while True:
            try:
                prompt = f"\n\033[36m  [rerank:{model}|{strategy}] 查询> \033[0m"
                query = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  再见!")
                break

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                print("  再见!")
                break

            if query.startswith("/"):
                parts = query.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd == "/help":
                    print("""
  命令说明:
    直接输入问题          执行检索 + 重排
    /col <编号>           切换 Collection
    /model <名称>         切换重排模型: bge / qwen
    /strategy <名称>      切换检索策略: single / multi / fusion / hybrid
    /topn <数字>          设置从 vector_search 取多少条 (默认 20)
    /topk <数字>          设置重排后返回多少条 (默认 10)
    /method <名称>        过滤分块方法: design / hierarchy / semantic
    /role <名称>          过滤块角色: parent / child / search / chunk
    /source <关键词>      过滤来源文件
    /clear                清除所有过滤条件
    /status               显示当前配置
    /check                检查重排服务状态
    /list                 列出所有 Collection
    quit / exit           退出
""")
                elif cmd == "/col":
                    try:
                        idx = int(arg) - 1
                        if 0 <= idx < len(collections):
                            if client:
                                client.close()
                            current_idx = idx
                            coll = collections[current_idx]
                            client = vs["get_client_for_collection"](coll)
                            print(f"  已切换到: [{arg}] {coll['name']} ({coll['points_count']} 条)")
                        else:
                            print(f"  无效编号，请选择 1-{len(collections)}")
                    except ValueError:
                        print("  用法: /col <编号>")

                elif cmd == "/model":
                    if arg in RERANK_MODELS:
                        model = arg
                        print(f"  重排模型: {RERANK_MODELS[model]['name']}")
                    else:
                        print(f"  可选模型: {', '.join(RERANK_MODELS.keys())}")

                elif cmd == "/strategy":
                    if arg in STRATEGIES:
                        strategy = arg
                        print(f"  检索策略: {STRATEGIES[strategy]}")
                    else:
                        print(f"  可选策略: {', '.join(STRATEGIES.keys())}")

                elif cmd == "/topn":
                    try:
                        top_n = max(1, min(100, int(arg)))
                        print(f"  检索 Top-N: {top_n}")
                    except ValueError:
                        print("  用法: /topn <数字>")

                elif cmd == "/topk":
                    try:
                        rerank_top_k = max(1, min(50, int(arg)))
                        print(f"  重排 Top-K: {rerank_top_k}")
                    except ValueError:
                        print("  用法: /topk <数字>")

                elif cmd == "/method":
                    valid = ("design", "hierarchy", "semantic")
                    if arg.lower() in valid:
                        method_filter = arg.lower()
                        print(f"  方法过滤: {method_filter}")
                    elif not arg:
                        method_filter = None
                        print("  方法过滤已清除")
                    else:
                        print(f"  可选: {', '.join(valid)}，或留空清除")

                elif cmd == "/role":
                    valid = ("parent", "child", "search", "chunk")
                    if arg.lower() in valid:
                        role_filter = arg.lower()
                        print(f"  角色过滤: {role_filter}")
                    elif not arg:
                        role_filter = None
                        print("  角色过滤已清除")
                    else:
                        print(f"  可选: {', '.join(valid)}，或留空清除")

                elif cmd == "/source":
                    if not arg:
                        source_filter = None
                        print("  来源过滤已清除")
                    else:
                        source_filter = arg
                        print(f"  来源过滤: {source_filter}")

                elif cmd == "/clear":
                    method_filter = None
                    role_filter = None
                    source_filter = None
                    print("  所有过滤条件已清除")

                elif cmd == "/status":
                    print(f"  重排服务: {get_service_url()}")
                    print(f"  重排模型: {RERANK_MODELS[model]['name']}")
                    print(f"  Collection: {coll['name']} ({coll['points_count']} 条)")
                    print(f"  检索策略: {STRATEGIES.get(strategy, strategy)}")
                    print(f"  检索 Top-N: {top_n}")
                    print(f"  重排 Top-K: {rerank_top_k}")
                    if method_filter:
                        print(f"  方法过滤: {method_filter}")
                    if role_filter:
                        print(f"  角色过滤: {role_filter}")
                    if source_filter:
                        print(f"  来源过滤: {source_filter}")

                elif cmd == "/check":
                    ok = check_rerank_service(get_service_url())
                    print(f"  重排服务: {'✅ 可用' if ok else '❌ 不可用'}")

                elif cmd == "/list":
                    print_collections_list(collections)

                else:
                    print(f"  未知命令: {cmd}，输入 /help 查看帮助")

                continue

            # 执行检索 + 重排
            print(f"  {'─' * 70}")
            print(f"  查询: {query}")
            print(f"  {'─' * 70}")

            try:
                # Step 1: 向量检索
                print(f"\n  [Step 1] 向量检索 (Top-{top_n}, {STRATEGIES.get(strategy, strategy)})...")
                search_results = execute_search_for_rerank(
                    vs, client, coll, query,
                    top_n=top_n,
                    strategy=strategy,
                    use_llm=False,
                    method=method_filter,
                    role=role_filter,
                    source=source_filter,
                )

                if not search_results:
                    print("  ❌ 未获取到检索结果")
                    continue

                print(f"  ✅ 获取到 {len(search_results)} 条结果")

                # Step 2: 重排
                print(f"\n  [Step 2] 重排 (模型={model})...")
                reranked = rerank_search_results(
                    query=query,
                    search_results=search_results,
                    model=model,
                    top_k=rerank_top_k,
                )

                # Step 3: 输出
                print_rerank_results(query, search_results, reranked, model)

            except Exception as e:
                print(f"\n  ❌ 执行失败: {e}")
                import traceback
                traceback.print_exc()

    finally:
        if client:
            client.close()


if __name__ == "__main__":
    main()
