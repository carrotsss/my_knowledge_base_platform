"""
run_pipeline.py - 知识库分块检索完整管线

使用方式：
  # 1. 完整管线：分块 → 向量化 → 检索
  python run_pipeline.py --json docx_01_content_list_v2.json

  # 2. 仅构建索引（假设父块/子块已生成）
  python run_pipeline.py --build-index

  # 3. 交互式检索
  python run_pipeline.py --search

  # 4. 单次查询
  python run_pipeline.py --query "考核办法的评分标准"

  # 5. 完整管线（含父块生成）
  python run_pipeline.py --full --json docx_01_content_list_v2.json

管线流程：
  ┌─────────────────────────────────────────────────────────────┐
  │  Stage 1: 父块生成（gen_father_chunk.py）                    │
  │    原始JSON → 元素标准化 → 按标题拆分 → 合并短块 → 生成摘要    │
  │    输出: father_chunk/, father_chunk_text/                   │
  ├─────────────────────────────────────────────────────────────┤
  │  Stage 2: 子块生成（gen_father_chunk.py）                    │
  │    父块 → 超长元素拆分 → Token贪心拼接 → 尾块合并              │
  │    输出: fine_chunk/, fine_chunk/index.json                  │
  ├─────────────────────────────────────────────────────────────┤
  │  Stage 3: 向量化索引（chunk_index.py）                       │
  │    子块 → 构建优化检索文本 → 批量embedding → 持久化            │
  │    输出: chunk_index/vectors.npy, metadata.json              │
  ├─────────────────────────────────────────────────────────────┤
  │  Stage 4: 检索服务（chunk_search.py）                        │
  │    查询 → 向量化 → 余弦相似度TopK → 父块回溯 → 上下文组装     │
  │    输出: 子块片段 + 父块完整内容 + LLM上下文                   │
  └─────────────────────────────────────────────────────────────┘
"""

import argparse
import json
import os
import sys
import time


def stage_build_chunks(json_file: str):
    """
    Stage 1+2: 运行父块/子块分块管线

    调用 gen_father_chunk.py 的 run_process 函数
    """
    print("\n" + "=" * 60)
    print("📦 Stage 1+2: 父块 + 子块分块")
    print("=" * 60)

    if not os.path.exists(json_file):
        print(f"❌ 文件不存在: {json_file}")
        return False

    # 动态导入 gen_father_chunk
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from gen_father_chunk import run_process
    except ImportError as e:
        print(f"❌ 无法导入 gen_father_chunk: {e}")
        return False

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    t0 = time.time()
    run_process(data)
    t1 = time.time()
    print(f"\n✅ 分块完成，耗时 {t1 - t0:.1f}s")
    return True


def stage_build_index():
    """
    Stage 3: 构建向量索引
    """
    print("\n" + "=" * 60)
    print("🔢 Stage 3: 构建向量索引")
    print("=" * 60)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from chunk_index import build_index
    except ImportError as e:
        print(f"❌ 无法导入 chunk_index: {e}")
        return False

    t0 = time.time()
    config = build_index()
    t1 = time.time()

    if not config:
        print("❌ 索引构建失败")
        return False

    print(f"\n✅ 索引构建完成，耗时 {t1 - t0:.1f}s")
    return True


def stage_search(query: str = None, interactive: bool = False):
    """
    Stage 4: 检索服务
    """
    print("\n" + "=" * 60)
    print("🔍 Stage 4: 子块检索 + 父块回溯")
    print("=" * 60)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from chunk_search import ChunkSearchEngine, MODE_HYBRID
    except ImportError as e:
        print(f"❌ 无法导入 chunk_search: {e}")
        return

    engine = ChunkSearchEngine(lazy_load=False)

    if engine.total_chunks == 0:
        print("❌ 索引为空，请先构建索引")
        return

    print(f"已加载 {engine.total_chunks} 个子块, {engine.total_father_chunks} 个父块\n")

    if interactive:
        _interactive_search(engine)
    elif query:
        _single_search(engine, query)


def _single_search(engine, query: str):
    """单次查询"""
    from chunk_search import MODE_HYBRID
    result = engine.search_with_father(query, top_k=5, mode=MODE_HYBRID)

    print(f"查询: {query}")
    print(f"命中: {result['total_child_hits']} 子块, {result['total_father_hits']} 父块")
    print(f"耗时: {result['elapsed_ms']}ms\n")

    if result["context"]:
        print(result["context"])
    else:
        print("未找到相关内容")


def _interactive_search(engine):
    """交互式检索"""
    from chunk_search import MODE_HYBRID
    print("输入查询文本（输入 'quit' 退出）:\n")

    while True:
        try:
            query = input("🔍 查询: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出")
            break

        if not query or query.lower() in ("quit", "exit", "q"):
            break

        result = engine.search_with_father(query, top_k=5, mode=MODE_HYBRID)

        print(f"\n命中 {result['total_child_hits']} 个子块, "
              f"{result['total_father_hits']} 个父块 "
              f"(耗时 {result['elapsed_ms']}ms)\n")

        if result["context"]:
            ctx = result["context"]
            if len(ctx) > 3000:
                print(ctx[:3000])
                print(f"\n... (共 {len(ctx)} 字符，已截断)")
            else:
                print(ctx)
        else:
            print("未找到相关内容")
        print("-" * 50)


def run_full_pipeline(json_file: str):
    """
    完整管线：分块 → 索引 → 检索
    """
    print("\n" + "🚀" * 20)
    print("  知识库分块检索完整管线")
    print("🚀" * 20)

    total_t0 = time.time()

    # Stage 1+2: 分块
    if not stage_build_chunks(json_file):
        return

    # Stage 3: 索引
    if not stage_build_index():
        return

    # Stage 4: 进入交互检索
    stage_search(interactive=True)

    total_t1 = time.time()
    print(f"\n✅ 管线总耗时: {total_t1 - total_t0:.1f}s")


# ===================== 【API 集成接口】 =====================
# 供 FastAPI 或其他后端服务直接调用

def api_search(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid",
    score_threshold: float = 0.3,
) -> dict:
    """
    API 检索接口（供后端服务调用）

    Args:
        query: 查询文本
        top_k: 返回数量
        mode: child/father/hybrid
        score_threshold: 最低分数

    Returns:
        检索结果字典
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chunk_search import get_search_engine

    engine = get_search_engine()
    return engine.search_with_father(query, top_k, score_threshold, mode)


# ===================== 【CLI 入口】 =====================
def main():
    parser = argparse.ArgumentParser(
        description="知识库分块检索管线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 完整管线（从原始JSON到检索）
  python run_pipeline.py --full --json docx_01_content_list_v2.json

  # 仅构建索引
  python run_pipeline.py --build-index

  # 交互式检索
  python run_pipeline.py --search

  # 单次查询
  python run_pipeline.py --query "考核办法的评分标准"
        """,
    )

    parser.add_argument("--full", action="store_true", help="完整管线（分块+索引+检索）")
    parser.add_argument("--json", type=str, help="原始文档 JSON 文件路径")
    parser.add_argument("--build-index", action="store_true", help="仅构建向量索引")
    parser.add_argument("--search", action="store_true", help="交互式检索")
    parser.add_argument("--query", type=str, help="单次查询文本")
    parser.add_argument("--top-k", type=int, default=5, help="检索返回数量（默认5）")

    args = parser.parse_args()

    if args.full:
        if not args.json:
            print("❌ --full 模式需要指定 --json 文件")
            return
        run_full_pipeline(args.json)

    elif args.build_index:
        stage_build_index()

    elif args.search:
        stage_search(interactive=True)

    elif args.query:
        stage_search(query=args.query)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
