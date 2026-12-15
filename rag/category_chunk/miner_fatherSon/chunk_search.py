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
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from llm_client import get_embedding_single
from chunk_index import (
    INDEX_DIR,
    load_father_chunks,
    load_father_text,
    extract_father_summary,
    extract_father_titles,
)

# ===================== 【配置】 =====================
# 检索参数
DEFAULT_TOP_K = 10            # 默认返回 Top-K 子块
DEFAULT_SCORE_THRESHOLD = 0.3  # 最低相似度阈值
FATHER_CONTEXT_CHARS = 3000   # 父块上下文最大字符数

# 检索模式
MODE_CHILD = "child"       # 仅返回子块
MODE_FATHER = "father"     # 回溯到父块
MODE_HYBRID = "hybrid"     # 子块 + 父块（推荐）


# ===================== 【索引加载器】 =====================
class ChunkSearchEngine:
    """子块向量检索引擎"""

    def __init__(self, index_dir: str = INDEX_DIR, lazy_load: bool = True):
        """
        初始化检索引擎

        Args:
            index_dir: 索引目录路径
            lazy_load: 是否延迟加载（首次检索时加载索引）
        """
        self.index_dir = index_dir
        self.vectors: Optional[np.ndarray] = None
        self.metadata: List[Dict] = []
        self.father_cache: Dict[str, Dict] = {}
        self.config: Dict = {}
        self._loaded = False

        if not lazy_load:
            self._load_index()

    def _ensure_loaded(self):
        """确保索引已加载"""
        if not self._loaded:
            self._load_index()

    def _load_index(self):
        """从磁盘加载索引文件"""
        t0 = time.time()

        # 1. 加载向量矩阵
        vectors_path = os.path.join(self.index_dir, "vectors.npy")
        if not os.path.exists(vectors_path):
            raise FileNotFoundError(f"索引文件不存在: {vectors_path}")
        self.vectors = np.load(vectors_path)
        # L2 归一化（加速余弦相似度计算为点积）
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # 避免除零
        self.vectors_normed = self.vectors / norms

        # 2. 加载元数据
        metadata_path = os.path.join(self.index_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        # 3. 加载父块缓存
        cache_path = os.path.join(self.index_dir, "father_cache.json")
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                self.father_cache = json.load(f)

        # 4. 加载配置
        config_path = os.path.join(self.index_dir, "index_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)

        self._loaded = True
        t1 = time.time()
        print(f"📂 索引加载完成: {len(self.metadata)} 条子块, "
              f"{len(self.father_cache)} 个父块, 耗时 {t1 - t0:.2f}s")

    @property
    def total_chunks(self) -> int:
        self._ensure_loaded()
        return len(self.metadata)

    @property
    def total_father_chunks(self) -> int:
        self._ensure_loaded()
        return len(self.father_cache)

    # ===================== 【核心检索】 =====================
    def search_child_chunks(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """
        检索最相似的子块

        Args:
            query: 查询文本
            top_k: 返回数量
            score_threshold: 最低相似度阈值

        Returns:
            子块结果列表，每项包含:
              - fine_global_index: 子块全局索引
              - father_chunk_id: 所属父块ID
              - content: 子块内容
              - score: 相似度分数
              - rank: 排名
        """
        self._ensure_loaded()

        if self.vectors_normed is None or len(self.metadata) == 0:
            return []

        # 1. 向量化查询
        query_vec = get_embedding_single(query)
        if not query_vec:
            return []
        query_arr = np.array(query_vec, dtype=np.float32).reshape(1, -1)
        # L2 归一化
        norm = np.linalg.norm(query_arr)
        if norm > 0:
            query_arr = query_arr / norm

        # 2. 批量余弦相似度（归一化后点积 = 余弦相似度）
        scores = (self.vectors_normed @ query_arr.T).flatten()

        # 3. 取 Top-K（使用 argpartition 避免全排序）
        actual_k = min(top_k * 2, len(scores))  # 多取一些，过滤后再截断
        if actual_k < len(scores):
            top_indices = np.argpartition(scores, -actual_k)[-actual_k:]
        else:
            top_indices = np.arange(len(scores))

        # 按分数降序排列
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        # 4. 过滤 + 构建结果
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < score_threshold:
                continue
            if len(results) >= top_k:
                break

            meta = self.metadata[idx]
            results.append({
                "fine_global_index": meta.get("fine_global_index"),
                "fine_local_index": meta.get("fine_local_index"),
                "father_chunk_id": meta.get("father_chunk_id", ""),
                "content": meta.get("content", ""),
                "file_name": meta.get("file_name", ""),
                "actual_length": meta.get("actual_length", 0),
                "score": round(score, 4),
                "rank": len(results) + 1,
            })

        # 补充 rank
        for i, r in enumerate(results):
            r["rank"] = i + 1

        return results

    # ===================== 【父块回溯】 =====================
    def retrieve_father_chunk(self, father_chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        根据 father_chunk_id 获取父块完整内容

        优先从缓存读取，缓存未命中则读盘

        Args:
            father_chunk_id: 父块 ID

        Returns:
            父块信息字典:
              - father_chunk_id: 父块ID
              - summary: 父块摘要
              - titles: 标题链
              - full_text: 父块纯文本
              - total_token_count: 总Token数
              - total_char_count: 总字符数
        """
        self._ensure_loaded()

        # 1. 先查缓存
        if father_chunk_id in self.father_cache:
            cached = self.father_cache[father_chunk_id]
            return {
                "father_chunk_id": father_chunk_id,
                **cached,
            }

        # 2. 缓存未命中，从磁盘加载
        father_file = os.path.join("father_chunk", f"{father_chunk_id}.json")
        father_text_file = os.path.join("father_chunk_text", f"{father_chunk_id}.json")

        result = {"father_chunk_id": father_chunk_id}

        if os.path.exists(father_file):
            with open(father_file, "r", encoding="utf-8") as f:
                father_data = json.load(f)
            result["summary"] = extract_father_summary(father_data)
            result["titles"] = extract_father_titles(father_data)

        if os.path.exists(father_text_file):
            with open(father_text_file, "r", encoding="utf-8") as f:
                ft = json.load(f)
            result["full_text"] = ft.get("content", "")
            result["total_token_count"] = ft.get("total_token_count", 0)
            result["total_char_count"] = ft.get("total_char_count", 0)
            result["merge_type"] = ft.get("merge_type", "")
            # 补充缓存
            self.father_cache[father_chunk_id] = {
                "summary": result.get("summary", ""),
                "titles": result.get("titles", ""),
                "full_text": result.get("full_text", ""),
                "total_token_count": result.get("total_token_count", 0),
                "total_char_count": result.get("total_char_count", 0),
                "merge_type": result.get("merge_type", ""),
            }

        return result if "summary" in result or "full_text" in result else None

    # ===================== 【混合检索：子块 → 父块】 =====================
    def search_with_father(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        mode: str = MODE_HYBRID,
        max_father_text_chars: int = FATHER_CONTEXT_CHARS,
    ) -> Dict[str, Any]:
        """
        子块检索 + 父块回溯（核心接口）

        流程：
          1. 检索 Top-K 子块
          2. 收集去重的 father_chunk_id
          3. 回溯每个父块的完整内容
          4. 按模式组装返回结果

        Args:
            query: 查询文本
            top_k: 子块检索数量
            score_threshold: 最低分数阈值
            mode: 检索模式 (child/father/hybrid)
            max_father_text_chars: 父块文本最大返回字符数

        Returns:
            {
                "query": "原始查询",
                "mode": "检索模式",
                "total_child_hits": 命中子块数,
                "total_father_hits": 去重后父块数,
                "child_results": [子块结果列表],
                "father_results": [父块结果列表],
                "context": "组装好的 LLM 上下文（hybrid 模式）",
            }
        """
        t0 = time.time()

        # 1. 检索子块
        child_results = self.search_child_chunks(query, top_k, score_threshold)

        if not child_results:
            return {
                "query": query,
                "mode": mode,
                "total_child_hits": 0,
                "total_father_hits": 0,
                "child_results": [],
                "father_results": [],
                "context": "",
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }

        # 2. 收集去重父块 ID（按最高子块分数排序）
        father_id_to_best_score = {}
        for cr in child_results:
            fid = cr["father_chunk_id"]
            if fid not in father_id_to_best_score or cr["score"] > father_id_to_best_score[fid]:
                father_id_to_best_score[fid] = cr["score"]

        # 按最佳子块分数降序排列父块
        sorted_father_ids = sorted(
            father_id_to_best_score.keys(),
            key=lambda fid: father_id_to_best_score[fid],
            reverse=True,
        )

        # 3. 回溯父块
        father_results = []
        for fid in sorted_father_ids:
            father = self.retrieve_father_chunk(fid)
            if father:
                # 截断过长文本
                if len(father.get("full_text", "")) > max_father_text_chars:
                    father["full_text"] = father["full_text"][:max_father_text_chars] + "..."
                # 附加命中该父块的子块列表
                father["matched_children"] = [
                    cr for cr in child_results if cr["father_chunk_id"] == fid
                ]
                father["best_score"] = round(father_id_to_best_score[fid], 4)
                father_results.append(father)

        # 4. 按模式组装
        result = {
            "query": query,
            "mode": mode,
            "total_child_hits": len(child_results),
            "total_father_hits": len(father_results),
            "child_results": child_results if mode != MODE_FATHER else [],
            "father_results": father_results if mode != MODE_CHILD else [],
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }

        # 5. hybrid 模式：组装 LLM 上下文
        if mode == MODE_HYBRID:
            result["context"] = self._build_llm_context(query, child_results, father_results)

        return result

    # ===================== 【LLM 上下文组装】 =====================
    def _build_llm_context(
        self,
        query: str,
        child_results: List[Dict],
        father_results: List[Dict],
    ) -> str:
        """
        组装给 LLM 的检索上下文

        结构：
          [检索摘要]
          [父块1: 摘要 + 命中的子块片段]
          [父块2: 摘要 + 命中的子块片段]
          ...
        """
        parts = []
        parts.append(f"=== 检索结果（共 {len(father_results)} 个相关文档块，"
                     f"{len(child_results)} 个匹配片段）===\n")

        for i, father in enumerate(father_results, 1):
            parts.append(f"--- 文档块 {i}（相关度: {father.get('best_score', 0):.3f}）---")

            # 标题路径
            if father.get("titles"):
                parts.append(f"[文档结构] {father['titles']}")

            # 摘要
            if father.get("summary"):
                parts.append(f"[摘要] {father['summary']}")

            # 命中的子块片段（精确匹配内容）
            matched = father.get("matched_children", [])
            if matched:
                parts.append("[匹配片段]")
                for j, child in enumerate(matched, 1):
                    content = child.get("content", "")
                    parts.append(f"  片段{j}（相似度 {child.get('score', 0):.3f}）: {content}")

            # 父块完整文本（截断版）
            full_text = father.get("full_text", "")
            if full_text:
                parts.append(f"[完整内容] {full_text}")

            parts.append("")  # 空行分隔

        return "\n".join(parts)

    # ===================== 【批量查询】 =====================
    def batch_search(
        self,
        queries: List[str],
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        mode: str = MODE_HYBRID,
    ) -> List[Dict[str, Any]]:
        """批量查询（内部仍逐条检索，但共享索引加载）"""
        self._ensure_loaded()
        results = []
        for query in queries:
            result = self.search_with_father(query, top_k, score_threshold, mode)
            results.append(result)
        return results


# ===================== 【便捷函数】 =====================
_engine_instance: Optional[ChunkSearchEngine] = None


def get_search_engine(index_dir: str = INDEX_DIR) -> ChunkSearchEngine:
    """获取全局单例检索引擎"""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ChunkSearchEngine(index_dir=index_dir, lazy_load=True)
    return _engine_instance


def search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    mode: str = MODE_HYBRID,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> Dict[str, Any]:
    """
    快捷检索函数

    Usage:
        from chunk_search import search
        result = search("考核办法的评分标准")
        print(result["context"])
    """
    engine = get_search_engine()
    return engine.search_with_father(query, top_k, score_threshold, mode)


# ===================== 【入口 - 交互式检索】 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("📚 知识库子块检索引擎")
    print("=" * 60)

    engine = ChunkSearchEngine(lazy_load=False)

    if engine.total_chunks == 0:
        print("❌ 索引为空，请先运行 chunk_index.py 构建索引")
    else:
        print(f"\n已加载 {engine.total_chunks} 个子块, {engine.total_father_chunks} 个父块")
        print("输入查询文本（输入 'quit' 退出）:\n")

        while True:
            try:
                query = input("🔍 查询: ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not query or query.lower() in ("quit", "exit", "q"):
                break

            result = engine.search_with_father(query, top_k=5, mode=MODE_HYBRID)

            print(f"\n命中 {result['total_child_hits']} 个子块, "
                  f"{result['total_father_hits']} 个父块 "
                  f"(耗时 {result['elapsed_ms']}ms)\n")

            if result["context"]:
                # 打印前 2000 字符
                ctx = result["context"]
                if len(ctx) > 2000:
                    print(ctx[:2000])
                    print(f"\n... (上下文共 {len(ctx)} 字符，已截断)")
                else:
                    print(ctx)
            print("-" * 40)
