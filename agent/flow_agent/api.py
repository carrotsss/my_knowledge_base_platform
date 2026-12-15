"""
flow_agent/api.py
=================
基于 LangGraph 工作流的智能问答流式接口
========================================================
SSE 协议，将 LangGraph 工作流的每个节点
执行过程通过 SSE 事件实时推送给前端。

SSE 事件协议（与 agentflow-dev 保持一致）：
  data: {"type": "control",   "signal": "START"|"END", ...}
  data: {"type": "status_start", "task_id": "...", "title": "..."}
  data: {"type": "status_delta", "task_id": "...", "content": "..."}
  data: {"type": "status_end",   "task_id": "...", "title": "..."}
  data: {"type": "search",       "links": [...]}
  data: {"type": "answer",       "content": "..."}      ← 不含引用标签的干净文本
  data: {"type": "sup",          "content": "1"}        ← 独立引用角标（流式仅编号，aggregator 后补文件名）
  data: {"type": "report",       "content": "..."}
  data: {"type": "error",        "error_message": "..."}

工作流节点：
  planner   → 分析用户问题，生成子查询
  retriever → 并发检索知识库
  generator → 流式生成带引用的回答
  aggregator→ 合成最终报告
"""

import sys
import os
import json
import time
import logging
import re
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field, field_validator
from config.service_config import MIN_RERANK_SCORE
from agent.intent.intent import detect_unified_intent, detect_legal_concepts
from config.service_config import apply_intent_suffix
import config.service_config as _cfg

# 确保项目根目录在 sys.path
# 当前文件位于 agent/flow_agent/api.py，需向上两级到达项目根目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/flow-agent", tags=["FlowAgent 智能问答"])

# ─── 结果注册表（解决 LangGraph 状态副本问题） ──────────────────────────────────────
from ._result_registry import result_sinks as _result_sinks


# ─── 请求模型 ──────────────────────────────────────────────────────────────────

class FlowAgentRequest(BaseModel):
    """FlowAgent 智能问答请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    session_id: Optional[str] = Field("__default__", description="会话 ID")
    top_k: Optional[int] = Field(20, description="检索结果数量 (3-30)", ge=3, le=300)
    sources: Optional[List[str]] = Field(
        None,
        description="检索来源: ['vector', 'es', 'graph_rag']，不传则使用 vector+es+graph_rag"
    )
    collection_name: Optional[str] = Field(None, description="Qdrant collection 名称")
    es_mode: Optional[str] = Field("both", description="ES 检索模式: both / father / fine")
    es_father_index: Optional[str] = Field("", description="自定义 ES 父块索引名（不传则使用默认配置）")
    es_fine_index: Optional[str] = Field("", description="自定义 ES 子块索引名（不传则使用默认配置）")
    graph_workspace: Optional[str] = Field(None, description="知识图谱工作区名称，不传则使用默认工作区")
    enable_sub_queries: Optional[bool] = Field(False, description="是否启用子查询拆解（关闭则直接使用原始问题检索）")
    aggregate_sub_answers: Optional[bool] = Field(False, description="是否开启子查询分搜分答+汇总模式（开启后每个子查询独立检索、独立回答，最终汇总为完整答案）")
    min_rerank_score: Optional[float] = Field(MIN_RERANK_SCORE, ge=0.0, le=1.0, description="提示词上下文最低 rerank 分数阈值（低于此分数的结果不加入提示词）")
    history: Optional[str] = Field("", description="历史会话记录（超过3000字时自动用大模型提取摘要）")
    file_id_list: Optional[List[str]] = Field(None, description="用户可访问的文件 ID 白名单（不传=不过滤；传空数组=无任何权限；重排后过滤，graph_rag 结果不参与；元素自动转为字符串，数字/字符串均可传）")
    model_name: Optional[str] = Field("", description="LLM 模型名（不传=用默认配置 DeepSeek-V4-Flash；可选 Qwen3.6-27B-FP8 等，见 GET /api/flow-agent/models）")

    @field_validator("file_id_list", mode="before")
    @classmethod
    def _norm_file_id_list(cls, v):
        """file_id 统一转为字符串（兼容前端传数字型 id），None 保持不过滤语义"""
        if v is None:
            return v
        return [str(x) for x in v]


# ─── SSE 消息发射器（仿 agentflow-dev 的 make_sse_emitter） ─────────────────────

def make_sse_emitter(session_id: str):
    """
    创建 SSE 消息发射器闭包。

    返回的函数签名：
        emit(msg_type, task_id=None, title=None, content=None,
             signal=None, links=None, **extra) -> str

    每条消息自动注入 graphId（session_id），并格式化为 SSE 标准格式。
    """

    def emit_sse(
        msg_type: str,
        task_id: Optional[str] = None,
        title: Optional[str] = None,
        content: Optional[str] = None,
        signal: Optional[str] = None,
        links: Optional[List[Dict[str, str]]] = None,
        progress: Optional[str] = None,
        error_message: Optional[str] = None,
        **extra,
    ) -> str:
        payload: Dict[str, Any] = {
            "type": msg_type,
            "graphId": {"session_id": session_id},
        }

        optional_fields = {
            "task_id": task_id,
            "title": title,
            "content": content,
            "signal": signal,
            "links": links,
            "progress": progress,
            "error_message": error_message,
        }
        for key, value in optional_fields.items():
            if value is not None:
                payload[key] = value

        payload.update(extra)

        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return emit_sse


# ─── 节点描述映射 ──────────────────────────────────────────────────────────────

NODE_START_DESC = {
    "planner": "🧠 正在分析用户问题...",
    "retriever": "🔍 正在从知识库中检索相关资料...",
    "generator": "✍️ 正在生成回答...",
    "aggregator": "📊 正在整理引用来源...",
}

NODE_END_DESC = {
    "planner": "✅ 问题分析完成",
    "retriever": "✅ 知识库检索完成",
    "generator": "✅ 回答生成完成",
    "aggregator": "✅ 引用来源整理完成",
}

# 工作流执行计划（前端展示用）
WORKFLOW_STEPS = [
    {"id": "planner",    "label": "分析用户问题",   "icon": "🧠"},
    {"id": "retriever",  "label": "检索知识库",     "icon": "🔍"},
    {"id": "generator",  "label": "生成回答",       "icon": "✍️"},
    {"id": "aggregator", "label": "整理引用来源",   "icon": "📊"},
]

# 节点进度权重（总权重 = 100%）
NODE_WEIGHTS = {
    "planner": 10,
    "retriever": 30,
    "generator": 45,
    "aggregator": 15,
}


def calc_progress(completed_nodes: list) -> str:
    """根据已完成节点列表计算进度百分比"""
    total = sum(NODE_WEIGHTS.values())
    done = sum(NODE_WEIGHTS.get(n, 0) for n in completed_nodes)
    return f"{min(int(done / total * 100), 100)}%"


# ─── 从 LangChain 事件中提取内容 ────────────────────────────────────────────────

def extract_prompt_text(input_messages):
    """从 LangChain astream_events 的 input_messages 中提取 Prompt 文本"""
    if not input_messages or not isinstance(input_messages, list):
        return ""
    try:
        last_item = input_messages[-1]
        if isinstance(last_item, list) and len(last_item) > 0:
            last_item = last_item[-1]
        if hasattr(last_item, "content"):
            return str(last_item.content)
        elif isinstance(last_item, dict):
            return str(last_item.get("content", ""))
        return str(last_item)
    except Exception:
        return ""


# ─── 流式 <sup> 标签过滤器 ──────────────────────────────────────────────────────

class SupTagFilter:
    """流式 <sup>N</sup> 标签过滤器。

    在 LLM 流式 token 中实时检测 <sup>N</sup> 标签，
    将干净文本与引用编号分离，支持跨 chunk 边界。
    """

    def __init__(self):
        self._buf = ""
        self._citations = []  # 收集到的引用编号（去重）

    def feed(self, text: str) -> List[Dict[str, str]]:
        """输入一段流式文本，返回事件列表。

        每个事件为 {"type": "text"|"sup", "content": str}。
        """
        events = []
        self._buf += text

        while self._buf:
            idx = self._buf.find("<sup>")

            if idx == -1:
                # 无 <sup> 开头：检查是否有未完成的 '<' 前缀
                lt = self._buf.find("<")
                if lt != -1:
                    tail = self._buf[lt:]
                    # 可能是 <sup> 的不完整前缀
                    if "<sup>".startswith(tail):
                        if lt > 0:
                            events.append({"type": "text", "content": self._buf[:lt]})
                        self._buf = tail
                        break  # 等待更多数据
                    else:
                        # '<' 不是 <sup> 前缀，输出到 '<' 为止
                        events.append({"type": "text", "content": self._buf[:lt]})
                        self._buf = self._buf[lt:]
                        if lt == 0:
                            # 消费掉 '<' 字符，避免无限阻塞后续文本
                            events.append({"type": "text", "content": "<"})
                            self._buf = self._buf[1:]
                        break
                else:
                    # 安全输出（保留末尾 4 字符防止截断 '<sup'）
                    safe = len(self._buf) - 4
                    if safe > 0:
                        events.append({"type": "text", "content": self._buf[:safe]})
                        self._buf = self._buf[safe:]
                    break
            else:
                # idx >= 0: 找到 '<sup>'
                if idx > 0:
                    events.append({"type": "text", "content": self._buf[:idx]})
                self._buf = self._buf[idx:]

                end = self._buf.find("</sup>")
                if end == -1:
                    # 等待闭合标签
                    break

                inner = self._buf[5:end]  # <sup> 到 </sup> 之间的内容
                self._buf = self._buf[end + 6:]  # 跳过 </sup>

                # 提取数字（支持多种格式）
                # 1. 范围格式: "3-9" → 3,4,5,6,7,8,9
                # 2. 逗号分隔: "1,2,3" → 1,2,3
                # 3. 单个数字: "1" → 1
                range_match = re.match(r'^(\d+)\s*[-–—]\s*(\d+)$', inner.strip())
                if range_match:
                    start, end_num = int(range_match.group(1)), int(range_match.group(2))
                    if start <= end_num and end_num - start <= 20:  # 安全上限
                        expanded = [str(i) for i in range(start, end_num + 1)]
                    else:
                        expanded = re.findall(r'\d+', inner)
                else:
                    expanded = re.findall(r'\d+', inner)

                for n in expanded:
                    num = int(n)
                    if num not in self._citations:
                        self._citations.append(num)
                    events.append({"type": "sup", "content": n})

        return events

    def flush(self) -> List[Dict[str, str]]:
        """流结束时调用，输出缓冲区剩余内容。
        先尝试提取残留 <sup>N</sup> 标签，确保正文干净。
        """
        events = []
        if self._buf:
            # 先提取残留的 <sup>N</sup> 标签
            for match in re.finditer(r'<sup>(\d+)</sup>', self._buf):
                n = match.group(1)
                num = int(n)
                if num not in self._citations:
                    self._citations.append(num)
                events.append({"type": "sup", "content": n})
            # 剥离所有 <sup>...</sup> 标签后输出干净文本
            clean = re.sub(r'<sup>[^<]*</sup>', '', self._buf)
            if clean:
                events.append({"type": "text", "content": clean})
            self._buf = ""
        return events

    @property
    def citations(self) -> List[int]:
        return list(self._citations)


# ─── 意图识别辅助函数 ────────────────────────────────────────────────────────────

# ES 模式自适应关键词
_INDUSTRY_KEYWORDS = [
    "市场规模", "出货量", "营收", "产值", "增长率", "占比", "产量", "消费量",
    "储量", "需求", "供应", "销量", "进出口", "GDP", "装机", "产能",
]


def _apply_intent_to_request(req: FlowAgentRequest):
    """
    对请求执行统一意图识别（闲聊 + 法律，单次 LLM 调用），并根据结果更新 FlowAgent 的检索配置。

    闲聊和正常问答走相同的工作流，SSE 输出结构保持一致。
    is_law 用于切换检索库后缀和 ES 模式。

    Returns:
        (collection_name, es_father_index, es_fine_index, top_k, is_casual_chat)
    """
    query = req.query.strip()

    # ── 统一意图识别（闲聊 + 法律，单次 LLM 调用） ──
    try:
        intent_result = detect_unified_intent(query, req.history or "")
        is_casual_chat = intent_result.get("is_casual_chat", False)
        is_law = intent_result.get("is_law", False)
        method = intent_result.get("method", "unknown")
        logger.info(f"[FlowAgent 统一意图] query='{query[:50]}', casual={is_casual_chat}, law={is_law}, method={method}")
    except Exception as e:
        logger.warning(f"[FlowAgent 统一意图] 失败，使用默认配置: {e}")
        is_casual_chat = False
        is_law = False

    # ── 法律意图后续处理 ──
    apply_intent_suffix(is_law)

    # 法律概念映射
    legal_concepts = detect_legal_concepts(query)
    if legal_concepts:
        logger.info(f"[FlowAgent 法律概念] 匹配到法律概念: {legal_concepts}, query='{query[:50]}'")

    # ── 优化1: ES 检索模式自适应 ──
    # 法律条文类 → fine（子块精确匹配，按条款粒度检索）
    # 行业数据类 → father（父块完整上下文，保留表格结构）
    # 综合类 → both（默认混合检索）
    if not req.es_mode or req.es_mode == "both":
        if is_law:
            req.es_mode = "fine"
            logger.info(f"[FlowAgent ES自适应] 法律类问题 → es_mode=fine（子块精确匹配）")
        elif any(kw in query for kw in _INDUSTRY_KEYWORDS):
            req.es_mode = "father"
            logger.info(f"[FlowAgent ES自适应] 行业数据类问题 → es_mode=father（父块完整上下文）")

    # ── 优化2: 向量检索 top_k 动态调整 ──
    # 仅在用户未显式指定 top_k（使用默认值 20）时动态调整
    if req.top_k == 20:
        complexity_score = 0
        if any(kw in query for kw in ["包括哪些", "分为几类", "有哪些", "列举", "所有"]):
            complexity_score += 1
        if any(kw in query for kw in ["分析", "对比", "比较", "综合", "趋势", "原因"]):
            complexity_score += 1
        if complexity_score >= 2:
            req.top_k = 30
            logger.info(f"[FlowAgent top_k动态] 复杂查询 → top_k=25（广覆盖）")
        elif complexity_score == 0 and len(query) < 5:
            req.top_k = 10
            logger.info(f"[FlowAgent top_k动态] 简单事实查询 → top_k=10（精准少量）")

    # 请求未显式指定时，使用意图识别后更新的配置值
    collection_name = req.collection_name or _cfg.QDRANT_COLLECTION_NAME
    es_father_index = req.es_father_index or _cfg.ES_FATHER_INDEX
    es_fine_index = req.es_fine_index or _cfg.ES_FINE_INDEX
    return collection_name, es_father_index, es_fine_index, req.top_k, is_casual_chat


# ─── 流式 SSE 生成器（核心） ─────────────────────────────────────────────────────

async def flow_agent_sse_generator(req: FlowAgentRequest):
    """
    FlowAgent SSE 流式异步生成器。

    sse_generator_ana 模式：
    1. 创建 SSE emitter
    2. 初始化 FlowAgentGraph
    3. 遍历 astream_events 事件流
    4. 将 LangGraph 事件转换为前端 SSE 协议
    """
    from .workflow import FlowAgentGraph
    from .nodes import extract_images_from_results

    session_id = req.session_id or "__default__"
    emit = make_sse_emitter(session_id)
    start_time = time.perf_counter()

    # ── 意图识别 ──
    _t_intent = time.perf_counter()
    collection_name, es_father_index, es_fine_index, dynamic_top_k, is_casual_chat = _apply_intent_to_request(req)
    intent_s = round(time.perf_counter() - _t_intent, 3)
    logger.info(f"[耗时] 意图识别={intent_s}s (casual={is_casual_chat})")
    req.top_k = dynamic_top_k

    # ── 强制固定参数（接口层写死） ──
    req.top_k = 30
    req.enable_sub_queries = False
    req.aggregate_sub_answers = False

    logger.info(f"[FlowAgent] 最终请求参数: query='{req.query[:80]}', top_k={req.top_k}, sources={req.sources or ['vector','es','graph_rag']}, "
                f"es_mode={req.es_mode}, collection={collection_name}, es_father={es_father_index}, es_fine={es_fine_index}, "
                f"graph_workspace={req.graph_workspace}, enable_sub_queries={req.enable_sub_queries}, "
                f"aggregate_sub_answers={req.aggregate_sub_answers}, "
                f"min_rerank_score={req.min_rerank_score}, session={session_id}")

    completed_nodes = []
    total_nodes = len(NODE_WEIGHTS)
    captured_images = []  # 用于存储检索结果中的图片信息
    captured_search_stats = {}  # 用于存储召回统计，在 aggregator 的 status_end 前重新发送
    captured_search_results = []  # 缓存检索结果，用于在答案结束后输出上下文
    _sup_filter = SupTagFilter()  # 流式 <sup> 标签过滤器（正文与引用分离）
    _file_index_to_source: Dict[str, Dict] = {}  # 旧编号 → 来源元数据映射（来自 context_sources）
    _last_sup_file_index: str = ""  # 上一个 sup 事件的新编号（连续同来源去重）
    _consecutive_sup_count: int = 0  # 连续同一来源的计数（超过2次后隐藏）
    result_sink: Dict[str, Any] = {}
    _result_sinks[session_id] = result_sink  # 注册到模块级注册表，供 aggregator 节点通过 session_id 查找

    _renum: Dict[str, int] = {}  # 旧编号 → 新编号（按答案中首次出现顺序分配 1..K）
    _answer_emitted = False      # 是否已发出过 answer 事件（全程未发出时在 END 前补发兜底回答）
    _fallback_answer = ""        # 各节点 on_chain_end 暂存的完整回答文本
    _node_times: Dict[str, float] = {}    # 各节点 wall time（on_chain_start→on_chain_end）
    _node_start: Dict[str, float] = {}    # 各节点开始时间戳
    _t_first_answer: float = 0.0         # LLM 首 token 时刻（首个 answer 事件）
    _t_answer_done: float = 0.0          # 最后一个 answer 事件时刻（输出完成）

    def _ensure_source_map():
        """惰性构建 旧编号 → 来源 映射（generator 写入的 context_sources，单一编号来源）。
        放在 _sup_sse 内部保证所有发射点（generator 流 / aggregator 汇总流 / flush）都能触发。"""
        if _file_index_to_source:
            return
        _ctx_sources = result_sink.get("context_sources") or []
        if not _ctx_sources and captured_search_results:
            from .nodes import _file_first_appearance_map as _fam
            _ctx_sources = _fam(captured_search_results)
            logger.warning("[FlowAgent] sink 无 context_sources，回退全量结果编号（可能与 context 不一致）")
        for _cs in _ctx_sources:
            _file_index_to_source[str(_cs["file_index"])] = {
                "source_file": _cs.get("source_file", ""),
                "file_id": _cs.get("file_id", ""),
                "source_type": _cs.get("source_type", ""),
                "content_preview": _cs.get("content_preview", ""),
                "score": _cs.get("score", 0),
            }

    def _sup_sse(old_num: str):
        """
        sup 事件发射：旧编号→新编号重映射 + 图谱来源过滤 + 连续同源去重。
        返回 SSE 字符串或 None（不发音）；图谱/未知编号不占新编号。
        """
        nonlocal _last_sup_file_index, _consecutive_sup_count, _t_first_answer
        if not _t_first_answer:
            _t_first_answer = time.perf_counter()
        _ensure_source_map()
        src_info = _file_index_to_source.get(old_num, {})
        if not src_info:
            logger.warning(f"[FlowAgent] 引用编号 {old_num} 未匹配到来源，跳过")
            return None
        if src_info.get("source_type") == "graph_rag":
            return None  # 图谱来源不发音、不占新编号
        if old_num not in _renum:
            _renum[old_num] = len(_renum) + 1
        new_num = _renum[old_num]
        content = str(new_num)
        if content == _last_sup_file_index:
            _consecutive_sup_count += 1
            if _consecutive_sup_count > 2:
                return None  # 连续同一来源第 3 次起不再发音
        else:
            _last_sup_file_index = content
            _consecutive_sup_count = 1
        return emit("sup", content=content, file_index=content,
                    src_info=src_info,
                    source_file=src_info.get("source_file", ""),
                    file_id=src_info.get("file_id", ""),
                    content_preview=src_info.get("content_preview", ""),
                    score=src_info.get("score", 0))


    # ── 发送 START 信号 + 工作流执行计划 ──
    yield emit("control", signal="START", progress="0%")
    yield emit("workflow_plan", steps=WORKFLOW_STEPS)

    # ── 初始化工作流 ──
    try:
        graph = FlowAgentGraph(
            query=req.query.strip(),
            session_id=session_id,
            top_k=req.top_k,
            sources=req.sources,
            es_mode=req.es_mode,
            collection_name=collection_name,
            graph_workspace=req.graph_workspace,
            enable_sub_queries=req.enable_sub_queries,
            aggregate_sub_answers=req.aggregate_sub_answers,
            es_father_index=es_father_index,
            es_fine_index=es_fine_index,
            min_rerank_score=req.min_rerank_score,
            history=req.history or "",
            is_casual_chat=is_casual_chat,
            file_id_list=req.file_id_list,
            model_name=req.model_name or "",
        )
    except Exception as e:
        logger.error(f"FlowAgent 初始化失败: {e}", exc_info=True)
        yield emit("error", error_message=f"工作流初始化失败: {str(e)}")
        yield emit("control", signal="END", error_message=str(e))
        return

    # ── 遍历 LangGraph 事件流 ──
    try:
        async for event in graph.stream_run():
            kind = event.get("event", "")
            metadata = event.get("metadata", {})
            node_name = metadata.get("langgraph_node", "")

            # ── 1. 节点开始执行 ──
            if kind == "on_chain_start" and node_name in NODE_START_DESC:
                title = NODE_START_DESC.get(node_name, "正在处理...")
                _node_start[node_name] = time.perf_counter()
                yield emit("status_start", task_id=node_name, title=title)

                # ── retriever 开始：发送各来源检索进度 ──
                if node_name == "retriever":
                    sources = req.sources or ["vector", "es", "graph_rag"]
                    source_labels = {
                        "vector": "🔍 向量检索 (Qdrant)",
                        "es": "🔍 ES 全文检索 (Elasticsearch)",
                        "graph_rag": "🔍 知识图谱 (LightRAG)",
                    }
                    for src in sources:
                        label = source_labels.get(src, f"🔍 {src}")
                        yield emit("search_progress", source=src, status="searching", label=label)

            # ── 2. LLM 流式输出（区分 planner / generator / sub_generator / aggregator_llm 节点的 token 流） ──
            elif kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", {})
                if hasattr(chunk, "content") and chunk.content:
                    if node_name == "planner":
                        # planner 的流式 token → 发送到 status_delta（实时展示分析过程）
                        yield emit("planner_stream", content=chunk.content)
                    elif node_name == "generator":
                        # 分答模式：子答案的流式 token → 发送 sub_answer_delta 事件
                        run_metadata = event.get("metadata", {})
                        sub_q_idx = run_metadata.get("sub_query_index")
                        if sub_q_idx is not None:
                            if isinstance(chunk.content, str) and chunk.content:
                                yield emit("sub_answer_delta",
                                           sub_query_index=sub_q_idx,
                                           content=chunk.content)
                            # 子答案不经过 SupTagFilter，直接发送原始文本
                            continue
                        # 普通模式的 generator 流式 token → 过滤 <sup> 标签，正文与引用分离
                        if isinstance(chunk.content, str) and chunk.content:
                            # 通过 SupTagFilter 分离正文与引用（编号映射在 _sup_sse 内惰性构建）
                            events = _sup_filter.feed(chunk.content)
                            for evt in events:
                                if evt["type"] == "text":
                                    yield emit("answer", content=evt["content"])
                                    _answer_emitted = True
                                    _t_answer_done = time.perf_counter()
                                    if not _t_first_answer:
                                        _t_first_answer = _t_answer_done
                                elif evt["type"] == "sup":
                                    _sse = _sup_sse(evt["content"])
                                    if _sse:
                                        yield _sse
                    elif node_name == "aggregator":
                        # 分答模式：aggregator 汇总阶段的 LLM 流式输出 → 作为最终 answer 事件
                        agg_metadata = event.get("metadata", {})
                        if agg_metadata.get("phase") == "synthesis" and isinstance(chunk.content, str) and chunk.content:
                            events = _sup_filter.feed(chunk.content)
                            for evt in events:
                                if evt["type"] == "text":
                                    yield emit("answer", content=evt["content"])
                                    _answer_emitted = True
                                    _t_answer_done = time.perf_counter()
                                    if not _t_first_answer:
                                        _t_first_answer = _t_answer_done
                                elif evt["type"] == "sup":
                                    _sse = _sup_sse(evt["content"])
                                    if _sse:
                                        yield _sse

            # ── 3. 节点执行完成 ──
            elif kind == "on_chain_end" and node_name in NODE_END_DESC:
                completed_nodes.append(node_name)
                progress = calc_progress(completed_nodes)
                title = NODE_END_DESC.get(node_name, "已完成")
                output = event.get("data", {}).get("output", {})

                # 各节点 wall time
                if node_name in _node_start:
                    _node_times[node_name] = round(time.perf_counter() - _node_start[node_name], 3)
                    logger.info(f"[耗时] 节点 {node_name}={_node_times[node_name]}s")

                # ── planner 完成：发送改写与分析结果 ──
                if node_name == "planner":
                    sub_queries = output.get("sub_queries", [])
                    plan_summary = output.get("plan_summary", "")
                    rewritten_query = output.get("rewritten_query", "")
                    sub_queries_disabled = output.get("sub_queries_disabled", False)

                    if sub_queries_disabled:
                        content = ""
                        if rewritten_query and rewritten_query != req.query:
                            content += f"**问题改写**: {rewritten_query}\n"
                        content += f"⏭️ **子查询已关闭**，直接使用{'改写后' if content else '原始'}问题检索\n"
                    else:
                        content = ""
                        if rewritten_query and rewritten_query != req.query:
                            content += f"**问题改写**: {rewritten_query}\n"
                        content += f"**分析**: {plan_summary}\n"
                        if sub_queries and len(sub_queries) > 1:
                            content += f"**子查询** ({len(sub_queries)} 个):\n"
                            for i, sq in enumerate(sub_queries, 1):
                                content += f"  {i}. {sq}\n"
                        else:
                            content += f"**检索问题**: {sub_queries[0] if sub_queries else req.query}\n"
                    yield emit("status_delta", task_id=node_name, content=content)
                    logger.info(f"[FlowAgent] planner 完成: 改写='{rewritten_query}', {plan_summary}, 子查询={sub_queries}, disabled={sub_queries_disabled}")

                # ── retriever 完成：发送各来源检索结果统计 ──
                elif node_name == "retriever":
                    results = output.get("search_results", [])
                    source_stats = output.get("source_stats", {})
                    final_source_stats = output.get("final_source_stats", {})
                    elapsed = output.get("elapsed_seconds", 0)

                    # 提取检索结果中的图片信息
                    captured_images = extract_images_from_results(results)

                    # 缓存检索结果，供 generator 完成后输出上下文
                    captured_search_results = results



                    # 保存召回统计，供 aggregator status_end 前重新发送
                    captured_search_stats = {
                        "total": len(results),
                        "source_stats": source_stats,
                        "final_source_stats": final_source_stats,
                        "elapsed": round(elapsed, 2),
                    }

                    # 发送检索完成统计（召回数 + 最终分布 + 耗时）
                    yield emit("search_stats",
                               total=len(results),
                               source_stats=source_stats,
                               final_source_stats=final_source_stats,
                               elapsed=round(elapsed, 2))

                    logger.info(f"[FlowAgent] retriever 完成: total={len(results)}, stats={source_stats}, elapsed={elapsed:.1f}s")

                # ── generator 完成：输出 enriched sup + 上下文 ──
                elif node_name == "generator":
                    answer = output.get("answer_stream", "")
                    _fallback_answer = answer or _fallback_answer

                    # ── 冲刷过滤器缓冲区（处理流末尾残留的文本/引用） ──
                    flush_events = _sup_filter.flush()
                    for evt in flush_events:
                        if evt["type"] == "text":
                            yield emit("answer", content=evt["content"])
                            _answer_emitted = True
                            _t_answer_done = time.perf_counter()
                            if not _t_first_answer:
                                _t_first_answer = _t_answer_done
                        elif evt["type"] == "sup":
                            _sse = _sup_sse(evt["content"])
                            if _sse:
                                yield _sse

                    if _sup_filter.citations:
                        logger.info(f"[FlowAgent] 已通过流式 sup 事件发送 {len(_sup_filter.citations)} 条引用（编号: {_sup_filter.citations}）")

                    yield emit("status_delta", task_id=node_name,
                               content=f"回答生成完成，长度: {len(answer)} 字符")

                    # # 从缓存的检索结果重建上下文，通过 context_prompt 事件单独输出
                    # if captured_search_results:
                    #     context = build_context_from_results(captured_search_results, min_rerank_score=req.min_rerank_score)
                    #     if context:
                    #         yield emit("context_prompt", content=context,
                    #                    context_length=len(context))
                    logger.info(f"[FlowAgent] generator 完成: 回答长度={len(answer)}")
                    logger.info(f"[FlowAgent] 完整回答:\n{answer}")

                # ─ aggregator 完成：发送带文件名的 sup 事件 + 来源文件列表 ──
                elif node_name == "aggregator":
                    _fallback_answer = output.get("answer_stream", "") or _fallback_answer

                    # ── 冲刷 aggregator 流式输出的缓冲区（分答汇总模式的最后字符） ──
                    agg_flush_events = _sup_filter.flush()
                    for evt in agg_flush_events:
                        if evt["type"] == "text":
                            yield emit("answer", content=evt["content"])
                        elif evt["type"] == "sup":
                            _sse = _sup_sse(evt["content"])
                            if _sse:
                                yield _sse

                    # 优先从 result_sink 读取（只含被引用文件、按新编号 1..K 排序），回退到 output
                    citations = result_sink.get("citations") or output.get("citations", [])
                    all_sources = result_sink.get("all_sources") or output.get("all_sources", [])
                    if not all_sources and _renum:
                        # 兜底：sink 缺失时按流式重编号映射构造（同样只含被引用文件）
                        for _old, _new in sorted(_renum.items(), key=lambda kv: kv[1]):
                            _info = _file_index_to_source.get(_old, {})
                            if _info:
                                all_sources.append({
                                    "file_index": _new,
                                    "source_file": _info.get("source_file", ""),
                                    "source_type": _info.get("source_type", ""),
                                    "file_id": _info.get("file_id", ""),
                                    "content_preview": _info.get("content_preview", ""),
                                    "score": _info.get("score", 0),
                                })
                    logger.info(f"[FlowAgent] aggregator 数据源: sink={bool(result_sink.get('citations'))}, "
                                f"citations={len(citations)}, sources={len(all_sources)}")

                    # 来源文件列表在回答结束后发送（enriched sup 已在 generator 完成后紧跟正文发送）
                    yield emit("sources", sources=all_sources,
                               total_sources=len(all_sources),
                               citations=[{"number": c.get("number"), "source_file": c.get("source_file", "")} for c in citations])
                    # 发送检索结果中的图片信息
                    if captured_images:
                        yield emit("images", images=captured_images,
                                   total_images=len(captured_images))
                    # 在 status_end 前发送召回统计结果
                    if captured_search_stats:
                        yield emit("recall_summary",
                                   total=captured_search_stats.get("total", 0),
                                   source_stats=captured_search_stats.get("source_stats", {}),
                                   final_source_stats=captured_search_stats.get("final_source_stats", {}),
                                   elapsed=captured_search_stats.get("elapsed", 0))
                    logger.info(f"[FlowAgent] aggregator 完成: 引用={len(citations)}, 来源={len(all_sources)}, 图片={len(captured_images)}")

                yield emit("status_end", task_id=node_name, title=title, progress=progress)

            # ── 4. 捕获节点异常 ──
            elif kind == "on_chain_error":
                error_msg = str(event.get("data", {}).get("error", "未知错误"))
                logger.error(f"FlowAgent 节点执行错误: {error_msg}")
                yield emit("error", error_message=error_msg)

    except Exception as e:
        logger.error(f"FlowAgent 执行异常: {e}", exc_info=True)
        yield emit("error", error_message=f"工作流执行失败: {str(e)}")
        yield emit("control", signal="END", error_message=str(e))
        return

    # ── 兜底：全程未发出任何 answer 事件时，补发节点暂存的完整回答（如检索为空/权限全过滤） ──
    if not _answer_emitted and _fallback_answer:
        logger.info(f"[FlowAgent] 全程无 answer 事件，补发兜底回答: {len(_fallback_answer)} 字符")
        yield emit("answer", content=_fallback_answer)

    # ── 耗时统计汇总 ──
    total_s = round(time.perf_counter() - start_time, 2)
    timing_summary = {
        "total_s": total_s,
        "intent_s": intent_s,
        "nodes": _node_times,
        "llm_first_token_s": round(_t_first_answer - start_time, 2) if _t_first_answer else 0,
        "llm_streaming_s": round(_t_answer_done - _t_first_answer, 2) if _t_first_answer and _t_answer_done else 0,
    }
    # 从 sink 取 planner / retriever 细分
    _sink_timing = result_sink.get("timing", {})
    if _sink_timing:
        timing_summary["detail"] = _sink_timing

    logger.info(f"[耗时统计] 总计={total_s}s | 意图={intent_s}s | "
                f"节点={_node_times} | "
                f"LLM首token={timing_summary['llm_first_token_s']}s | "
                f"LLM流式输出={timing_summary['llm_streaming_s']}s")
    if _sink_timing:
        logger.info(f"[耗时统计-细分] {_sink_timing}")

    # 发 timing 事件（前端/抓包可拿到完整耗时数据）
    yield emit("timing", **timing_summary)

    # ── 发送 END 信号 ──
    duration = time.perf_counter() - start_time
    from datetime import datetime
    yield emit("control", signal="END",
               progress="100%",
               content=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    # 清理注册表
    _result_sinks.pop(session_id, None)
    logger.info(f"FlowAgent 执行完成: session={session_id}, 耗时 {duration:.2f}s")


# ─── 路由接口 ──────────────────────────────────────────────────────────────────

# ─── 裸检索接口（不重排不生成，直接返回分块） ─────────────────────────────────────

class RawSearchRequest(BaseModel):
    """裸检索请求体"""
    query: str = Field(..., description="搜索文本", min_length=1, max_length=2000)
    kb_name: str = Field("", description="ES 索引名或 Qdrant collection 名（不传则使用默认配置；传 father 索引名自动推导 fine，反之亦然）")
    source: str = Field("es", description="检索来源: es / qdrant（默认 es）")
    top_k: int = Field(10, description="返回分块数量", ge=1, le=100)
    es_mode: str = Field("both", description="ES 检索模式: both / father / fine（默认 both）")


@router.get("/models", summary="获取可用的 LLM 模型列表")
async def list_models():
    """
    返回当前支持的 LLM 模型列表（含默认标记和部署地址）。
    前端可用此接口做模型下拉选择。
    """
    from .nodes import MODEL_REGISTRY
    from config.service_config import LLM_MODEL_NAME

    models = []
    for name, cfg in MODEL_REGISTRY.items():
        models.append({
            "model_name": name,
            "base_url": cfg["base_url"],
            "is_default": name == LLM_MODEL_NAME,
        })
    # 确保默认模型排第一
    models.sort(key=lambda m: not m["is_default"])
    return {
        "code": 200,
        "data": {
            "models": models,
            "default": LLM_MODEL_NAME,
            "total": len(models),
        },
    }


@router.post("/raw-search", summary="裸检索（不重排不生成，直接返回匹配分块）")
async def raw_search(req: RawSearchRequest):
    """
    **裸检索接口**

    只做检索（BM25 + kNN 混合），不重排、不生成、不意图识别、不改写。
    直接返回匹配的分块（content + 文件名 + 分数）。

    **source=es**（默认）：
    - kb_name 传完整 ES 索引名（如 `all_father_chunk_hybrid_4`），自动推导对应的 fine/father 索引
    - es_mode 可选 both / father / fine
    - 返回父块（含完整 content_text）

    **source=qdrant**：
    - kb_name 传 Qdrant collection 名（如 `all_semantic_chunks_4`）
    - 多命名向量 RRF 融合检索

    **返回格式**（一次性 JSON，非流式）：
    ```json
    {
        "code": 200,
        "data": {
            "results": [
                {"content": "...", "source_file": "xxx.pdf", "score": 0.85}
            ],
            "total": 10,
            "elapsed_seconds": 0.52
        }
    }
    ```
    """
    import time as _time
    t0 = _time.perf_counter()

    try:
        results = []

        if req.source == "qdrant":
            from rag.search.vector_search_service import search as vector_search
            result = vector_search(
                query=req.query,
                collection_name=req.kb_name or None,
                strategy="fusion",
                use_llm=False,
                top_k=req.top_k,
                kw_method="combine",
            )
            if result.get("code") != 200:
                return {"code": result.get("code", 500), "message": result.get("error", "向量检索失败")}
            for r in result.get("data", {}).get("results", []):
                results.append({
                    "content": (r.get("content") or r.get("text") or "")[:500],
                    "source_file": r.get("source_file", ""),
                    "score": round(r.get("score", 0), 4),
                })

        else:
            # ES：自动推导 father/fine 索引名
            father_idx = req.kb_name
            fine_idx = req.kb_name
            if "father" in req.kb_name:
                fine_idx = req.kb_name.replace("father", "fine")
            elif "fine" in req.kb_name:
                father_idx = req.kb_name.replace("fine", "father")

            from rag.es.es_search_service import search as es_search
            # 根据 top_k 自动选档位（确保召回量 ≥ top_k）
            if req.top_k <= 30:
                profile = "small"
            elif req.top_k <= 50:
                profile = "medium"
            elif req.top_k <= 100:
                profile = "large"
            else:
                profile = "xlarge"
            result = es_search(
                query=req.query,
                mode=req.es_mode,
                top_k=req.top_k,
                context_profile=profile,
                use_rerank=False,
                skip_select=True,
                father_index=father_idx,
                fine_index=fine_idx,
            )
            if result.get("code") != 200:
                return {"code": result.get("code", 500), "message": result.get("error", "ES 检索失败")}
            for r in result.get("data", {}).get("results", []):
                results.append({
                    "content": (r.get("content_text") or r.get("content") or r.get("summary") or "")[:500],
                    "source_file": r.get("doc_name", "") or r.get("source_file", ""),
                    "score": round(r.get("rrf_score") or r.get("agg_score") or r.get("score", 0), 4),
                })

        elapsed = round(_time.perf_counter() - t0, 2)
        return {
            "code": 200,
            "data": {
                "results": results,
                "total": len(results),
                "elapsed_seconds": elapsed,
            },
        }

    except Exception as e:
        logger.error(f"[裸检索] 异常: {e}", exc_info=True)
        return {"code": 500, "message": f"检索失败: {str(e)}"}


@router.post("/chat/stream", summary="FlowAgent 智能问答（SSE 流式 + LangGraph 工作流）")
async def flow_agent_chat_stream(req: FlowAgentRequest):
    """
    **FlowAgent 智能问答流式接口（SSE）**

    通过 LangGraph 编排多步骤问答流程：

    **工作流节点：**
    1. `planner`   → 分析用户问题，生成子查询策略
    2. `retriever` → 并发检索知识库（向量 + ES + 可选图谱）
    3. `generator` → 流式生成带引用标注的回答
    4. `aggregator`→ 提取引用、合成最终报告

    **SSE 事件协议（与 agentflow-dev 保持一致）：**
    - `control`   → 流程控制信号（START / END）
    - `status_start` → 节点开始执行
    - `status_delta` → 节点中间状态更新
    - `status_end`   → 节点执行完成
    - `answer`       → 流式回答文本（增量 token，不含引用标签）
    - `sup`          → 独立引用角标（流式阶段仅含编号，aggregator 后补充文件名等详情）
    - `sources`      → 来源文件列表（回答结束后）
    - `error`        → 错误信息

    **请求示例：**
    ```json
    {
      "query": "合规风控会议的主要内容？",
      "session_id": "session_001",
      "top_k": 10,
      "sources": ["vector", "es"]
    }
    ```
    """
    return StreamingResponse(
        flow_agent_sse_generator(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─── 非流式接口（供测试用） ──────────────────────────────────────────────────────

@router.post("/chat", summary="FlowAgent 智能问答（非流式）")
async def flow_agent_chat(req: FlowAgentRequest):
    """
    FlowAgent 非流式接口 —— 直接运行工作流并返回最终结果。
    """
    from .workflow import FlowAgentGraph

    # 意图识别
    collection_name, es_father_index, es_fine_index, dynamic_top_k, is_casual_chat = _apply_intent_to_request(req)
    req.top_k = dynamic_top_k

    logger.info(f"[FlowAgent 非流式] 最终请求参数: query='{req.query[:80]}', top_k={req.top_k}, sources={req.sources or ['vector','es','graph_rag']}, "
                f"es_mode={req.es_mode}, collection={collection_name}, es_father={es_father_index}, es_fine={es_fine_index}, "
                f"graph_workspace={req.graph_workspace}, enable_sub_queries={req.enable_sub_queries}, "
                f"min_rerank_score={req.min_rerank_score}, session={req.session_id or '__default__'}, is_casual_chat={is_casual_chat}")

    try:
        graph = FlowAgentGraph(
            query=req.query.strip(),
            session_id=req.session_id or "__default__",
            top_k=req.top_k,
            sources=req.sources,
            es_mode=req.es_mode,
            collection_name=collection_name,
            graph_workspace=req.graph_workspace,
            enable_sub_queries=req.enable_sub_queries,
            aggregate_sub_answers=req.aggregate_sub_answers,
            es_father_index=es_father_index,
            es_fine_index=es_fine_index,
            min_rerank_score=req.min_rerank_score,
            history=req.history or "",
            is_casual_chat=is_casual_chat,
            file_id_list=req.file_id_list,
            model_name=req.model_name or "",
        )
        final_state = await graph.async_run()

        # 提取检索结果中的图片
        from .nodes import extract_images_from_results
        search_results = final_state.get("search_results", [])
        images = extract_images_from_results(search_results)

        return {
            "code": 200,
            "message": "ok",
            "data": {
                "answer": final_state.get("answer_stream", ""),
                "answer_clean": final_state.get("answer_clean", ""),
                "context": final_state.get("context", ""),
                "citations": final_state.get("citations", []),
                "sources": final_state.get("all_sources", []),
                "total_sources": len(final_state.get("all_sources", [])),
                "images": images,
                "source_stats": final_state.get("source_stats", {}),
                "final_source_stats": final_state.get("final_source_stats", {}),
                "sub_queries": final_state.get("sub_queries", []),
                "sub_answers": final_state.get("sub_answers", []),
                "plan_summary": final_state.get("plan_summary", ""),
            },
        }

    except Exception as e:
        logger.error(f"FlowAgent 非流式接口异常: {e}", exc_info=True)
        return {
            "code": 500,
            "message": f"执行失败: {str(e)}",
            "data": None,
        }


# ─── 调试接口：完整召回切片 + 提示词 + 答案（落盘） ──────────────────────────────

@router.post("/chat/debug", summary="FlowAgent 调试接口（召回切片 + 完整提示词 + 答案，落盘保存）")
async def flow_agent_chat_debug(req: FlowAgentRequest):
    """
    **FlowAgent 调试接口**

    运行完整工作流，返回并落盘保存以下信息：
    1. 所有召回切片（重排后 + 图谱追加）
    2. 拼接后的完整提示词（system prompt + context）
    3. 最终答案
    4. planner 分析结果（子查询 + 摘要）
    5. 引用来源与统计信息

    文件保存路径：`downloads/debug/{timestamp}_{session_id}.json`
    """
    from .workflow import FlowAgentGraph
    from .nodes import (
        build_context_from_results,
        extract_images_from_results,
        GENERATOR_SYSTEM_PROMPT,
    )
    from datetime import datetime

    # 意图识别
    collection_name, es_father_index, es_fine_index, dynamic_top_k, is_casual_chat = _apply_intent_to_request(req)
    req.top_k = dynamic_top_k

    logger.info(f"[FlowAgent debug] 最终请求参数: query='{req.query[:80]}', top_k={req.top_k}, sources={req.sources or ['vector','es','graph_rag']}, "
                f"es_mode={req.es_mode}, collection={collection_name}, es_father={es_father_index}, es_fine={es_fine_index}, "
                f"graph_workspace={req.graph_workspace}, enable_sub_queries={req.enable_sub_queries}, "
                f"min_rerank_score={req.min_rerank_score}, session={req.session_id or '__default__'}, is_casual_chat={is_casual_chat}")

    try:
        graph = FlowAgentGraph(
            query=req.query.strip(),
            session_id=req.session_id or "__default__",
            top_k=req.top_k,
            sources=req.sources,
            es_mode=req.es_mode,
            collection_name=collection_name,
            graph_workspace=req.graph_workspace,
            enable_sub_queries=req.enable_sub_queries,
            aggregate_sub_answers=req.aggregate_sub_answers,
            es_father_index=es_father_index,
            es_fine_index=es_fine_index,
            min_rerank_score=req.min_rerank_score,
            history=req.history or "",
            is_casual_chat=is_casual_chat,
            file_id_list=req.file_id_list,
            model_name=req.model_name or "",
        )
        final_state = await graph.async_run()

        # ── 提取各阶段数据 ──
        search_results = final_state.get("search_results", [])
        context = final_state.get("context", "")
        answer = final_state.get("answer_stream", "")
        answer_clean = final_state.get("answer_clean", "")  # 不含引用标签的干净答案
        sub_queries = final_state.get("sub_queries", [])
        plan_summary = final_state.get("plan_summary", "")
        citations = final_state.get("citations", [])
        all_sources = final_state.get("all_sources", [])
        source_stats = final_state.get("source_stats", {})
        final_source_stats = final_state.get("final_source_stats", {})
        images = extract_images_from_results(search_results)

        # ── 重建完整提示词（debug 接口不过滤低分，展示全部召回结果） ──
        debug_context = build_context_from_results(search_results, min_rerank_score=0)
        system_prompt = GENERATOR_SYSTEM_PROMPT.format(context=debug_context, history="") if debug_context else ""

        # ── 序列化每条召回切片（保留关键字段） ──
        chunks_detail = []
        for idx, item in enumerate(search_results, 1):
            chunks_detail.append({
                "index": idx,
                "source_type": item.get("source_type", "unknown"),
                "source_file": item.get("source_file", ""),
                "file_id": item.get("file_id", ""),
                "score": round(item.get("score", 0) or 0, 4),
                "rerank_score": round(item.get("rerank_score", 0) or 0, 4),
                "content_length": len(item.get("content", "") or item.get("text", "")),
                "content_preview": item.get("content", "") or item.get("text", ""),
            })

        # ── 组装落盘数据 ──
        debug_data = {
            "meta": {
                "query": req.query,
                "session_id": req.session_id or "__default__",
                "top_k": req.top_k,
                "sources": req.sources or ["vector", "es", "graph_rag"],
                "enable_sub_queries": req.enable_sub_queries,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "planner": {
                "plan_summary": plan_summary,
                "sub_queries": sub_queries,
            },
            "retrieval": {
                "total_chunks": len(search_results),
                "source_stats": source_stats,
                "final_source_stats": final_source_stats,
                "chunks": chunks_detail,
            },
            "prompt": {
                "system_prompt": system_prompt,
                "context_length": len(debug_context),
                "context_length_filtered": len(context),
                "user_query": req.query,
            },
            "answer": answer,
            "answer_clean": answer_clean,
            "citations": citations,
            "all_sources": all_sources,
            "images": images,
        }

        # ── 落盘保存 ──
        debug_dir = os.path.join(_PROJECT_ROOT, "downloads", "debug")
        os.makedirs(debug_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_sid = (req.session_id or "__default__").replace("/", "_").replace("\\", "_")
        filename = f"{ts}_{safe_sid}.json"
        filepath = os.path.join(debug_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(debug_data, f, ensure_ascii=False, indent=2)

        logger.info(f"[debug] 调试文件已保存: {filepath}")

        return {
            "code": 200,
            "message": "ok",
            "data": debug_data,
            "debug_file": filepath,
        }

    except Exception as e:
        logger.error(f"FlowAgent debug 接口异常: {e}", exc_info=True)
        return {
            "code": 500,
            "message": f"执行失败: {str(e)}",
            "data": None,
        }


# ─── 图片文件服务 ─────────────────────────────────────────────────────────────────

@router.get("/image", summary="获取检索结果中的图片文件")
async def get_image(doc_name: str, image_name: str):
    """
    根据文档名和图片文件名获取图片文件。

    **参数：**
    - `doc_name`: 文档名称（ES 中的 doc_name，如 "07 中拓光盈...分析.pdf"）
    - `image_name`: 图片文件名（content_struct 中的 image_source）

    **路径规则：**
    `{IMAGE_BASE_DIR}/{doc_name去后缀}/images/{image_name}`
    """
    from .nodes import IMAGE_BASE_DIR
    from pathlib import Path as PathLib

    # 构建图片路径（image_name 可能是绝对路径或纯文件名，统一提取文件名）
    filename = os.path.basename(image_name)
    stem = PathLib(doc_name).stem if PathLib(doc_name).suffix else doc_name
    image_path = os.path.join(IMAGE_BASE_DIR, stem, "images", filename)
    image_path = os.path.normpath(image_path)

    # 安全检查：防止路径穿越
    allowed_base = os.path.normpath(IMAGE_BASE_DIR)
    if not image_path.startswith(allowed_base):
        raise HTTPException(status_code=403, detail="禁止访问该路径")

    if not os.path.isfile(image_path):
        logger.warning(f"[图片服务] 文件不存在: {image_path}")
        raise HTTPException(status_code=404, detail=f"图片不存在: {image_name}")

    logger.info(f"[图片服务] 返回图片: {image_path}")
    return FileResponse(image_path)
