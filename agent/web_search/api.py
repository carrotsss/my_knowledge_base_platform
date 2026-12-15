"""
web_search/api.py
=================
网络搜索问答流式接口（博查 Web Search API + LLM）
========================================================
不查知识库：收到查询后调用博查搜索引擎获取网页结果，
基于搜索结果直接生成回答，引用角标对应参考网页链接。

SSE 事件协议（与 flow_agent 保持一致）：
  data: {"type": "control",   "signal": "START"|"END", ...}
  data: {"type": "workflow_plan", "steps": [...]}
  data: {"type": "status_start", "task_id": "...", "title": "..."}
  data: {"type": "status_delta", "task_id": "...", "content": "..."}
  data: {"type": "status_end",   "task_id": "...", "title": "..."}
  data: {"type": "search_progress", "source": "...", "status": "...", "label": "..."}
  data: {"type": "search",       "links": [...]}                  ← 搜索到的网页列表
  data: {"type": "answer",       "content": "..."}                ← 不含引用标签的干净文本
  data: {"type": "sup",          "content": "1", "url": "..."}    ← 引用角标（含网页链接）
  data: {"type": "sources",      "sources": [...]}                ← 被引用的网页列表（含 url）
  data: {"type": "timing",       ...}
  data: {"type": "error",        "error_message": "..."}

流程（3 步）：
  planner      → 多轮改写（history 非空时补全指代省略）
  web_searcher → 调博查 API 获取网页结果（title/url/snippet/summary）
  generator    → 流式生成带 <sup>N</sup> 引用的回答，按首次出现重编号 1..K
"""

import sys
import os
import json
import time
import logging
from typing import Optional, List, Dict, Any

import requests
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agent.flow_agent.api import make_sse_emitter, SupTagFilter
from agent.flow_agent.nodes import (
    get_llm,
    REWRITE_PROMPT,
    _planner_llm_text,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/web-search", tags=["WebSearch 网络搜索问答"])

# 流式问答接口单独一个 router（暂不注册，启用时在 __init__.py 导出并在 main.py 注册）
chat_router = APIRouter(prefix="/api/web-search", tags=["WebSearch 网络搜索问答"])

# ─── 博查 Web Search API 配置 ──────────────────────────────────────────────────

BOCHA_SEARCH_URL = "https://api.bochaai.com/v1/web-search"
BOCHA_API_KEY = "sk-8a1b6283703c4a0c8e14aedd6b7c1f5f"
BOCHA_TIMEOUT = 30  # summary=True 时博查需生成摘要，给足超时

# 每条网页正文的字符预算（summary 优先，snippet 兜底）
_WEB_ENTRY_MAX_CHARS = 4000
# 上下文总字符上限
_WEB_CONTEXT_MAX_CHARS = 30000


# ─── 请求模型 ──────────────────────────────────────────────────────────────────

class WebSearchRequest(BaseModel):
    """网络搜索问答请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    session_id: Optional[str] = Field("__default__", description="会话 ID")
    history: Optional[str] = Field("", description="历史会话记录（非空时先改写再搜索）")
    count: Optional[int] = Field(10, description="搜索结果条数 (1-50)", ge=1, le=50)
    freshness: Optional[str] = Field("noLimit", description="时间范围: noLimit / oneDay / oneWeek / oneMonth / oneYear")
    model_name: Optional[str] = Field("", description="LLM 模型名（不传=用默认配置，见 GET /api/flow-agent/models）")


class RawWebSearchRequest(BaseModel):
    """裸搜索请求体（只调博查，不生成回答）"""
    query: str = Field(..., description="搜索文本", min_length=1, max_length=2000)
    count: Optional[int] = Field(10, description="搜索结果条数 (1-50)", ge=1, le=50)
    freshness: Optional[str] = Field("noLimit", description="时间范围: noLimit / oneDay / oneWeek / oneMonth / oneYear")


# ─── 博查搜索 ──────────────────────────────────────────────────────────────────

def bocha_web_search(query: str, count: int = 10, freshness: str = "noLimit") -> List[Dict[str, Any]]:
    """
    调用博查 Web Search API，返回网页结果列表。

    每条结果：
        title           网页标题
        url             网页链接
        snippet         摘要片段
        content         正文（summary=True 时博查返回的长摘要，snippet 兜底）
        site_name       站点名
        site_icon       站点图标
        date_published  发布时间
    """
    payload = {
        "query": query,
        "summary": True,
        "freshness": freshness,
        "count": count,
    }
    headers = {
        "Authorization": f"Bearer {BOCHA_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(BOCHA_SEARCH_URL, headers=headers, json=payload, timeout=BOCHA_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 200:
        raise RuntimeError(f"博查搜索失败: code={data.get('code')}, msg={data.get('msg')}")

    results = []
    for item in (data.get("data", {}) or {}).get("webPages", {}).get("value", []) or []:
        title = (item.get("name") or "").strip()
        url = (item.get("url") or "").strip()
        if not title or not url:
            continue
        snippet = (item.get("snippet") or "").strip()
        content = (item.get("summary") or snippet).strip()
        results.append({
            "title": title,
            "url": url,
            "snippet": snippet,
            "content": content,
            "site_name": (item.get("siteName") or "").strip(),
            "site_icon": (item.get("siteIcon") or "").strip(),
            "date_published": item.get("datePublished") or "",
        })
    return results


def build_web_context(results: List[Dict[str, Any]]) -> str:
    """
    将网页结果拼接为带编号的上下文字符串。

    头部格式：[参考N：网页标题] | 来源站点 | 发布时间 | URL
    LLM 在回答中使用 <sup>N</sup> 引用对应网页。
    """
    parts = []
    total = 0
    for idx, r in enumerate(results, 1):
        content = r.get("content", "") or ""
        if not content:
            continue
        if len(content) > _WEB_ENTRY_MAX_CHARS:
            content = content[:_WEB_ENTRY_MAX_CHARS] + "..."
        header = (f"[参考{idx}：{r['title']}] | 来源: {r.get('site_name') or '未知站点'}"
                  f" | 发布时间: {r.get('date_published') or '未知'} | URL: {r['url']}")
        entry = f"{header}\n{content}\n"
        if total + len(entry) > _WEB_CONTEXT_MAX_CHARS:
            logger.info(f"[WebSearch] 上下文达到上限，截断于第 {idx} 条")
            break
        parts.append(entry)
        total += len(entry)
    return "\n".join(parts)


# ─── 生成器 System Prompt ──────────────────────────────────────────────────────

WEB_SEARCH_SYSTEM_PROMPT = """# 联网搜索问答助手

## 1. 角色与任务

你是联网搜索问答助手。你的任务是基于网页搜索结果，准确、直接、简洁地回答用户问题，并在关键事实后标注来源网页。

搜索结果只是回答问题的依据，不是必须全部展示的内容。以用户问题为中心，从搜索结果中筛选真正有用的信息作答。

## 2. 核心原则

- **结论先行**：优先直接回答用户最想知道的内容，再补充必要说明；简单问题直接回答，不要先介绍背景。
- **准确优先**：搜索结果明确记载的内容才能作为确定事实输出；不得编造搜索结果中不存在的信息。
- **适度回答**：简单事实问题 3~5 句话；汇总、对比类问题根据实际需要展开，不要默认长篇报告式回答。
- **信息时效**：搜索结果带有发布时间，涉及数据、价格、政策等内容时注意时效性，必要时注明数据的时间点。
- **来源互补**：多条搜索结果信息一致时合并陈述；互相矛盾时以更权威、更新的来源为准，并可提示差异。
- **无相关结果**：搜索结果与问题无关时，明确说明"未搜索到直接相关的内容"，基于常识简要回答并注明未经搜索结果证实，不要虚构引用。

## 3. 引用规则（必须严格遵守）

- 引用紧跟对应事实或结论，使用 <sup>N</sup> 格式，N 为搜索结果头部的参考编号。
- 多个引用必须逐个标注：<sup>3</sup><sup>4</sup><sup>5</sup>，禁止使用范围写法如 <sup>3-5</sup> 或 <sup>3,4,5</sup>。
- 引用示例：

> 浙商中拓是浙江交通投资集团控股的大宗商品流通企业，1999 年 4 月成立。<sup>1</sup><sup>3</sup>

- 转述某网页原文的关键事实必须标注来源；不得虚构引用编号（只能引用参考列表中存在的编号）。

---

## 搜索结果

{context}

{history}"""


# ─── 工作流展示 ────────────────────────────────────────────────────────────────

WORKFLOW_STEPS = [
    {"id": "planner",      "label": "理解问题",   "icon": "🧠"},
    {"id": "web_searcher", "label": "网络搜索",   "icon": "🌐"},
    {"id": "generator",    "label": "生成回答",   "icon": "✍️"},
]

NODE_START_DESC = {
    "planner": "🧠 正在理解用户问题...",
    "web_searcher": "🌐 正在搜索互联网...",
    "generator": "✍️ 正在生成回答...",
}

NODE_END_DESC = {
    "planner": "✅ 问题理解完成",
    "web_searcher": "✅ 网络搜索完成",
    "generator": "✅ 回答生成完成",
}

NODE_WEIGHTS = {"planner": 10, "web_searcher": 30, "generator": 60}


def calc_progress(completed_nodes: list) -> str:
    total = sum(NODE_WEIGHTS.values())
    done = sum(NODE_WEIGHTS.get(n, 0) for n in completed_nodes)
    return f"{min(int(done / total * 100), 100)}%"


# ─── SSE 流式生成器（核心） ─────────────────────────────────────────────────────

async def web_search_sse_generator(req: WebSearchRequest):
    """
    网络搜索问答 SSE 生成器：
    planner（多轮改写）→ web_searcher（博查搜索）→ generator（流式生成 + 引用）
    """
    session_id = req.session_id or "__default__"
    emit = make_sse_emitter(session_id)
    start_time = time.perf_counter()

    query = req.query.strip()
    history = req.history or ""

    completed_nodes = []
    _sup_filter = SupTagFilter()
    _index_to_source: Dict[int, Dict[str, Any]] = {}  # 参考编号 → 网页来源
    _renum: Dict[str, int] = {}   # 旧编号 → 新编号（按答案中首次出现顺序 1..K）
    _last_sup_num = ""            # 上一个 sup 新编号（连续同源去重）
    _consecutive_sup_count = 0
    _t_first_answer = 0.0
    _t_answer_done = 0.0
    _answer_emitted = False
    _node_times: Dict[str, float] = {}
    node_start_t = 0.0

    def _sup_sse(old_num: str):
        """sup 事件发射：旧编号→新编号重映射 + 连续同源去重，未知编号跳过"""
        nonlocal _last_sup_num, _consecutive_sup_count
        src_info = _index_to_source.get(int(old_num) if str(old_num).isdigit() else -1)
        if not src_info:
            logger.warning(f"[WebSearch] 引用编号 {old_num} 未匹配到来源，跳过")
            return None
        if old_num not in _renum:
            _renum[old_num] = len(_renum) + 1
        content = str(_renum[old_num])
        if content == _last_sup_num:
            _consecutive_sup_count += 1
            if _consecutive_sup_count > 2:
                return None  # 连续同一来源第 3 次起不再发音
        else:
            _last_sup_num = content
            _consecutive_sup_count = 1
        return emit("sup", content=content, file_index=content,
                    src_info=src_info,
                    source_file=src_info["source_file"],
                    url=src_info["url"],
                    site_name=src_info.get("site_name", ""),
                    file_id="",
                    content_preview=src_info.get("snippet", ""),
                    score=0)

    yield emit("control", signal="START", progress="0%")
    yield emit("workflow_plan", steps=WORKFLOW_STEPS)

    # ── 节点 1: planner（多轮改写，history 非空时） ──
    rewritten_query = query
    node_start_t = time.perf_counter()
    yield emit("status_start", task_id="planner", title=NODE_START_DESC["planner"])
    try:
        if history.strip():
            prompt = REWRITE_PROMPT.format(history=history[:3000], query=query)
            rewritten_query = (await _planner_llm_text(prompt, req.model_name or "")) or query
            content = (f"**问题改写**: {rewritten_query}\n" if rewritten_query != query
                       else "问题完整独立，无需改写\n")
        else:
            content = "无历史对话，直接使用原始问题\n"
        yield emit("status_delta", task_id="planner", content=content)
    except Exception as e:
        logger.warning(f"[WebSearch] 改写失败，使用原始问题: {e}")
        rewritten_query = query
        yield emit("status_delta", task_id="planner", content="问题改写失败，使用原始问题\n")
    _node_times["planner"] = round(time.perf_counter() - node_start_t, 3)
    completed_nodes.append("planner")
    yield emit("status_end", task_id="planner", title=NODE_END_DESC["planner"],
               progress=calc_progress(completed_nodes))
    logger.info(f"[WebSearch] planner 完成: 改写='{rewritten_query}', 耗时={_node_times['planner']}s")

    # ── 节点 2: web_searcher（博查搜索） ──
    node_start_t = time.perf_counter()
    yield emit("status_start", task_id="web_searcher", title=NODE_START_DESC["web_searcher"])
    yield emit("search_progress", source="web", status="searching", label="🌐 博查网络搜索")

    try:
        search_results = bocha_web_search(rewritten_query, count=req.count, freshness=req.freshness)
    except Exception as e:
        logger.error(f"[WebSearch] 博查搜索失败: {e}", exc_info=True)
        yield emit("error", error_message=f"网络搜索失败: {str(e)}")
        yield emit("control", signal="END", error_message=str(e))
        return

    # search 事件：搜索到的网页列表（前端可展示"参考链接"）
    links = [{
        "title": r["title"],
        "url": r["url"],
        "snippet": r["snippet"],
        "site_name": r["site_name"],
        "date_published": r["date_published"],
    } for r in search_results]
    yield emit("search", links=links)

    _node_times["web_searcher"] = round(time.perf_counter() - node_start_t, 3)
    completed_nodes.append("web_searcher")
    yield emit("search_stats", total=len(search_results), elapsed=_node_times["web_searcher"])
    yield emit("status_delta", task_id="web_searcher",
               content=f"搜索完成，获得 {len(search_results)} 条网页结果")
    yield emit("status_end", task_id="web_searcher", title=NODE_END_DESC["web_searcher"],
               progress=calc_progress(completed_nodes))
    logger.info(f"[WebSearch] web_searcher 完成: {len(search_results)} 条结果, "
                f"耗时={_node_times['web_searcher']}s")

    # 搜索结果为空：不调 LLM，直接兜底回答
    if not search_results:
        yield emit("answer", content=f"未搜索到与「{query}」相关的网页内容，请尝试更换关键词后重试。")
        yield emit("sources", sources=[], total_sources=0, citations=[])
        yield emit("timing", total_s=round(time.perf_counter() - start_time, 2),
                   nodes=_node_times)
        yield emit("control", signal="END", progress="100%")
        return

    # ── 节点 3: generator（流式生成 + 引用） ──
    node_start_t = time.perf_counter()
    yield emit("status_start", task_id="generator", title=NODE_START_DESC["generator"])

    # 构建编号映射（与 context 头部 [参考N] 一致）
    for idx, r in enumerate(search_results, 1):
        _index_to_source[idx] = {
            "source_file": r["title"],
            "url": r["url"],
            "site_name": r["site_name"],
            "snippet": r["snippet"],
            "date_published": r["date_published"],
            "source_type": "web",
        }

    context = build_web_context(search_results)
    if not context:
        logger.warning("[WebSearch] 所有搜索结果均无正文，跳过生成")
        yield emit("answer", content=f"搜索到的网页均无有效内容，无法回答「{query}」。")
        yield emit("sources", sources=[], total_sources=0, citations=[])
        yield emit("control", signal="END", progress="100%")
        return

    history_text = f"历史会话记录：{history[:3000]}\n\n---\n\n" if history.strip() else ""
    system_msg = WEB_SEARCH_SYSTEM_PROMPT.format(context=context, history=history_text)
    logger.info(f"[WebSearch] 开始生成回答，上下文长度: {len(context)}")

    try:
        _llm = get_llm(req.model_name or "")
        from langchain_core.messages import HumanMessage
        async for chunk in _llm.astream(
                [HumanMessage(content=system_msg), HumanMessage(content=query)],
                config={"metadata": {"node": "web_generator"}},
        ):
            token = getattr(chunk, "content", "")
            if not (isinstance(token, str) and token):
                continue
            for evt in _sup_filter.feed(token):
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
    except Exception as e:
        logger.error(f"[WebSearch] 生成失败: {e}", exc_info=True)
        yield emit("error", error_message=f"回答生成失败: {str(e)}")
        yield emit("control", signal="END", error_message=str(e))
        return

    # 冲刷过滤器缓冲区
    for evt in _sup_filter.flush():
        if evt["type"] == "text":
            yield emit("answer", content=evt["content"])
            _answer_emitted = True
        elif evt["type"] == "sup":
            _sse = _sup_sse(evt["content"])
            if _sse:
                yield _sse

    if not _answer_emitted:
        yield emit("answer", content="生成回答为空，请重试。")

    _node_times["generator"] = round(time.perf_counter() - node_start_t, 3)
    completed_nodes.append("generator")
    yield emit("status_end", task_id="generator", title=NODE_END_DESC["generator"],
               progress=calc_progress(completed_nodes))
    logger.info(f"[WebSearch] generator 完成: 引用={_sup_filter.citations}, 耗时={_node_times['generator']}s")

    # ── 收尾：sources（只发被引用的网页，按新编号 1..K）+ timing + END ──
    all_sources = []
    for _old, _new in sorted(_renum.items(), key=lambda kv: kv[1]):
        _info = _index_to_source.get(int(_old), {})
        if _info:
            all_sources.append({
                "file_index": _new,
                "source_file": _info["source_file"],
                "source_type": "web",
                "file_id": "",
                "url": _info["url"],
                "site_name": _info.get("site_name", ""),
                "date_published": _info.get("date_published", ""),
                "content_preview": _info.get("snippet", ""),
                "score": 0,
            })
    citations = [{"number": s["file_index"], "source_file": s["source_file"], "url": s["url"]}
                 for s in all_sources]
    yield emit("sources", sources=all_sources, total_sources=len(all_sources), citations=citations)
    logger.info(f"[WebSearch] 完成: 引用={len(citations)}, 来源={len(all_sources)}")

    total_s = round(time.perf_counter() - start_time, 2)
    yield emit("timing", total_s=total_s, nodes=_node_times,
               llm_first_token_s=round(_t_first_answer - start_time, 2) if _t_first_answer else 0,
               llm_streaming_s=round(_t_answer_done - _t_first_answer, 2) if _t_first_answer and _t_answer_done else 0)
    logger.info(f"[WebSearch] 总耗时={total_s}s, 节点={_node_times}")

    yield emit("control", signal="END", progress="100%")


# ─── 路由接口 ──────────────────────────────────────────────────────────────────

@chat_router.post("/chat/stream", summary="网络搜索问答（博查搜索 + SSE 流式 + 链接引用）")
async def web_search_chat_stream(req: WebSearchRequest):
    """
    **网络搜索问答流式接口（SSE）**

    收到查询后调用博查（BochaAI）搜索引擎获取网页结果，不查知识库，
    直接基于搜索结果生成回答，引用角标对应参考网页链接。

    **流程：**
    1. `planner`      → 多轮改写（history 非空时补全指代省略）
    2. `web_searcher` → 博查网络搜索，返回网页 title/url/snippet/摘要
    3. `generator`    → 流式生成带 `<sup>N</sup>` 引用的回答

    **SSE 事件协议（与 flow-agent 保持一致）：**
    - `control` / `workflow_plan` / `status_start` / `status_delta` / `status_end`
    - `search`  → 网页列表 links（title/url/snippet/site_name）
    - `answer`  → 流式回答文本（不含引用标签）
    - `sup`     → 引用角标（含 url 字段，即参考网页链接）
    - `sources` → 被引用网页列表（含 url，回答结束后）
    - `timing` / `error`

    **请求示例：**
    ```json
    {
      "query": "浙商中拓最新股价",
      "session_id": "session_001",
      "history": "",
      "count": 10,
      "freshness": "noLimit"
    }
    ```
    """
    return StreamingResponse(
        web_search_sse_generator(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ─── 裸搜索接口（只调博查搜索，不生成回答） ─────────────────────────────────────

@router.post("/raw-search", summary="裸网络搜索（不生成回答，直接返回博查网页结果）")
async def web_search_raw(req: RawWebSearchRequest):
    """
    **裸网络搜索接口**

    只调用博查（BochaAI）搜索引擎，不意图识别、不改写、不生成回答，
    直接返回网页结果（一次性 JSON，非流式）。

    **返回格式：**
    ```json
    {
        "code": 200,
        "data": {
            "results": [
                {
                    "title": "网页标题",
                    "url": "https://...",
                    "snippet": "摘要片段",
                    "content": "AI 长摘要（summary=True 时返回，snippet 兜底）",
                    "site_name": "站点名",
                    "site_icon": "站点图标",
                    "date_published": "2024-06-17T10:01:40+08:00"
                }
            ],
            "total": 10,
            "elapsed_seconds": 1.52
        }
    }
    ```
    """
    t0 = time.perf_counter()
    try:
        results = bocha_web_search(req.query.strip(), count=req.count, freshness=req.freshness)
        return {
            "code": 200,
            "data": {
                "results": results,
                "total": len(results),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            },
        }
    except Exception as e:
        logger.error(f"[WebSearch 裸搜索] 异常: {e}", exc_info=True)
        return {"code": 500, "message": f"网络搜索失败: {str(e)}"}
