"""
agent_chat.py - RAG 智能问答流式接口
=====================================
基于 FastAPI SSE (Server-Sent Events) 实现流式问答：
  1. 用户输入 query
  2. 调用 unified_search_service 检索获取上下文
  3. 将检索结果拼接为 prompt，调用本地 vLLM 大模型流式输出
  4. 回答中标注引用来源 [参考：文档名]，并返回引用文档列表

SSE 事件格式：
  event: search     → 检索完成，返回检索摘要和来源列表
  event: answer     → 流式文本块（含引用标记）
  event: references → 最终引用文档列表
  event: done       → 生成完成
  event: error      → 错误信息
"""

import sys
import os
import json
import logging
import re
from typing import Optional, List, Dict, Any

import openai
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY, MIN_RERANK_SCORE
from agent.intent.intent import detect_law_intent
from config.service_config import apply_intent_suffix

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agent", tags=["智能问答"])


# ─── 请求模型 ──────────────────────────────────────────────────────────────────

class AgentChatRequest(BaseModel):
    """智能问答请求体"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    top_k: Optional[int] = Field(20, description="检索结果数量 (3-30)", ge=3, le=30)
    sources: Optional[List[str]] = Field(
        None,
        description="检索来源: ['vector', 'es', 'graph_rag']，不传则使用 vector+es"
    )
    enable_graph_rag: Optional[bool] = Field(False, description="是否启用知识图谱")
    graph_workspace: Optional[str] = Field("policies", description="知识图谱工作区")
    collection_name: Optional[str] = Field(None, description="Qdrant collection 名称")
    es_mode: Optional[str] = Field("both", description="ES 检索模式: both / father / fine")
    es_father_index: Optional[str] = Field("", description="自定义 ES 父块索引名（不传则使用默认配置）")
    es_fine_index: Optional[str] = Field("", description="自定义 ES 子块索引名（不传则使用默认配置）")


# ─── 系统 Prompt（要求 LLM 标注引用） ─────────────────────────────────────────

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据以下检索到的参考资料来回答用户的问题。

要求：
1. **详细、全面地回答问题**：充分利用参考资料中的信息，尽可能覆盖问题的各个方面
2. 优先基于参考资料中的信息进行回答，不要编造不存在的内容
3. 如果参考资料不足以回答问题，请明确说明哪些部分资料不足
4. **必须在回答中标注引用来源**：使用 [参考：文档名] 格式标注，例如 [参考：费用报销管理办法.pdf]
   - 文档名对应参考资料中 [参考：xxx] 标注的文件名
   - 在引用了某个来源的关键信息后，立即标注对应的 [参考：文档名]
   - 同一来源可以在多处引用，每次都需标注
   - 尽量多标注来源，让读者可以追溯原始资料
5. 使用 Markdown 格式组织回答，适当使用标题、列表、加粗等，使回答结构清晰

---
参考资料：
{context}
---
"""


# ─── 检索函数 ──────────────────────────────────────────────────────────────────

def call_local_search(
    query: str,
    top_k: int = 10,
    sources: List[str] = None,
    enable_graph_rag: bool = False,
    graph_workspace: str = "",
    collection_name: str = None,
    es_mode: str = "both",
    es_father_index: str = "",
    es_fine_index: str = "",
) -> dict:
    """调用 unified_search_service 进行检索"""
    from rag.rerank.unified_search_service import search as svc_search
    import config.service_config as _cfg

    if sources is None:
        sources = ["vector", "es"]

    # 意图识别后配置可能已更新，读取当前配置值作为默认值
    if not collection_name:
        collection_name = _cfg.QDRANT_COLLECTION_NAME
    if not es_father_index:
        es_father_index = _cfg.ES_FATHER_INDEX
    if not es_fine_index:
        es_fine_index = _cfg.ES_FINE_INDEX

    try:
        result = svc_search(
            query=query,
            sources=sources,
            top_k=top_k,
            use_rerank=True,
            strategy="fusion",
            es_mode=es_mode,
            collection_name=collection_name,
            father_index=es_father_index,
            fine_index=es_fine_index,
        )

        # 如果启用知识图谱，追加图谱结果
        if enable_graph_rag and graph_workspace:
            try:
                from rag.graph_rag.graph_rag_client import query_knowledge
                graph_result = query_knowledge(
                    workspace=graph_workspace,
                    query=query,
                )
                entities = graph_result.get("entities", [])
                relationships = graph_result.get("relationships", [])
                data = result.get("data", {})
                results = data.get("results", [])
                for ent in entities:
                    results.append({
                        "content": ent.get("description", ""),
                        "source_type": "graph_rag",
                        "source_file": f"[实体] {ent.get('entity_name', '')}",
                        "score": ent.get("score", 0),
                        "rerank_score": ent.get("score", 0),
                    })
                for rel in relationships:
                    results.append({
                        "content": rel.get("description", ""),
                        "source_type": "graph_rag",
                        "source_file": f"[关系] {rel.get('src_id', '')} -> {rel.get('tgt_id', '')}",
                        "score": rel.get("score", 0),
                        "rerank_score": rel.get("score", 0),
                    })
                data["results"] = results
                data.setdefault("source_stats", {})["graph_rag"] = len(entities) + len(relationships)
            except Exception as e:
                logger.warning(f"知识图谱查询失败: {e}")

        return result

    except Exception as e:
        logger.error(f"本地检索失败: {e}", exc_info=True)
        return {"code": 500, "data": None, "error": str(e)}


def build_context_from_results(results: list, max_chars: int = 15000, min_rerank_score: float = MIN_RERANK_SCORE) -> str:
    """
    将检索结果拼接为带编号的上下文字符串。

    Args:
        results: 检索结果列表
        max_chars: 上下文总字符上限
        min_rerank_score: 最低 rerank 分数阈值，低于此分数的结果不加入提示词（默认取 service_config.MIN_RERANK_SCORE）
    """
    context_parts = []
    total_chars = 0
    skipped_low = 0

    for i, item in enumerate(results, 1):
        content = item.get("content", "") or item.get("text", "")
        source = item.get("source_file", "")
        source_type = item.get("source_type", "unknown")
        score = item.get("rerank_score", 0) or item.get("score", 0)

        if not content:
            continue

        # 低分过滤：rerank_score 低于阈值的结果不加入提示词
        if score < min_rerank_score:
            skipped_low += 1
            logger.info(f"[上下文构建] 第{i}条过滤(rerank_score={score:.4f} < {min_rerank_score}): {source}")
            continue

        # 截取过长内容
        if len(content) > 2000:
            content = content[:2000] + "..."

        header = f"[参考：{source}] ({source_type}) (相关度={score:.4f})"
        entry = f"{header}\n{content}\n"

        if total_chars + len(entry) > max_chars:
            break

        context_parts.append(entry)
        total_chars += len(entry)

    if skipped_low > 0:
        logger.info(f"[上下文构建] 低分过滤完成: {skipped_low} 条被过滤(阈值<{min_rerank_score}), {len(context_parts)} 条加入提示词")

    return "\n".join(context_parts)


def extract_citations(text: str) -> List[str]:
    """从文本中提取所有 [参考：文档名] 引用的文档名"""
    pattern = r'\[参考：([^\]]+)\]'
    matches = re.findall(pattern, text)
    # 去重并排序
    citations = sorted(set(matches))
    return citations


def build_source_list(results: list, citation_names: List[str]) -> List[Dict]:
    """根据引用文档名构建引用文档列表"""
    sources = []
    name_to_result = {}
    for item in results:
        sf = item.get("source_file", "")
        if sf and sf not in name_to_result:
            name_to_result[sf] = item
    for i, name in enumerate(citation_names, 1):
        item = name_to_result.get(name)
        if item:
            sources.append({
                "index": i,
                "source_file": name,
                "source_type": item.get("source_type", ""),
                "file_id": item.get("file_id", ""),
                "content_preview": (item.get("content", "") or item.get("text", ""))[:200],
                "score": round(item.get("rerank_score", 0) or item.get("score", 0), 4),
            })
    return sources


# ─── SSE 事件辅助函数 ──────────────────────────────────────────────────────────

def sse_event(event: str, data: dict) -> str:
    """构造 SSE 事件字符串"""
    json_data = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {json_data}\n\n"


# ─── 流式问答生成器 ────────────────────────────────────────────────────────────

async def chat_stream_generator(req: AgentChatRequest):
    """
    流式问答异步生成器：
    1. 检索知识库
    2. 构建上下文
    3. 流式调用 LLM
    4. 提取引用并返回文档列表
    """
    query = req.query.strip()

    # ── 步骤 0：意图识别 ──────────────────────────────────────────────────
    try:
        is_law, method = detect_law_intent(query)
        apply_intent_suffix(is_law)
        logger.info(f"[意图识别] query='{query[:50]}', is_law={is_law}, method={method}")
    except Exception as e:
        logger.warning(f"[意图识别] 失败，使用默认配置: {e}")

    # ── 步骤 1：检索 ──────────────────────────────────────────────────────
    try:
        search_result = call_local_search(
            query=query,
            top_k=req.top_k,
            sources=req.sources,
            enable_graph_rag=req.enable_graph_rag,
            graph_workspace=req.graph_workspace,
            collection_name=req.collection_name,
            es_mode=req.es_mode,
            es_father_index=req.es_father_index,
            es_fine_index=req.es_fine_index,
        )
    except Exception as e:
        logger.error(f"检索异常: {e}", exc_info=True)
        yield sse_event("error", {"message": f"检索失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    data = search_result.get("data")
    if not data:
        error_msg = search_result.get("error", "检索失败")
        yield sse_event("error", {"message": f"检索失败: {error_msg}"})
        yield sse_event("done", {"status": "error"})
        return

    results = data.get("results", [])
    source_stats = data.get("source_stats", {})
    elapsed = data.get("elapsed_seconds", 0)

    if not results:
        yield sse_event("search", {
            "message": "未检索到相关知识",
            "total": 0,
            "source_stats": source_stats,
        })
        yield sse_event("answer", {
            "content": "抱歉，未在知识库中检索到与您问题相关的内容。请尝试换个方式提问。",
            "done": True,
        })
        yield sse_event("done", {"status": "ok"})
        return

    # ── 步骤 2：构建上下文 ────────────────────────────────────────────────
    search_summary = f"检索到 {len(results)} 条结果"
    if source_stats:
        parts = [f"{k}={v}" for k, v in source_stats.items() if v > 0]
        if parts:
            search_summary += f" ({', '.join(parts)})"
    if elapsed:
        search_summary += f"，耗时 {elapsed:.1f}s"

    # 发送检索结果事件（不含来源列表，来源列表在回答后返回）
    yield sse_event("search", {
        "message": search_summary,
        "total": len(results),
        "source_stats": source_stats,
        "elapsed_seconds": round(elapsed, 2),
    })

    # 构建 LLM 上下文
    context = build_context_from_results(results)

    # ── 步骤 3：流式调用 LLM ──────────────────────────────────────────────
    system_msg = SYSTEM_PROMPT.format(context=context) if context else \
        "你是一个专业的知识库问答助手。请直接回答用户的问题。"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query},
    ]

    full_response = ""
    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        logger.info(f"调用 LLM: model={LLM_MODEL_NAME}, base_url={LLM_BASE_URL}")

        stream = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            stream=True,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_response += content
                yield sse_event("answer", {
                    "content": content,
                    "done": False,
                })

    except Exception as e:
        logger.error(f"LLM 调用失败: {e}", exc_info=True)
        yield sse_event("error", {"message": f"LLM 调用失败: {str(e)}"})
        yield sse_event("done", {"status": "error"})
        return

    # ── 步骤 4：构建来源文件列表，在回答结束后返回 ────────────────────────
    all_sources = []
    for i, item in enumerate(results, 1):
        all_sources.append({
            "index": i,
            "source_file": item.get("source_file", ""),
            "source_type": item.get("source_type", ""),
            "file_id": item.get("file_id", ""),
            "content_preview": (item.get("content", "") or item.get("text", ""))[:200],
            "score": round(item.get("rerank_score", 0) or item.get("score", 0), 4),
        })

    citation_indices = extract_citations(full_response)

    yield sse_event("done", {
        "status": "ok",
        "total_length": len(full_response),
        "sources": all_sources,
        "total_sources": len(all_sources),
        "citations": citation_indices,
    })

    logger.info(f"问答完成: query='{query[:50]}...', "
                f"citations={citation_indices}, response_len={len(full_response)}, sources={len(all_sources)}")


# ─── 路由接口 ──────────────────────────────────────────────────────────────────

@router.post("/chat/stream", summary="智能问答（SSE 流式）")
async def agent_chat_stream(req: AgentChatRequest):
    """
    智能问答流式接口（SSE）

    **流程：**
    1. 接收用户问题
    2. 检索知识库（向量 + ES + 可选知识图谱）
    3. 构建上下文，流式调用大模型生成回答
    4. 回答中标注 [参考：文档名] 引用，最终返回引用文档列表

    **SSE 事件：**
    - `search`: 检索完成，包含来源统计
    - `answer`: 流式文本块（增量，含 [参考：文档名] 引用标记）
    - `done`: 生成完成，包含来源文件列表和引用文档名
    - `error`: 错误信息

    **请求示例：**
    ```json
    {
      "query": "合规风控会议的主要内容？",
      "top_k": 10,
      "enable_graph_rag": false
    }
    ```
    """
    return StreamingResponse(
        chat_stream_generator(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )


# ─── 非流式问答接口（供测试用） ────────────────────────────────────────────────

@router.post("/chat", summary="智能问答（非流式）")
async def agent_chat(req: AgentChatRequest):
    """
    智能问答非流式接口

    一次性返回完整回答和引用文档列表。
    """
    query = req.query.strip()

    # 意图识别
    try:
        is_law, method = detect_law_intent(query)
        apply_intent_suffix(is_law)
        logger.info(f"[意图识别] query='{query[:50]}', is_law={is_law}, method={method}")
    except Exception as e:
        logger.warning(f"[意图识别] 失败，使用默认配置: {e}")

    # 检索
    search_result = call_local_search(
        query=query,
        top_k=req.top_k,
        sources=req.sources,
        enable_graph_rag=req.enable_graph_rag,
        graph_workspace=req.graph_workspace,
        collection_name=req.collection_name,
        es_mode=req.es_mode,
        es_father_index=req.es_father_index,
        es_fine_index=req.es_fine_index,
    )

    data = search_result.get("data")
    if not data:
        return {
            "code": 500,
            "message": f"检索失败: {search_result.get('error', '未知错误')}",
            "data": None,
        }

    results = data.get("results", [])
    source_stats = data.get("source_stats", {})

    if not results:
        return {
            "code": 200,
            "message": "未检索到相关知识",
            "data": {
                "answer": "抱歉，未在知识库中检索到与您问题相关的内容。",
                "references": [],
                "source_stats": source_stats,
            },
        }

    # 构建上下文
    context = build_context_from_results(results)

    # 构建来源文件列表
    all_sources = []
    for i, item in enumerate(results, 1):
        all_sources.append({
            "index": i,
            "source_file": item.get("source_file", ""),
            "source_type": item.get("source_type", ""),
            "file_id": item.get("file_id", ""),
            "content_preview": (item.get("content", "") or item.get("text", ""))[:200],
            "score": round(item.get("rerank_score", 0) or item.get("score", 0), 4),
        })

    # 调用 LLM
    system_msg = SYSTEM_PROMPT.format(context=context) if context else \
        "你是一个专业的知识库问答助手。请直接回答用户的问题。"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": query},
    ]

    try:
        client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        full_text = response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}", exc_info=True)
        return {
            "code": 500,
            "message": f"LLM 调用失败: {str(e)}",
            "data": None,
        }

    citation_indices = extract_citations(full_text)

    return {
        "code": 200,
        "message": "ok",
        "data": {
            "answer": full_text,
            "sources": all_sources,
            "total_sources": len(all_sources),
            "citations": citation_indices,
            "source_stats": source_stats,
        },
    }
