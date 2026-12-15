"""
eval_runner.py - 统一评估执行器
================================
整合 RAGAS + TruLens 评估流程：
  1. 加载/生成评估数据集
  2. 调用 Agent RAG 管道生成答案
  3. 执行 RAGAS 评估 (6 项指标)
  4. 执行 TruLens 评估 (5 项反馈函数)
  5. 生成综合评估报告

评估数据集格式 (JSON):
  [
    {
      "query": "用户问题",
      "ground_truth": "标准答案 (可选)",
      "ground_truth_contexts": ["参考上下文1", "参考上下文2"] (可选)
    }
  ]

评估流程示意：
  ┌─────────────────────────────────────────────────────────────────────┐
  │                      评估执行器 (EvalRunner)                        │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                     │
  │  1. 加载数据集 ──────────────────────────────────────────────────┐  │
  │     ↓                                                            │  │
  │  2. 批量调用 Agent RAG 管道                                       │  │
  │     query → 检索 → 上下文 → LLM → 答案                            │  │
  │     ↓                                                            │  │
  │  3. 收集中间结果 (query, answer, contexts, ground_truth)           │  │
  │     ↓                                                            │  │
  │  4a. RAGAS 评估 ──────────────────────┐                          │  │
  │      faithfulness                     │                          │  │
  │      answer_relevancy                 │                          │  │
  │      context_precision                │                          │  │
  │      context_recall                   │                          │  │
  │      answer_correctness               │                          │  │
  │      context_relevancy                │                          │  │
  │      ↓                                │                          │  │
  │  4b. TruLens 评估 ──────────────────┤                          │  │
  │      groundedness                   │                          │  │
  │      answer_relevance               │                          │  │
  │      context_relevance              │                          │  │
  │      context_strict_relevance       │                          │  │
  │      groundedness_statements        │                          │  │
  │      ↓                              │                          │  │
  │  5. 综合报告 ◄──────────────────────┘                          │  │
  │     - 各指标得分汇总                                            │  │
  │     - 加权综合评分                                              │  │
  │     - 阈值检查                                                  │  │
  │     - 逐样本详情                                                │  │
  └─────────────────────────────────────────────────────────────────────┘
"""

import os
import sys
import json
import math
import logging
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from .eval_config import (
    EvalDataset, EvalSample,
    RagasEvalConfig, TruLensEvalConfig,
    DEFAULT_RAGAS_CONFIG, DEFAULT_TRULENS_CONFIG,
    EVAL_DATASET_DIR, EVAL_RESULT_DIR,
)

logger = logging.getLogger(__name__)


def _sanitize_nan(obj):
    """递归替换 NaN/Inf 为 None，避免 JSON 序列化失败"""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nan(v) for v in obj]
    return obj


# ─── 数据集管理 ──────────────────────────────────────────────────────────────────

def load_dataset(filepath: str) -> EvalDataset:
    """
    从 JSON 文件加载评估数据集

    支持格式：
    1. 数组格式: [{"query": "...", "ground_truth": "...", ...}, ...]
    2. 对象格式: {"name": "...", "samples": [...]}
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        samples = [
            EvalSample(
                query=item.get("query", ""),
                ground_truth=item.get("ground_truth", ""),
                ground_truth_contexts=item.get("ground_truth_contexts", []),
            )
            for item in data
        ]
        name = Path(filepath).stem
        return EvalDataset(name=name, samples=samples)

    elif isinstance(data, dict):
        samples = [
            EvalSample(
                query=item.get("query", ""),
                ground_truth=item.get("ground_truth", ""),
                ground_truth_contexts=item.get("ground_truth_contexts", []),
            )
            for item in data.get("samples", [])
        ]
        return EvalDataset(
            name=data.get("name", Path(filepath).stem),
            description=data.get("description", ""),
            samples=samples,
        )
    else:
        raise ValueError(f"不支持的数据集格式: {type(data)}")


def save_dataset(dataset: EvalDataset, filename: str = None) -> str:
    """保存评估数据集到 JSON 文件"""
    if filename is None:
        filename = f"{dataset.name}.json"

    filepath = EVAL_DATASET_DIR / filename
    data = {
        "name": dataset.name,
        "description": dataset.description,
        "samples": [
            {
                "query": s.query,
                "ground_truth": s.ground_truth,
                "ground_truth_contexts": s.ground_truth_contexts,
            }
            for s in dataset.samples
        ],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"数据集已保存: {filepath}")
    return str(filepath)


def create_sample_dataset() -> EvalDataset:
    """
    创建示例评估数据集 (用于测试)

    包含 5 个典型的知识库问答测试用例
    """
    samples = [
        EvalSample(
            query="公司的合规管理流程是什么？",
            ground_truth="公司合规管理流程包括：1.合规风险识别与评估 2.合规制度建设 3.合规培训与宣导 4.合规检查与监督 5.违规处理与整改",
            ground_truth_contexts=["合规管理办法规定，公司应建立健全合规管理体系"],
        ),
        EvalSample(
            query="钢铁行业的主要原材料有哪些？",
            ground_truth="钢铁行业主要原材料包括铁矿石、焦炭、废钢等，其中铁矿石是最主要的原料",
            ground_truth_contexts=["钢铁生产工艺中，高炉炼铁需要铁矿石作为主要原料"],
        ),
        EvalSample(
            query="什么是供应链金融？",
            ground_truth="供应链金融是围绕核心企业，对上下游企业提供融资服务的金融模式，包括应收账款融资、存货融资、预付款融资等",
            ground_truth_contexts=["供应链金融通过整合供应链中的资金流、物流和信息流"],
        ),
        EvalSample(
            query="公司年度绩效考核的标准是什么？",
            ground_truth="公司年度绩效考核标准包括：业绩指标完成情况(60%)、工作能力(20%)、工作态度(20%)",
            ground_truth_contexts=["绩效考核管理办法规定了考核维度和权重"],
        ),
        EvalSample(
            query="化工产品价格波动的主要原因有哪些？",
            ground_truth="化工产品价格波动主要受以下因素影响：1.原材料成本变化 2.供需关系变化 3.政策法规调整 4.国际市场影响 5.季节性因素",
            ground_truth_contexts=["化工产品价格受多重因素影响，包括成本推动和需求拉动"],
        ),
    ]
    return EvalDataset(
        name="sample_test",
        description="示例评估数据集 - 用于测试评估流程",
        samples=samples,
    )


# ─── Agent RAG 管道调用 ──────────────────────────────────────────────────────────

def run_agent_rag(
    query: str,
    top_k: int = 10,
    sources: List[str] = None,
    enable_graph_rag: bool = False,
    use_flow_agent: bool = False,
) -> Dict[str, Any]:
    """
    调用 Agent 的 RAG 管道生成答案

    支持两种后端：
    1. 旧版 agent_chat (默认): 线性检索 + LLM
    2. FlowAgent (use_flow_agent=True): LangGraph 工作流 (planner→retriever→generator→aggregator)

    流程：
    1. 检索知识库
    2. 构建上下文
    3. 调用 LLM 生成答案
    4. 返回完整结果 (answer, contexts, source_info)
    """
    if use_flow_agent:
        return _run_flow_agent_rag(query=query, top_k=top_k, sources=sources)

    from agent.agent_chat import (
        call_local_search, build_context_from_results, SYSTEM_PROMPT
    )
    from config.service_config import LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY
    import openai

    if sources is None:
        sources = ["vector", "es"]

    # 1. 检索
    search_result = call_local_search(
        query=query,
        top_k=top_k,
        sources=sources,
        enable_graph_rag=enable_graph_rag,
    )

    data = search_result.get("data")
    if not data:
        return {
            "answer": "",
            "contexts": [],
            "error": search_result.get("error", "检索失败"),
        }

    results = data.get("results", [])

    # 2. 提取上下文文本列表
    contexts = []
    for item in results:
        content = item.get("content", "") or item.get("text", "")
        if content:
            contexts.append(content)

    # 3. 构建 Prompt 并调用 LLM
    context_str = build_context_from_results(results)
    system_msg = SYSTEM_PROMPT.format(context=context_str) if context_str else \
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
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        answer = response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        answer = ""

    return {
        "answer": answer,
        "contexts": contexts,
        "source_info": results,
    }


def _run_flow_agent_rag(
    query: str,
    top_k: int = 20,
    sources: List[str] = None,
) -> Dict[str, Any]:
    """
    调用 FlowAgent LangGraph 工作流生成答案

    直接使用 FlowAgentGraph 内部类（避免 HTTP 开销），
    完整执行 planner → retriever → generator → aggregator → self_eval 流程。
    """
    from agent.flow_agent.workflow import FlowAgentGraph

    if sources is None:
        sources = ["vector", "es", "graph_rag"]

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 如果已有事件循环在运行（例如在 FastAPI 内调用），创建新线程
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                result = pool.submit(
                    asyncio.run,
                    _flow_agent_async_run(query, top_k, sources)
                ).result()
            return result
        else:
            return loop.run_until_complete(
                _flow_agent_async_run(query, top_k, sources)
            )
    except RuntimeError:
        # 没有事件循环，创建新的
        return asyncio.run(_flow_agent_async_run(query, top_k, sources))


async def _flow_agent_async_run(
    query: str,
    top_k: int,
    sources: List[str],
) -> Dict[str, Any]:
    """FlowAgent 异步执行封装"""
    from agent.flow_agent.workflow import FlowAgentGraph

    graph = FlowAgentGraph(
        query=query,
        session_id="eval_runner",
        top_k=top_k,
        sources=sources,
        enable_sub_queries=False,  # 评估时关闭子查询，直接使用原始问题检索
    )
    final_state = await graph.async_run()

    # 提取答案
    answer = final_state.get("answer_stream", "") or final_state.get("answer_clean", "")

    # 提取上下文
    search_results = final_state.get("search_results", [])
    contexts = []
    for item in search_results:
        content = item.get("content", "") or item.get("text", "")
        if content:
            contexts.append(content)

    logger.info(f"[FlowAgent] query='{query[:50]}...', "
                f"answer_len={len(answer)}, contexts={len(contexts)}, "
                f"sources={final_state.get('source_stats', {})}")

    return {
        "answer": answer,
        "contexts": contexts,
        "source_info": search_results,
        "source_stats": final_state.get("source_stats", {}),
        "final_source_stats": final_state.get("final_source_stats", {}),
        "sub_queries": final_state.get("sub_queries", []),
        "plan_summary": final_state.get("plan_summary", ""),
        "citations": final_state.get("citations", []),
        "all_sources": final_state.get("all_sources", []),
    }


# ─── 批量生成答案 ────────────────────────────────────────────────────────────────

def generate_answers_for_dataset(
    dataset: EvalDataset,
    top_k: int = 10,
    sources: List[str] = None,
    use_flow_agent: bool = False,
) -> EvalDataset:
    """
    对数据集中的每个问题调用 Agent RAG 管道生成答案

    支持旧版 agent_chat 和 FlowAgent 两种后端。
    返回填充了 answer 和 contexts 的新数据集。
    """
    enriched_samples = []
    backend = "FlowAgent" if use_flow_agent else "agent_chat"

    for i, sample in enumerate(dataset.samples):
        logger.info(f"[{i+1}/{len(dataset)}] 生成答案 ({backend}): {sample.query[:50]}...")

        try:
            result = run_agent_rag(
                query=sample.query,
                top_k=top_k,
                sources=sources,
                use_flow_agent=use_flow_agent,
            )
            enriched_sample = EvalSample(
                query=sample.query,
                answer=result["answer"],
                ground_truth=sample.ground_truth,
                contexts=result["contexts"],
                ground_truth_contexts=sample.ground_truth_contexts,
            )
        except Exception as e:
            logger.error(f"样本 #{i} 生成失败: {e}")
            enriched_sample = EvalSample(
                query=sample.query,
                answer=f"[生成失败: {str(e)}]",
                ground_truth=sample.ground_truth,
                contexts=[],
                ground_truth_contexts=sample.ground_truth_contexts,
            )

        enriched_samples.append(enriched_sample)

    return EvalDataset(
        name=dataset.name,
        description=dataset.description,
        samples=enriched_samples,
    )


# ─── 综合评估执行器 ──────────────────────────────────────────────────────────────

def run_full_evaluation(
    dataset: EvalDataset,
    ragas_config: RagasEvalConfig = None,
    trulens_config: TruLensEvalConfig = None,
    run_ragas: bool = True,
    run_trulens: bool = True,
    generate_answers: bool = True,
    top_k: int = 10,
    use_flow_agent: bool = False,
) -> Dict[str, Any]:
    """
    执行完整的 RAG 评估流程

    完整评估流程：
    ┌─────────────────────────────────────────────────────────────────────┐
    │ 1. 加载数据集                                                       │
    │    ↓                                                                │
    │ 2. 生成答案 (调用 Agent RAG 管道)                                    │
    │    ↓                                                                │
    │ 3. RAGAS 评估                                                       │
    │    ├── faithfulness (忠实度)                                        │
    │    ├── answer_relevancy (答案相关性)                                 │
    │    ├── context_precision (上下文精确度)                              │
    │    ├── context_recall (上下文召回率)                                 │
    │    ├── answer_correctness (答案正确性)                               │
    │    └── context_relevancy (上下文相关性)                              │
    │    ↓                                                                │
    │ 4. TruLens 评估                                                     │
    │    ├── groundedness (依据度)                                        │
    │    ├── answer_relevance (答案相关性)                                 │
    │    ├── context_relevance (上下文相关性)                              │
    │    ├── context_strict_relevance (严格上下文相关性)                    │
    │    └── groundedness_statements (声明级别依据度)                      │
    │    ↓                                                                │
    │ 5. 综合报告                                                         │
    └─────────────────────────────────────────────────────────────────────┘

    Args:
        dataset: 评估数据集
        ragas_config: RAGAS 配置 (None 使用默认)
        trulens_config: TruLens 配置 (None 使用默认)
        run_ragas: 是否运行 RAGAS 评估
        run_trulens: 是否运行 TruLens 评估
        generate_answers: 是否需要生成答案 (False 表示数据集中已有答案)
        top_k: 检索数量

    Returns:
        综合评估报告
    """
    if ragas_config is None:
        ragas_config = DEFAULT_RAGAS_CONFIG
    if trulens_config is None:
        trulens_config = DEFAULT_TRULENS_CONFIG

    logger.info(f"=" * 60)
    logger.info(f"开始综合评估: {dataset.name}")
    logger.info(f"样本数: {len(dataset)}, RAGAS={run_ragas}, TruLens={run_trulens}")
    logger.info(f"=" * 60)

    # 1. 生成答案 (如果需要)
    backend = "FlowAgent" if use_flow_agent else "agent_chat"
    if generate_answers:
        logger.info(f"阶段 1/3: 调用 {backend} RAG 管道生成答案...")
        dataset = generate_answers_for_dataset(dataset, top_k=top_k, use_flow_agent=use_flow_agent)
    else:
        logger.info("阶段 1/3: 跳过答案生成 (使用数据集中已有答案)")

    # 2. RAGAS 评估
    ragas_report = None
    if run_ragas:
        logger.info("阶段 2/3: 执行 RAGAS 评估...")
        try:
            from .ragas_eval import evaluate_with_ragas, save_ragas_report
            ragas_report = evaluate_with_ragas(dataset, ragas_config)
            save_ragas_report(ragas_report)
        except Exception as e:
            logger.error(f"RAGAS 评估失败: {e}", exc_info=True)
            ragas_report = {"error": str(e)}

    # 3. TruLens 评估
    trulens_report = None
    if run_trulens:
        logger.info("阶段 3/3: 执行 TruLens 评估...")
        try:
            from .trulens_eval import evaluate_with_trulens, save_trulens_report
            trulens_report = evaluate_with_trulens(dataset, trulens_config)
            save_trulens_report(trulens_report)
        except Exception as e:
            logger.error(f"TruLens 评估失败: {e}", exc_info=True)
            trulens_report = {"error": str(e)}

    # 4. 生成综合报告
    composite_report = _build_composite_report(
        dataset_name=dataset.name,
        sample_count=len(dataset),
        ragas_report=ragas_report,
        trulens_report=trulens_report,
        ragas_config=ragas_config,
    )

    # 保存综合报告 (NaN 替换为 None 避免 JSON 序列化失败)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = EVAL_RESULT_DIR / f"composite_report_{ts}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_nan(composite_report), f, ensure_ascii=False, indent=2)

    logger.info(f"综合评估完成! 报告已保存: {report_path}")
    logger.info(f"综合得分: RAGAS={composite_report.get('ragas_composite_score', 'N/A')}, "
                f"TruLens={composite_report.get('trulens_composite_score', 'N/A')}")

    return composite_report


def _build_composite_report(
    dataset_name: str,
    sample_count: int,
    ragas_report: Dict[str, Any],
    trulens_report: Dict[str, Any],
    ragas_config: RagasEvalConfig = None,
) -> Dict[str, Any]:
    """
    构建 RAGAS + TruLens 综合评估报告

    综合报告包含：
    - 两个框架的独立评估结果
    - 加权综合评分
    - 各维度对比分析
    - 阈值通过情况
    """
    report = {
        "evaluator": "composite (RAGAS + TruLens)",
        "timestamp": datetime.now().isoformat(),
        "dataset_name": dataset_name,
        "sample_count": sample_count,
    }

    # RAGAS 部分
    if ragas_report and "error" not in ragas_report:
        report["ragas_composite_score"] = ragas_report.get("composite_score", 0)
        report["ragas_overall_scores"] = ragas_report.get("overall_scores", {})
        report["ragas_passed_threshold"] = ragas_report.get("passed_threshold", {})
        report["ragas_all_passed"] = ragas_report.get("all_passed", False)
        report["ragas_per_sample"] = ragas_report.get("per_sample_scores", [])
    else:
        report["ragas_composite_score"] = None
        report["ragas_error"] = ragas_report.get("error", "未执行") if ragas_report else "未执行"

    # TruLens 部分
    if trulens_report and "error" not in trulens_report:
        report["trulens_composite_score"] = trulens_report.get("composite_score", 0)
        report["trulens_overall_scores"] = trulens_report.get("overall_scores", {})
        report["trulens_per_sample"] = trulens_report.get("per_sample_results", [])
    else:
        report["trulens_composite_score"] = None
        report["trulens_error"] = trulens_report.get("error", "未执行") if trulens_report else "未执行"

    # 综合评分 (两个框架的加权平均)
    ragas_score = report.get("ragas_composite_score")
    trulens_score = report.get("trulens_composite_score")

    if ragas_score is not None and trulens_score is not None:
        # RAGAS 权重 0.55, TruLens 权重 0.45
        # RAGAS 更侧重数值精度，TruLens 更侧重可解释性
        final_score = ragas_score * 0.55 + trulens_score * 0.45
        report["final_composite_score"] = round(final_score, 4)
    elif ragas_score is not None:
        report["final_composite_score"] = ragas_score
    elif trulens_score is not None:
        report["final_composite_score"] = trulens_score
    else:
        report["final_composite_score"] = None

    # 评估维度对比
    dimension_comparison = {}
    if ragas_report and "error" not in ragas_report:
        for metric, scores in ragas_report.get("overall_scores", {}).items():
            dimension_comparison[metric] = {
                "ragas_score": scores.get("mean", 0),
                "trulens_score": None,
            }

    if trulens_report and "error" not in trulens_report:
        for fn_name, scores in trulens_report.get("overall_scores", {}).items():
            # 找到对应的 RAGAS 指标
            mapping = {
                "groundedness": "faithfulness",
                "answer_relevance": "answer_relevancy",
                "context_relevance": "context_relevancy",
            }
            ragas_key = mapping.get(fn_name, fn_name)
            if ragas_key in dimension_comparison:
                dimension_comparison[ragas_key]["trulens_score"] = scores.get("mean", 0)
            else:
                dimension_comparison[fn_name] = {
                    "ragas_score": None,
                    "trulens_score": scores.get("mean", 0),
                }

    report["dimension_comparison"] = dimension_comparison

    return report


# ─── 便捷函数 ────────────────────────────────────────────────────────────────────

def quick_evaluate(
    queries: List[str],
    ground_truths: List[str] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    快速评估：只需提供问题列表，自动完成全流程

    Args:
        queries: 问题列表
        ground_truths: 标准答案列表 (可选)
        top_k: 检索数量

    Returns:
        综合评估报告
    """
    samples = []
    for i, q in enumerate(queries):
        gt = ground_truths[i] if ground_truths and i < len(ground_truths) else ""
        samples.append(EvalSample(query=q, ground_truth=gt))

    dataset = EvalDataset(name="quick_eval", samples=samples)
    return run_full_evaluation(dataset, top_k=top_k)
