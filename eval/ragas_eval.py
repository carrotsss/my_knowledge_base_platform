"""
ragas_eval.py - RAGAS 评估模块
================================
使用 RAGAS 框架对 RAG 系统进行多维度评估：

评估指标说明：
  1. Faithfulness (忠实度)
     - 衡量：答案是否忠实于检索到的上下文
     - 需要：question, answer, contexts
     - 意义：检测模型是否"幻觉"了上下文中不存在的信息

  2. Answer Relevancy (答案相关性)
     - 衡量：答案是否切题、直接回答了用户问题
     - 需要：question, answer, contexts
     - 意义：检测答案是否偏离主题或答非所问

  3. Context Precision (上下文精确度)
     - 衡量：检索到的上下文中有多少是真正与问题相关的
     - 需要：question, contexts, ground_truth (可选)
     - 意义：评估检索系统的精确程度，是否引入了无关信息

  4. Context Recall (上下文召回率)
     - 衡量：标准答案中的信息是否都被检索到了
     - 需要：question, ground_truth, contexts, reference_contexts (可选)
     - 意义：评估检索系统是否遗漏了关键信息

  5. Answer Correctness (答案正确性)
     - 衡量：答案与标准答案的语义相似度
     - 需要：question, answer, ground_truth
     - 意义：综合评估答案的语义准确性

  6. Context Relevancy (上下文相关性)
     - 衡量：检索到的上下文与问题的相关程度
     - 需要：question, contexts
     - 意义：评估检索结果的整体相关性

依赖：
  pip install ragas langchain-openai
"""

import os
import json
import math
import logging
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from .eval_config import (
    EVAL_LLM_BASE_URL, EVAL_LLM_MODEL, EVAL_LLM_API_KEY,
    EVAL_EMB_BASE_URL, EVAL_EMB_MODEL,
    RagasEvalConfig, EvalDataset, EvalSample,
    DEFAULT_RAGAS_CONFIG, EVAL_RESULT_DIR,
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


# ─── LLM / Embedding 初始化 ──────────────────────────────────────────────────────

def _create_eval_llm():
    """创建用于评估的 LLM 实例 (裁判模型)
    使用 langchain_openai.ChatOpenAI，配合 LangchainLLMWrapper 用于 ragas evaluate()
    """
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=EVAL_LLM_MODEL,
        openai_api_key=EVAL_LLM_API_KEY,
        openai_api_base=EVAL_LLM_BASE_URL,
        temperature=0.0,       # 评估需要确定性输出
        max_tokens=4096,
        timeout=300.0,
    )


def _create_eval_embeddings():
    """创建用于评估的 Embedding 实例
    使用 langchain_openai.OpenAIEmbeddings，配合 LangchainEmbeddingsWrapper 用于 ragas evaluate()
    """
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=EVAL_EMB_MODEL,
        openai_api_key=EVAL_LLM_API_KEY,
        openai_api_base=EVAL_EMB_BASE_URL,
    )


# ─── RAGAS 指标构建器 ────────────────────────────────────────────────────────────

def _build_ragas_metrics(config: RagasEvalConfig) -> list:
    """
    根据配置构建 RAGAS 评估指标列表

    ragas 0.4.3 有两套指标系统:
    - 旧式 (ragas.metrics): faithfulness 等模块级实例，与 evaluate() 兼容
    - 新式 (ragas.metrics.collections): Faithfulness 等类，用于 @experiment 装饰器

    此处使用旧式指标，因为 evaluate() 只接受 isinstance(Metric) 的对象。
    context_relevancy 在 0.4.3 中已不存在于 ragas.metrics，
    需使用 ragas.metrics._ContextRelevance() 实例化。
    """
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    )
    # context_relevancy 在 ragas 0.4.3 中需手动实例化
    try:
        from ragas.metrics import _ContextRelevance
        context_relevancy_metric = _ContextRelevance()
    except (ImportError, TypeError):
        context_relevancy_metric = None
        logger.warning("_ContextRelevance 不可用，context_relevancy 指标将跳过")

    metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "answer_correctness": answer_correctness,
    }
    if context_relevancy_metric is not None:
        metric_map["context_relevancy"] = context_relevancy_metric
        metric_map["context_relevance"] = context_relevancy_metric

    enabled = config.get_enabled_metrics()
    metrics = []
    for name in enabled:
        if name in metric_map:
            metrics.append(metric_map[name])
        else:
            logger.warning(f"未知的 RAGAS 指标: {name}，跳过")

    return metrics


# ─── 核心评估函数 ────────────────────────────────────────────────────────────────

def evaluate_with_ragas(
    dataset: EvalDataset,
    config: RagasEvalConfig = None,
) -> Dict[str, Any]:
    """
    使用 RAGAS 对 RAG 系统进行全面评估

    评估流程：
    1. 初始化裁判 LLM 和 Embedding 模型
    2. 根据配置选择评估指标
    3. 对每个样本计算各指标得分
    4. 汇总统计：均值、中位数、标准差、各指标分布
    5. 生成评估报告

    Args:
        dataset: 评估数据集 (包含 query, answer, contexts, ground_truth 等)
        config: RAGAS 评估配置 (指标选择、阈值等)

    Returns:
        评估结果字典，包含：
        - overall_scores: 各指标的总体得分 (均值)
        - per_sample_scores: 每个样本的各指标得分
        - summary: 汇总统计信息
        - passed_threshold: 各指标是否通过阈值检查
    """
    if config is None:
        config = DEFAULT_RAGAS_CONFIG

    logger.info(f"开始 RAGAS 评估: {len(dataset)} 条样本, "
                f"指标: {config.get_enabled_metrics()}")

    try:
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from datasets import Dataset
    except ImportError as e:
        logger.error(f"RAGAS 依赖缺失，请执行: pip install ragas datasets")
        raise RuntimeError(f"RAGAS 未安装: {e}")

    # 1. 初始化评估器 (使用 langchain + LangchainWrapper，与 evaluate() 兼容)
    eval_llm = _create_eval_llm()
    eval_emb = _create_eval_embeddings()
    ragas_llm = LangchainLLMWrapper(eval_llm)
    ragas_emb = LangchainEmbeddingsWrapper(eval_emb)

    # 2. 构建指标列表 (使用旧式 ragas.metrics 模块级实例)
    metrics = _build_ragas_metrics(config)
    if not metrics:
        raise ValueError("没有可用的评估指标")

    # 3. 准备数据集
    ragas_samples = dataset.to_ragas_samples()

    # 过滤掉缺少必要字段的样本
    valid_samples = []
    for s in ragas_samples:
        if s.get("user_input") and s.get("response") and s.get("retrieved_contexts"):
            valid_samples.append(s)
        else:
            logger.warning(f"跳过不完整样本: query={s.get('user_input', '')[:30]}...")

    if not valid_samples:
        raise ValueError("没有有效的评估样本")

    # 检测是否有 reference (ground_truth) 列
    has_reference = any(s.get("reference") for s in valid_samples)
    if not has_reference:
        # 过滤掉需要 reference 的指标
        ref_required = {"context_precision", "context_recall", "answer_correctness"}
        original_count = len(metrics)
        metrics = [m for m in metrics if getattr(m, 'name', '') not in ref_required]
        # 旧式 ragas 指标用 _required_columns 检测
        filtered_names = []
        kept_metrics = []
        for m in metrics:
            cols = getattr(m, '_required_columns', []) or []
            if 'reference' in cols and not has_reference:
                name = getattr(m, 'name', str(m))
                logger.warning(f"数据集无 reference 列，跳过需要 ground_truth 的指标: {name}")
                continue
            kept_metrics.append(m)
        if len(kept_metrics) < len(metrics):
            metrics = kept_metrics
        logger.info(f"数据集无 ground_truth，已过滤需要 reference 的指标，"
                    f"保留 {len(metrics)} 个指标")

    # 转换为 HuggingFace Dataset
    hf_dataset = Dataset.from_list(valid_samples)

    logger.info(f"有效样本数: {len(valid_samples)}, 开始评估...")

    # 4. 执行评估 (配置 RunConfig 避免超时)
    from ragas.run_config import RunConfig
    run_config = RunConfig(
        timeout=600,        # 10分钟超时 (默认180s太短)
        max_workers=4,      # 降低并发 (默认16会压垮LLM API)
        max_wait=120,       # 重试等待时间 (默认60s)
        max_retries=2,      # 最大重试次数
    )
    results = evaluate(
        dataset=hf_dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=run_config,
    )

    # 5. 解析结果
    results_df = results.to_pandas()

    # 提取各指标得分
    metric_names = config.get_enabled_metrics()
    overall_scores = {}
    per_sample_scores = []

    for metric_name in metric_names:
        if metric_name in results_df.columns:
            scores = results_df[metric_name].tolist()
            overall_scores[metric_name] = {
                "mean": sum(scores) / len(scores) if scores else 0,
                "median": sorted(scores)[len(scores) // 2] if scores else 0,
                "min": min(scores) if scores else 0,
                "max": max(scores) if scores else 0,
                "std": (sum((x - sum(scores)/len(scores))**2 for x in scores) / len(scores))**0.5 if scores else 0,
            }
            for i, score in enumerate(scores):
                if i >= len(per_sample_scores):
                    per_sample_scores.append({})
                per_sample_scores[i][metric_name] = score

    # 6. 阈值检查
    passed_threshold = {}
    for metric_cfg in config.metrics:
        if metric_cfg.enabled and metric_cfg.name in overall_scores:
            mean_score = overall_scores[metric_cfg.name]["mean"]
            passed_threshold[metric_cfg.name] = {
                "score": mean_score,
                "threshold": metric_cfg.threshold,
                "passed": mean_score >= metric_cfg.threshold,
            }

    # 7. 计算加权综合得分
    weights = config.get_metric_weights()
    weighted_sum = 0
    weight_total = 0
    for name, score_info in overall_scores.items():
        w = weights.get(name, 1.0)
        weighted_sum += score_info["mean"] * w
        weight_total += w

    composite_score = weighted_sum / weight_total if weight_total > 0 else 0

    # 8. 构建报告
    report = {
        "evaluator": "ragas",
        "timestamp": datetime.now().isoformat(),
        "dataset_name": dataset.name,
        "sample_count": len(valid_samples),
        "metrics_used": config.get_enabled_metrics(),
        "composite_score": round(composite_score, 4),
        "overall_scores": {
            k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                for kk, vv in v.items()}
            for k, v in overall_scores.items()
        },
        "per_sample_scores": per_sample_scores,
        "passed_threshold": passed_threshold,
        "all_passed": all(v["passed"] for v in passed_threshold.values()),
        "details": {
            "llm_model": EVAL_LLM_MODEL,
            "emb_model": EVAL_EMB_MODEL,
        },
    }

    logger.info(f"RAGAS 评估完成: 综合得分={composite_score:.4f}, "
                f"全部通过阈值={report['all_passed']}")

    return report


def evaluate_single_sample(
    query: str,
    answer: str,
    contexts: List[str],
    ground_truth: str = "",
    ground_truth_contexts: List[str] = None,
    config: RagasEvalConfig = None,
) -> Dict[str, Any]:
    """
    对单条问答进行 RAGAS 评估 (用于实时评估)

    Args:
        query: 用户问题
        answer: 模型答案
        contexts: 检索到的上下文列表
        ground_truth: 标准答案 (可选)
        ground_truth_contexts: 标准参考上下文 (可选)

    Returns:
        单条评估结果
    """
    sample = EvalSample(
        query=query,
        answer=answer,
        contexts=contexts,
        ground_truth=ground_truth,
        ground_truth_contexts=ground_truth_contexts or [],
    )
    dataset = EvalDataset(name="single_eval", samples=[sample])
    return evaluate_with_ragas(dataset, config)


# ─── 结果持久化 ──────────────────────────────────────────────────────────────────

def save_ragas_report(report: Dict[str, Any], filename: str = None) -> str:
    """保存 RAGAS 评估报告到文件"""
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ragas_report_{ts}.json"

    filepath = EVAL_RESULT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(_sanitize_nan(report), f, ensure_ascii=False, indent=2)

    logger.info(f"RAGAS 报告已保存: {filepath}")
    return str(filepath)


def load_ragas_report(filepath: str) -> Dict[str, Any]:
    """加载 RAGAS 评估报告"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
