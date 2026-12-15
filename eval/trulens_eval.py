"""
trulens_eval.py - TruLens 评估模块
=====================================
使用 TruLens 框架对 RAG 系统进行评估，侧重于：

评估维度说明：
  1. Groundedness (依据度/接地度)
     - 衡量：答案中的每个声明是否都能在检索到的上下文中找到支撑
     - 方法：先提取答案中的所有声明(Statements)，再逐一检查是否有上下文支持
     - 意义：检测模型是否"编造"了上下文中不存在的信息
     - 与 RAGAS Faithfulness 互补：TruLens 更细粒度（声明级别）

  2. Answer Relevance (答案相关性)
     - 衡量：答案是否直接回答了用户的原始问题
     - 方法：从答案生成潜在问题，评估原始问题与生成问题的相似度
     - 意义：检测答案是否偏题或包含过多无关信息

  3. Context Relevance (上下文相关性)
     - 衡量：检索到的上下文整体是否与问题相关
     - 方法：评估上下文各部分与问题的相关程度
     - 意义：评估检索系统是否引入了噪声信息

  4. Context Strict Relevance (严格上下文相关性)
     - 衡量：上下文中每个句子是否都与问题相关
     - 方法：逐句评估相关性，比 Context Relevance 更严格
     - 意义：检测上下文的"信息密度"

  5. Groundedness Statements (声明级别依据度)
     - 衡量：逐句检查答案中的每个声明
     - 方法：将答案拆分为独立声明 → 逐一验证 → 计算支持比例
     - 意义：提供最细粒度的幻觉检测

TruLens vs RAGAS 对比：
  ┌──────────────────┬─────────────────────────┬──────────────────────────┐
  │ 维度              │ TruLens                  │ RAGAS                    │
  ├──────────────────┼─────────────────────────┼──────────────────────────┤
  │ 评估粒度          │ 声明级别 (Statement)      │ 整体级别                  │
  │ 评估方法          │ LLM-as-Judge            │ LLM 提取 + 语义相似度      │
  │ 依据度            │ groundedness (细粒度)    │ faithfulness (整体)       │
  │ 相关性            │ answer_relevance         │ answer_relevancy          │
  │ 上下文质量         │ context_relevance        │ context_precision/recall  │
  │ 结果可解释性       │ 提供声明级详细理由        │ 提供数值分数               │
  └──────────────────┴─────────────────────────┴──────────────────────────┘

依赖：
  pip install trulens trulens-providers-openai
"""

import os
import json
import math
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

from .eval_config import (
    EVAL_LLM_BASE_URL, EVAL_LLM_MODEL, EVAL_LLM_API_KEY,
    TruLensEvalConfig, EvalDataset, EvalSample,
    DEFAULT_TRULENS_CONFIG, EVAL_RESULT_DIR,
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


# ─── OpenAI 兼容 Provider 初始化 ──────────────────────────────────────────────────

def _create_trulens_provider():
    """
    创建 TruLens 的 OpenAI 兼容 Provider

    TruLens 使用 Provider 封装 LLM 调用，支持：
    - OpenAI (兼容接口)
    - HuggingFace
    - Custom (自定义 HTTP 调用)

    我们使用 OpenAI 兼容模式连接本地 vLLM 服务。
    """
    # 应用 langchain.schema 兼容性补丁 (langchain >= 1.0 移除了此模块)
    try:
        from .trulens_compat_patch import apply_trulens_patch
        apply_trulens_patch()
    except ImportError:
        pass

    try:
        # trulens >= 1.0 的导入方式
        from trulens.providers.openai import OpenAI as TruOpenAI
    except (ImportError, ModuleNotFoundError) as e:
        # 可能是 langchain.schema 兼容性问题，尝试补丁后重试
        if 'langchain.schema' in str(e):
            logger.warning("trulens 导入因 langchain.schema 缺失失败，尝试兼容性补丁...")
            try:
                from .trulens_compat_patch import patch_langchain_schema
                patch_langchain_schema()
                from trulens.providers.openai import OpenAI as TruOpenAI
            except Exception as e2:
                raise RuntimeError(
                    f"TruLens 兼容性补丁失败: {e2}。"
                    f"请安装兼容的 langchain 版本: pip install 'langchain<1.0'"
                )
        else:
            try:
                # trulens-providers-openai 独立包
                from trulens_providers_openai import OpenAI as TruOpenAI
            except ImportError:
                raise RuntimeError(
                    "TruLens 未安装，请执行: pip install trulens trulens-providers-openai"
                )

    # 设置环境变量让 TruLens 的 OpenAI Provider 连接本地服务
    os.environ["OPENAI_API_KEY"] = EVAL_LLM_API_KEY
    os.environ["OPENAI_BASE_URL"] = EVAL_LLM_BASE_URL

    provider = TruOpenAI(
        model_engine=EVAL_LLM_MODEL,
    )
    return provider


# ─── 反馈函数构建器 ──────────────────────────────────────────────────────────────

def _build_feedback_functions(config: TruLensEvalConfig) -> Dict[str, Any]:
    """
    根据配置构建 TruLens 反馈函数集合

    TruLens 反馈函数体系：
    ┌────────────────────────────┬───────────────────────────────────────────────┐
    │ 反馈函数                    │ 评估逻辑                                       │
    ├────────────────────────────┼───────────────────────────────────────────────┤
    │ groundedness               │ 提取答案声明 → 逐一检查上下文支持 → 计算支持率   │
    │ answer_relevance           │ 从答案反推问题 → 与原始问题比对 → 语义相似度     │
    │ context_relevance          │ 评估上下文整体与问题的相关程度                    │
    │ context_strict_relevance   │ 逐句评估上下文相关性 (更严格)                    │
    │ groundedness_statements    │ 返回每个声明的详细判断理由                        │
    └────────────────────────────┴───────────────────────────────────────────────┘
    """
    provider = _create_trulens_provider()

    feedbacks = {}
    enabled = config.get_enabled_feedbacks()

    if "groundedness" in enabled:
        # 注意：trulens 当前版本方法名为 groundedness_measure_with_cot_reasons
        fn = getattr(provider, 'groundedness_measure_with_cot_reasons', None) \
            or getattr(provider, 'groundedness_measure', None)
        if fn:
            feedbacks["groundedness"] = {
                "fn": fn,
                "description": "答案依据度：每个声明是否有上下文支持",
            }
        else:
            logger.warning("TruLens provider 无 groundedness 相关方法，跳过")

    if "answer_relevance" in enabled:
        feedbacks["answer_relevance"] = {
            "fn": provider.relevance,
            "description": "答案相关性：答案是否直接回答了问题",
        }

    if "context_relevance" in enabled:
        feedbacks["context_relevance"] = {
            "fn": provider.context_relevance,
            "description": "上下文相关性：检索结果与问题的相关程度",
        }

    if "context_strict_relevance" in enabled:
        # 严格版本：逐句评估 (优先使用 cot_reasons 后缀)
        fn = getattr(provider, 'context_relevance_with_cot_reasons', None) \
            or getattr(provider, 'context_relevance_with_cot', None)
        if fn:
            feedbacks["context_strict_relevance"] = {
                "fn": fn,
                "description": "严格上下文相关性：逐句评估相关性",
            }
        else:
            logger.warning("TruLens provider 无 context_relevance_with_cot 方法，跳过")

    if "groundedness_statements" in enabled:
        fn = getattr(provider, 'groundedness_measure_with_cot_reasons', None) \
            or getattr(provider, 'groundedness_measure_with_cot', None)
        if fn:
            feedbacks["groundedness_statements"] = {
                "fn": fn,
                "description": "声明级别依据度：逐句检查 + 思维链推理",
            }
        else:
            logger.warning("TruLens provider 无 groundedness_statements 相关方法，跳过")

    return feedbacks


# ─── 核心评估函数 ────────────────────────────────────────────────────────────────

def evaluate_with_trulens(
    dataset: EvalDataset,
    config: TruLensEvalConfig = None,
) -> Dict[str, Any]:
    """
    使用 TruLens 对 RAG 系统进行全面评估

    评估流程：
    1. 初始化 TruLens Provider (连接本地 LLM)
    2. 构建反馈函数集合
    3. 对每个样本执行各反馈函数
    4. 汇总统计：均值、分布、声明级别详情
    5. 生成评估报告

    TruLens 的独特优势：
    - 声明级别分析：将答案拆分为独立声明，逐一验证
    - 思维链推理：提供详细的判断理由
    - 可追溯性：每个评分都有对应的解释

    Args:
        dataset: 评估数据集
        config: TruLens 评估配置

    Returns:
        评估结果字典
    """
    if config is None:
        config = DEFAULT_TRULENS_CONFIG

    logger.info(f"开始 TruLens 评估: {len(dataset)} 条样本, "
                f"反馈函数: {config.get_enabled_feedbacks()}")

    # 构建反馈函数
    feedback_fns = _build_feedback_functions(config)
    if not feedback_fns:
        raise ValueError("没有可用的反馈函数")

    # 执行评估
    per_sample_results = []
    all_scores = {name: [] for name in feedback_fns}

    for i, sample in enumerate(dataset.samples):
        if not sample.answer or not sample.contexts:
            logger.warning(f"跳过不完整样本 #{i}: query={sample.query[:30]}...")
            continue

        sample_result = {
            "index": i,
            "query": sample.query,
            "answer_preview": sample.answer[:200],
            "feedback_scores": {},
            "details": {},
        }

        # 对每个反馈函数执行评估
        for fn_name, fn_info in feedback_fns.items():
            try:
                score, detail = _execute_feedback(
                    fn_info["fn"],
                    fn_name,
                    sample,
                )
                sample_result["feedback_scores"][fn_name] = score
                sample_result["details"][fn_name] = detail
                all_scores[fn_name].append(score)
            except Exception as e:
                logger.error(f"反馈函数 {fn_name} 执行失败 (样本#{i}): {e}")
                sample_result["feedback_scores"][fn_name] = None
                sample_result["details"][fn_name] = {"error": str(e)}

        per_sample_results.append(sample_result)

    # 汇总统计
    overall_scores = {}
    for fn_name, scores in all_scores.items():
        valid_scores = [s for s in scores if s is not None]
        if valid_scores:
            overall_scores[fn_name] = {
                "mean": sum(valid_scores) / len(valid_scores),
                "median": sorted(valid_scores)[len(valid_scores) // 2],
                "min": min(valid_scores),
                "max": max(valid_scores),
                "std": (sum((x - sum(valid_scores)/len(valid_scores))**2
                           for x in valid_scores) / len(valid_scores))**0.5,
                "evaluated_count": len(valid_scores),
            }
        else:
            overall_scores[fn_name] = {"mean": 0, "evaluated_count": 0}

    # 计算综合得分 (简单平均)
    valid_means = [v["mean"] for v in overall_scores.values() if v["mean"] > 0]
    composite_score = sum(valid_means) / len(valid_means) if valid_means else 0

    # 构建报告
    report = {
        "evaluator": "trulens",
        "timestamp": datetime.now().isoformat(),
        "dataset_name": dataset.name,
        "sample_count": len(per_sample_results),
        "feedback_functions": list(feedback_fns.keys()),
        "composite_score": round(composite_score, 4),
        "overall_scores": {
            k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                for kk, vv in v.items()}
            for k, v in overall_scores.items()
        },
        "per_sample_results": per_sample_results,
        "details": {
            "provider": "openai_compatible",
            "model": EVAL_LLM_MODEL,
            "base_url": EVAL_LLM_BASE_URL,
        },
    }

    logger.info(f"TruLens 评估完成: 综合得分={composite_score:.4f}")

    return report


def _execute_feedback(
    feedback_fn,
    fn_name: str,
    sample: EvalSample,
) -> tuple:
    """
    执行单个反馈函数

    TruLens 反馈函数的调用模式：
    - groundedness: fn(question, answer, contexts) → score + reasons
    - relevance: fn(question, answer) → score + reason
    - context_relevance: fn(question, contexts) → score + reason

    Returns:
        (score, detail_dict) 元组
    """
    # 将 contexts 列表拼接为单个字符串
    context_text = "\n\n---\n\n".join(sample.contexts)

    try:
        # 根据反馈函数类型选择调用方式
        if "groundedness" in fn_name:
            # Groundedness: 需要 question, answer, contexts
            result = feedback_fn(
                question=sample.query,
                answer=sample.answer,
                context=context_text,
            )
            # 解析结果 (TruLens 可能返回 float 或 dict)
            if isinstance(result, (int, float)):
                score = float(result)
                detail = {"raw_score": score}
            elif isinstance(result, dict):
                score = float(result.get("score", result.get("feedback", 0)))
                detail = result
            else:
                # 尝试从 TruLens 的 FeedbackResult 对象提取
                score = float(getattr(result, "feedback", 0))
                detail = {"raw": str(result)}

        elif "answer_relevance" in fn_name or "relevance" == fn_name:
            # Answer Relevance: 需要 question, answer
            result = feedback_fn(
                question=sample.query,
                answer=sample.answer,
            )
            if isinstance(result, (int, float)):
                score = float(result)
                detail = {"raw_score": score}
            elif isinstance(result, dict):
                score = float(result.get("score", result.get("feedback", 0)))
                detail = result
            else:
                score = float(getattr(result, "feedback", 0))
                detail = {"raw": str(result)}

        elif "context" in fn_name:
            # Context Relevance: 需要 question, contexts
            result = feedback_fn(
                question=sample.query,
                context=context_text,
            )
            if isinstance(result, (int, float)):
                score = float(result)
                detail = {"raw_score": score}
            elif isinstance(result, dict):
                score = float(result.get("score", result.get("feedback", 0)))
                detail = result
            else:
                score = float(getattr(result, "feedback", 0))
                detail = {"raw": str(result)}
        else:
            # 通用调用
            result = feedback_fn(
                question=sample.query,
                answer=sample.answer,
                context=context_text,
            )
            score = float(result) if isinstance(result, (int, float)) else 0
            detail = {"raw": str(result)}

        # 分数归一化到 [0, 1]
        if score > 1.0:
            score = score / 10.0  # 某些 Provider 返回 0-10 分制

        return score, detail

    except Exception as e:
        logger.error(f"反馈函数 {fn_name} 调用异常: {e}")
        raise


# ─── 声明级别分析 ────────────────────────────────────────────────────────────────

def analyze_groundedness_detail(
    answer: str,
    contexts: List[str],
    query: str = "",
) -> Dict[str, Any]:
    """
    对单个答案进行详细的声明级别依据度分析

    这是 TruLens 的核心优势功能：
    1. 将答案拆分为独立声明 (Statements)
    2. 对每个声明，检查是否有上下文支持
    3. 返回每个声明的判断结果和理由

    Args:
        answer: 模型答案
        contexts: 检索到的上下文列表
        query: 原始问题 (可选，用于上下文)

    Returns:
        声明级别分析报告
    """
    try:
        from trulens.feedback.groundedness import Groundedness
    except ImportError:
        logger.warning("trulens.feedback.groundedness 不可用，使用简化版本")
        return _simplified_groundedness_analysis(answer, contexts, query)

    context_text = "\n\n---\n\n".join(contexts)

    try:
        groundedness = Groundedness()
        statements = groundedness.extract_statements(answer)
        result = groundedness.groundedness_measure(
            grounded_statements=statements,
            source_material=context_text,
        )

        return {
            "statements": [str(s) for s in statements],
            "total_statements": len(statements),
            "score": float(result) if isinstance(result, (int, float)) else 0,
            "detail": str(result),
        }
    except Exception as e:
        logger.error(f"声明分析失败: {e}")
        return _simplified_groundedness_analysis(answer, contexts, query)


def _simplified_groundedness_analysis(
    answer: str,
    contexts: List[str],
    query: str = "",
) -> Dict[str, Any]:
    """
    简化版声明分析 (当 TruLens Groundedness 不可用时的降级方案)

    使用 LLM 直接进行声明提取和验证
    """
    import openai

    context_text = "\n\n---\n\n".join(contexts[:5])  # 限制上下文长度

    prompt = f"""请分析以下答案中每个声明是否有上下文支持。

【问题】{query}

【上下文】
{context_text}

【答案】
{answer}

请逐句分析答案中的每个声明：
1. 提取每个独立声明
2. 判断该声明是否能从上下文中找到支持
3. 给出支持/不支持的判断

请以 JSON 格式输出：
{{
  "statements": [
    {{"statement": "声明内容", "supported": true/false, "reason": "判断理由"}}
  ],
  "total": 声明总数,
  "supported_count": 有支持的声明数,
  "score": 支持比例 (0-1)
}}"""

    try:
        client = openai.OpenAI(base_url=EVAL_LLM_BASE_URL, api_key=EVAL_LLM_API_KEY)
        response = client.chat.completions.create(
            model=EVAL_LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=4096,
        )
        result_text = response.choices[0].message.content or ""

        # 尝试解析 JSON
        import re
        match = re.search(r'\{[\s\S]*\}', result_text)
        if match:
            return json.loads(match.group())
        else:
            return {"raw_analysis": result_text}
    except Exception as e:
        return {"error": str(e), "raw_analysis": ""}


# ─── 结果持久化 ──────────────────────────────────────────────────────────────────

def save_trulens_report(report: Dict[str, Any], filename: str = None) -> str:
    """保存 TruLens 评估报告到文件"""
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"trulens_report_{ts}.json"

    filepath = EVAL_RESULT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(_sanitize_nan(report), f, ensure_ascii=False, indent=2)

    logger.info(f"TruLens 报告已保存: {filepath}")
    return str(filepath)


def load_trulens_report(filepath: str) -> Dict[str, Any]:
    """加载 TruLens 评估报告"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
