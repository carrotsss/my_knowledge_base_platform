"""
eval_api.py - RAG 评估 API 路由
==================================
提供 RESTful API 接口，支持：
  1. 触发综合评估 (RAGAS + TruLens)
  2. 查看评估报告列表
  3. 获取评估报告详情
  4. 上传自定义评估数据集
  5. 快速评估 (单条问答)

API 接口总览：
  POST   /api/eval/run              触发综合评估
  POST   /api/eval/quick            快速评估 (单条问答)
  GET    /api/eval/reports          获取评估报告列表
  GET    /api/eval/reports/{id}     获取评估报告详情
  POST   /api/eval/datasets        上传评估数据集
  GET    /api/eval/datasets         获取数据集列表
  GET    /api/eval/config           获取评估配置
  POST   /api/eval/analyze         声明级别依据度分析
"""

import os
import sys
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

import math
import requests

from fastapi import APIRouter, UploadFile, File, Form, Query, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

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

router = APIRouter(prefix="/api/eval", tags=["RAG评估"])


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


# ─── 请求/响应模型 ───────────────────────────────────────────────────────────────

class EvalRunRequest(BaseModel):
    """触发综合评估请求"""
    dataset_name: str = Field(..., description="数据集名称 (datasets 目录下的 JSON 文件名)")
    run_ragas: bool = Field(True, description="是否运行 RAGAS 评估")
    run_trulens: bool = Field(True, description="是否运行 TruLens 评估")
    generate_answers: bool = Field(True, description="是否调用 Agent 生成答案 (False 表示数据集已有答案)")
    top_k: int = Field(10, description="检索数量", ge=3, le=30)
    use_flow_agent: bool = Field(False, description="是否使用 FlowAgent 作为答案生成后端 (False 则使用旧版 agent_chat)")

    # 可选：覆盖默认配置
    ragas_metrics: Optional[List[str]] = Field(
        None,
        description="指定 RAGAS 指标列表，如 ['faithfulness', 'answer_relevancy']"
    )
    trulens_feedbacks: Optional[List[str]] = Field(
        None,
        description="指定 TruLens 反馈函数列表"
    )


class QuickEvalRequest(BaseModel):
    """快速评估请求 (单条问答)"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    ground_truth: str = Field("", description="标准答案 (可选)")
    top_k: int = Field(10, description="检索数量", ge=3, le=20)
    run_ragas: bool = Field(True, description="是否运行 RAGAS 评估")
    run_trulens: bool = Field(True, description="是否运行 TruLens 评估")


class AnalyzeRequest(BaseModel):
    """声明级别分析请求"""
    answer: str = Field(..., description="模型答案", min_length=1)
    contexts: List[str] = Field(..., description="检索到的上下文列表", min_length=1)
    query: str = Field("", description="原始问题 (可选)")


class DatasetUploadItem(BaseModel):
    """数据集中单条样本"""
    query: str = Field(..., description="用户问题")
    ground_truth: str = Field("", description="标准答案")
    ground_truth_contexts: List[str] = Field(default_factory=list, description="参考上下文")


class DatasetUploadRequest(BaseModel):
    """上传评估数据集请求"""
    name: str = Field(..., description="数据集名称")
    description: str = Field("", description="数据集描述")
    samples: List[DatasetUploadItem] = Field(..., description="评估样本列表", min_length=1)


# ─── 评估执行 ────────────────────────────────────────────────────────────────────

# 防止并发评估的全局锁
_eval_running = False

@router.post("/run", summary="触发综合评估")
async def run_evaluation(req: EvalRunRequest, background_tasks: BackgroundTasks):
    """
    触发完整的 RAG 评估流程

    **评估流程：**
    1. 加载指定数据集
    2. (可选) 调用 Agent RAG 管道生成答案
    3. 执行 RAGAS 评估 (忠实度、相关性、精确度、召回率等 6 项指标)
    4. 执行 TruLens 评估 (依据度、相关性等 5 项反馈函数)
    5. 生成综合评估报告

    **RAGAS 评估指标：**
    - faithfulness: 答案是否忠实于检索上下文 (不编造)
    - answer_relevancy: 答案是否切题
    - context_precision: 检索结果的精确程度
    - context_recall: 检索结果的完整程度
    - answer_correctness: 答案与标准答案的匹配度
    - context_relevancy: 检索结果的相关性

    **TruLens 反馈函数：**
    - groundedness: 答案每个声明是否有上下文支持
    - answer_relevance: 答案是否直接回答了问题
    - context_relevance: 检索结果与问题的相关程度
    - context_strict_relevance: 逐句评估上下文相关性
    - groundedness_statements: 声明级别的详细依据度

    评估结果会自动保存到 eval/results/ 目录。
    """
    global _eval_running
    if _eval_running:
        return JSONResponse(
            status_code=409,
            content={"code": 409, "message": "已有评估任务在运行中，请等待完成后再试"}
        )

    from .eval_runner import load_dataset, run_full_evaluation

    # 查找数据集文件
    dataset_path = EVAL_DATASET_DIR / f"{req.dataset_name}.json"
    if not dataset_path.exists():
        # 尝试直接使用名称作为文件名
        alt_path = EVAL_DATASET_DIR / req.dataset_name
        if alt_path.exists():
            dataset_path = alt_path
        else:
            return JSONResponse(
                status_code=404,
                content={
                    "code": 404,
                    "message": f"数据集不存在: {req.dataset_name}",
                    "hint": f"请将数据集文件放在 {EVAL_DATASET_DIR} 目录下",
                }
            )

    try:
        dataset = load_dataset(str(dataset_path))
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"code": 400, "message": f"数据集加载失败: {str(e)}"}
        )

    # 构建配置
    ragas_config = DEFAULT_RAGAS_CONFIG
    trulens_config = DEFAULT_TRULENS_CONFIG

    if req.ragas_metrics:
        for m in ragas_config.metrics:
            m.enabled = m.name in req.ragas_metrics

    if req.trulens_feedbacks:
        for f in trulens_config.feedbacks:
            f.enabled = f.name in req.trulens_feedbacks

    # 在后台执行评估 (避免请求超时)
    def _run_eval():
        global _eval_running
        try:
            report = run_full_evaluation(
                dataset=dataset,
                ragas_config=ragas_config,
                trulens_config=trulens_config,
                run_ragas=req.run_ragas,
                run_trulens=req.run_trulens,
                generate_answers=req.generate_answers,
                top_k=req.top_k,
                use_flow_agent=req.use_flow_agent,
            )
            logger.info(f"评估完成: {report.get('final_composite_score', 'N/A')}")
        except Exception as e:
            logger.error(f"评估执行失败: {e}", exc_info=True)
        finally:
            _eval_running = False

    _eval_running = True
    background_tasks.add_task(_run_eval)

    return {
        "code": 200,
        "message": "评估任务已启动 (后台执行)",
        "data": {
            "dataset": req.dataset_name,
            "sample_count": len(dataset),
            "run_ragas": req.run_ragas,
            "run_trulens": req.run_trulens,
            "use_flow_agent": req.use_flow_agent,
            "hint": "评估结果将保存到 eval/results/ 目录，可通过 GET /api/eval/reports 查看",
        }
    }


@router.post("/quick", summary="快速评估 (单条问答)")
async def quick_evaluate(req: QuickEvalRequest):
    """
    对单条问答进行快速评估

    流程：
    1. 调用 Agent RAG 管道生成答案
    2. 使用 RAGAS/TruLens 评估答案质量
    3. 返回各指标得分

    适合实时评估场景：在用户问答后立即评估答案质量。
    """
    from .eval_runner import run_agent_rag
    from .eval_config import EvalDataset, EvalSample

    # 1. 生成答案
    try:
        result = run_agent_rag(query=req.query, top_k=req.top_k)
        answer = result["answer"]
        contexts = result["contexts"]
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": f"答案生成失败: {str(e)}"}
        )

    if not answer:
        return {
            "code": 200,
            "message": "Agent 未生成有效答案",
            "data": {"answer": "", "scores": {}}
        }

    # 2. 构建评估数据集
    sample = EvalSample(
        query=req.query,
        answer=answer,
        ground_truth=req.ground_truth,
        contexts=contexts,
    )
    dataset = EvalDataset(name="quick_eval", samples=[sample])

    # 3. 执行评估
    scores = {}

    if req.run_ragas:
        try:
            from .ragas_eval import evaluate_with_ragas
            ragas_result = evaluate_with_ragas(dataset)
            scores["ragas"] = ragas_result.get("overall_scores", {})
            scores["ragas_composite"] = ragas_result.get("composite_score", 0)
        except Exception as e:
            scores["ragas_error"] = str(e)

    if req.run_trulens:
        try:
            from .trulens_eval import evaluate_with_trulens
            trulens_result = evaluate_with_trulens(dataset)
            scores["trulens"] = trulens_result.get("overall_scores", {})
            scores["trulens_composite"] = trulens_result.get("composite_score", 0)
        except Exception as e:
            scores["trulens_error"] = str(e)

    return {
        "code": 200,
        "message": "ok",
        "data": {
            "query": req.query,
            "answer": answer,
            "contexts_count": len(contexts),
            "scores": scores,
        }
    }


# ─── 报告管理 ────────────────────────────────────────────────────────────────────

@router.get("/reports", summary="获取评估报告列表")
async def list_reports(
    evaluator: Optional[str] = Query(None, description="筛选评估器: ragas / trulens / composite"),
    limit: int = Query(20, ge=1, le=100, description="返回数量"),
):
    """获取所有评估报告列表"""
    reports = []

    for f in sorted(EVAL_RESULT_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = _sanitize_nan(json.load(fp))

            # 筛选
            if evaluator and evaluator not in data.get("evaluator", ""):
                continue

            reports.append({
                "filename": f.name,
                "evaluator": data.get("evaluator", "unknown"),
                "timestamp": data.get("timestamp", ""),
                "dataset_name": data.get("dataset_name", ""),
                "sample_count": data.get("sample_count", 0),
                "composite_score": data.get("composite_score", data.get("final_composite_score")),
                "file_size": f.stat().st_size,
            })
        except Exception as e:
            logger.warning(f"读取报告失败 {f.name}: {e}")

    return {
        "code": 200,
        "data": reports[:limit],
        "total": len(reports),
    }


@router.get("/reports/{filename}", summary="获取评估报告详情")
async def get_report(filename: str):
    """获取指定评估报告的完整内容"""
    filepath = EVAL_RESULT_DIR / filename
    if not filepath.exists():
        return JSONResponse(
            status_code=404,
            content={"code": 404, "message": f"报告不存在: {filename}"}
        )

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = _sanitize_nan(json.load(f))
        return {"code": 200, "data": data}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": f"读取报告失败: {str(e)}"}
        )


# ─── 数据集管理 ──────────────────────────────────────────────────────────────────

@router.get("/datasets", summary="获取评估数据集列表")
async def list_datasets():
    """获取所有可用的评估数据集"""
    datasets = []

    for f in EVAL_DATASET_DIR.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)

            if isinstance(data, list):
                count = len(data)
                name = f.stem
                desc = ""
            elif isinstance(data, dict):
                count = len(data.get("samples", []))
                name = data.get("name", f.stem)
                desc = data.get("description", "")
            else:
                count = 0
                name = f.stem
                desc = ""

            datasets.append({
                "filename": f.name,
                "name": name,
                "description": desc,
                "sample_count": count,
                "file_size": f.stat().st_size,
            })
        except Exception as e:
            logger.warning(f"读取数据集失败 {f.name}: {e}")

    return {
        "code": 200,
        "data": datasets,
        "total": len(datasets),
    }


@router.post("/datasets", summary="上传评估数据集")
async def upload_dataset(req: DatasetUploadRequest):
    """
    上传自定义评估数据集

    数据集格式：
    ```json
    {
      "name": "my_test_set",
      "description": "自定义测试集",
      "samples": [
        {
          "query": "问题",
          "ground_truth": "标准答案",
          "ground_truth_contexts": ["参考上下文"]
        }
      ]
    }
    ```
    """
    from .eval_runner import save_dataset

    samples = [
        EvalSample(
            query=s.query,
            ground_truth=s.ground_truth,
            ground_truth_contexts=s.ground_truth_contexts,
        )
        for s in req.samples
    ]
    dataset = EvalDataset(
        name=req.name,
        description=req.description,
        samples=samples,
    )

    filepath = save_dataset(dataset, f"{req.name}.json")

    return {
        "code": 200,
        "message": "数据集上传成功",
        "data": {
            "filename": f"{req.name}.json",
            "sample_count": len(samples),
            "filepath": filepath,
        }
    }


@router.post("/datasets/sample", summary="生成示例数据集")
async def create_sample_dataset():
    """生成一个示例评估数据集，用于测试评估流程"""
    from .eval_runner import create_sample_dataset as _create, save_dataset

    dataset = _create()
    filepath = save_dataset(dataset)

    return {
        "code": 200,
        "message": "示例数据集已生成",
        "data": {
            "filename": "sample_test.json",
            "sample_count": len(dataset),
            "filepath": filepath,
        }
    }


# ─── 配置查询 ────────────────────────────────────────────────────────────────────

@router.get("/config", summary="获取评估配置")
async def get_eval_config():
    """获取当前评估配置 (指标、阈值、模型等)"""
    return {
        "code": 200,
        "data": {
            "llm": {
                "base_url": os.environ.get("EVAL_LLM_BASE_URL", "http://10.20.2.11:8006/v1/"),
                "model": os.environ.get("EVAL_LLM_MODEL", "Qwen3.6-27B-FP8"),
            },
            "embedding": {
                "base_url": os.environ.get("EVAL_EMB_BASE_URL", "http://10.20.2.11:7002/v1"),
                "model": os.environ.get("EVAL_EMB_MODEL", "bge-m3"),
            },
            "ragas": {
                "metrics": [
                    {
                        "name": m.name,
                        "enabled": m.enabled,
                        "threshold": m.threshold,
                        "weight": m.weight,
                        "description": m.description,
                    }
                    for m in DEFAULT_RAGAS_CONFIG.metrics
                ],
                "batch_size": DEFAULT_RAGAS_CONFIG.batch_size,
            },
            "trulens": {
                "feedbacks": [
                    {
                        "name": f.name,
                        "enabled": f.enabled,
                        "description": f.description,
                    }
                    for f in DEFAULT_TRULENS_CONFIG.feedbacks
                ],
                "app_id": DEFAULT_TRULENS_CONFIG.app_id,
            },
            "paths": {
                "datasets": str(EVAL_DATASET_DIR),
                "results": str(EVAL_RESULT_DIR),
            },
        }
    }


# ─── 声明级别分析 ────────────────────────────────────────────────────────────────

@router.post("/analyze", summary="声明级别依据度分析")
async def analyze_groundedness(req: AnalyzeRequest):
    """
    对答案进行声明级别的依据度分析

    将答案拆分为独立声明，逐一检查是否有上下文支持。
    这是 TruLens 的核心特色功能，提供最细粒度的幻觉检测。
    """
    from .trulens_eval import analyze_groundedness_detail

    try:
        result = analyze_groundedness_detail(
            answer=req.answer,
            contexts=req.contexts,
            query=req.query,
        )
        return {"code": 200, "data": result}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": f"分析失败: {str(e)}"}
        )
