"""
eval_config.py - RAG 评估配置
==============================
集中管理 RAGAS 和 TruLens 评估所需的所有配置：
  - 本地 LLM 连接参数 (用于评估的裁判模型)
  - RAGAS 评估指标配置
  - TruLens 反馈函数配置
  - 评估数据集路径
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path


# ─── 评估用 LLM 配置 ────────────────────────────────────────────────────────────
# 评估使用独立的 LLM 实例作为"裁判"，可与生成模型相同或不同
# 通过环境变量覆盖，默认使用与 agent_chat 相同的本地模型

EVAL_LLM_BASE_URL = os.environ.get("EVAL_LLM_BASE_URL", "http://10.20.2.11:8006/v1/")
EVAL_LLM_MODEL = os.environ.get("EVAL_LLM_MODEL", "Qwen3.6-27B-FP8")
EVAL_LLM_API_KEY = os.environ.get("EVAL_LLM_API_KEY", "EMPTY")

# 嵌入模型配置 (RAGAS 需要)
EVAL_EMB_BASE_URL = os.environ.get("EVAL_EMB_BASE_URL", "http://10.20.2.11:7002/v1")
EVAL_EMB_MODEL = os.environ.get("EVAL_EMB_MODEL", "bge-m3")

# 评估数据集路径
EVAL_DATASET_DIR = Path(__file__).parent / "datasets"
EVAL_RESULT_DIR = Path(__file__).parent / "results"

# 确保目录存在
EVAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)
EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ─── RAGAS 评估指标配置 ─────────────────────────────────────────────────────────

@dataclass
class RagasMetricConfig:
    """RAGAS 单项指标配置"""
    name: str                          # 指标名称
    enabled: bool = True               # 是否启用
    threshold: float = 0.5             # 合格阈值
    weight: float = 1.0                # 权重 (用于加权平均)
    description: str = ""              # 指标说明


@dataclass
class RagasEvalConfig:
    """RAGAS 评估整体配置"""
    # 启用的指标列表
    metrics: List[RagasMetricConfig] = field(default_factory=lambda: [
        RagasMetricConfig(
            name="faithfulness",
            description="答案忠实度：答案是否忠实于检索到的上下文，不编造信息",
            threshold=0.6,
            weight=1.5,  # 最重要的指标
        ),
        RagasMetricConfig(
            name="answer_relevancy",
            description="答案相关性：答案是否切题、直接回答了用户问题",
            threshold=0.5,
            weight=1.2,
        ),
        RagasMetricConfig(
            name="context_precision",
            description="上下文精确度：检索到的上下文中有多少是真正相关的",
            threshold=0.5,
            weight=1.0,
        ),
        RagasMetricConfig(
            name="context_recall",
            description="上下文召回率：标准答案中的信息是否都被检索到了",
            threshold=0.5,
            weight=1.0,
        ),
        RagasMetricConfig(
            name="answer_correctness",
            description="答案正确性：答案与标准答案的语义相似度",
            threshold=0.5,
            weight=1.3,
        ),
        RagasMetricConfig(
            name="context_relevancy",
            description="上下文相关性：检索到的上下文与问题的相关程度",
            threshold=0.4,
            weight=0.8,
        ),
    ])

    # 批量大小 (避免一次性评估过多导致 OOM)
    batch_size: int = 5

    # 是否使用多进程
    use_multiprocessing: bool = False

    def get_enabled_metrics(self) -> List[str]:
        """获取所有启用的指标名称"""
        return [m.name for m in self.metrics if m.enabled]

    def get_metric_weights(self) -> Dict[str, float]:
        """获取启用指标的权重映射"""
        return {m.name: m.weight for m in self.metrics if m.enabled}


# ─── TruLens 评估配置 ───────────────────────────────────────────────────────────

@dataclass
class TruLensFeedbackConfig:
    """TruLens 单项反馈函数配置"""
    name: str                          # 反馈函数名称
    enabled: bool = True               # 是否启用
    provider: str = "openai"           # 提供者: openai / huggingface / custom
    description: str = ""              # 指标说明


@dataclass
class TruLensEvalConfig:
    """TruLens 评估整体配置"""
    # 启用的反馈函数
    feedbacks: List[TruLensFeedbackConfig] = field(default_factory=lambda: [
        TruLensFeedbackConfig(
            name="groundedness",
            description="答案依据度：答案中的每个声明是否都能在上下文中找到依据",
        ),
        TruLensFeedbackConfig(
            name="answer_relevance",
            description="答案相关性：答案是否直接回答了用户的问题",
        ),
        TruLensFeedbackConfig(
            name="context_relevance",
            description="上下文相关性：检索到的上下文是否与问题相关",
        ),
        TruLensFeedbackConfig(
            name="context_strict_relevance",
            description="严格上下文相关性：上下文中每个句子是否与问题相关",
        ),
        TruLensFeedbackConfig(
            name="groundedness_statements",
            description="声明级别依据度：逐句检查答案是否有上下文支持",
        ),
    ])

    # 应用标识 (TruLens 记录用)
    app_id: str = "knowledge_platform_agent"

    def get_enabled_feedbacks(self) -> List[str]:
        """获取所有启用的反馈函数名称"""
        return [f.name for f in self.feedbacks if f.enabled]


# ─── 评估样本数据模型 ───────────────────────────────────────────────────────────

@dataclass
class EvalSample:
    """单条评估样本"""
    query: str                                    # 用户问题
    answer: str = ""                              # 模型生成的答案 (评估时填充)
    ground_truth: str = ""                        # 标准答案 (可选)
    contexts: List[str] = field(default_factory=list)  # 检索到的上下文列表
    ground_truth_contexts: List[str] = field(default_factory=list)  # 标准参考上下文 (可选)

    def to_ragas_dict(self) -> Dict[str, Any]:
        """转换为 RAGAS 评估所需的字典格式"""
        d = {
            "user_input": self.query,
            "response": self.answer,
            "retrieved_contexts": self.contexts,
        }
        if self.ground_truth:
            d["reference"] = self.ground_truth
        if self.ground_truth_contexts:
            d["reference_contexts"] = self.ground_truth_contexts
        return d


@dataclass
class EvalDataset:
    """评估数据集"""
    name: str
    description: str = ""
    samples: List[EvalSample] = field(default_factory=list)

    def to_ragas_samples(self) -> List[Dict[str, Any]]:
        """转换为 RAGAS 评估样本列表"""
        return [s.to_ragas_dict() for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)


# ─── 全局默认配置实例 ────────────────────────────────────────────────────────────

DEFAULT_RAGAS_CONFIG = RagasEvalConfig()
DEFAULT_TRULENS_CONFIG = TruLensEvalConfig()
