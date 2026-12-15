"""
config.py - 全链路多模态 RAG 配置
================================
集中管理 VLM 解析、向量存储、检索、重排、问答的服务地址和参数。
"""

import os

# ===================== 服务地址 =====================

# VLM 模型（文件解析 + 问答）
VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://10.20.2.11:8006/v1/")
VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "Qwen3.6-27B-FP8")

# Embedding 模型（文本向量化）
EMB_BASE_URL = os.environ.get("EMB_BASE_URL", "http://10.20.2.11:9006/v1/")
EMB_MODEL_NAME = os.environ.get("EMB_MODEL_NAME", "Qwen3-VL-Embedding-2B")

# Reranker 模型（检索结果重排）
RERANK_BASE_URL = os.environ.get("RERANK_BASE_URL", "http://10.20.2.11:9008/v1/")
RERANK_MODEL_NAME = os.environ.get("RERANK_MODEL_NAME", "Qwen3-VL-Reranker-2B")

# LLM 模型（最终问答生成）
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://10.20.2.11:8006/v1/")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen3.6-27B-FP8")

# Qdrant 向量库
QDRANT_HOST = os.environ.get("QDRANT_HOST", "172.28.106.163")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "8892"))

# Elasticsearch
ES_HOST = os.environ.get("ES_HOST", "http://172.28.106.163:9020")

# ===================== 解析参数 =====================

# PDF 转图片 DPI
VLM_IMAGE_DPI = int(os.environ.get("VLM_IMAGE_DPI", "150"))
# 最大解析页数
VLM_MAX_PAGES = int(os.environ.get("VLM_MAX_PAGES", "30"))

# ===================== 存储参数 =====================

# Qdrant collection 名称（按项目隔离）
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "vlm_rag_chunks")

# ES 索引名称
ES_INDEX = os.environ.get("ES_INDEX", "vlm_rag_chunks")

# 向量维度（Qwen3-VL-Embedding-2B 输出维度）
EMB_DIM = int(os.environ.get("EMB_DIM", "1024"))

# ===================== 检索参数 =====================

# 向量检索召回数量
VECTOR_TOP_K = int(os.environ.get("VECTOR_TOP_K", "20"))
# ES 检索召回数量
ES_TOP_K = int(os.environ.get("ES_TOP_K", "20"))
# RRF 融合后保留数量
RRF_TOP_K = int(os.environ.get("RRF_TOP_K", "10"))
# Rerank 后保留数量
RERANK_TOP_K = int(os.environ.get("RERANK_TOP_K", "5"))

# RRF 融合参数
RRF_K = 60  # RRF 常数

# Rerank 最低分数阈值
MIN_RERANK_SCORE = float(os.environ.get("MIN_RERANK_SCORE", "0.1"))

# ===================== 问答参数 =====================

# 上下文最大字符数
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", "8000"))
# LLM 最大输出 token
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "2048"))

# API Key（vLLM 部署通常不需要）
API_KEY = os.environ.get("API_KEY", "none")
