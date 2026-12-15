"""
RAG 外部服务统一配置
=====================
集中管理所有外部服务地址，各模块从此处导入。
修改地址时只需改本文件，无需逐个修改各模块。

支持环境变量覆盖（优先级高于默认值）。
"""

import os

_DEFAULT_SUFFIX = "java_qa"
_LAW_SUFFIX = "law"

# ===================== Qdrant 向量库 =====================
# QDRANT_HOST = os.environ.get("QDRANT_HOST", "172.28.106.163")
QDRANT_HOST = os.environ.get("QDRANT_HOST", "10.0.2.25")
# QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "8892"))
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "8891"))
# QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
# QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
# QDRANT_COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "api_semantic_chunks")
# QDRANT_COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "all_semantic_chunks")

# 基础名称（不含后缀）与后缀，用于意图识别后动态切换
_QDRANT_BASE_NAME = "all_semantic_chunks"

# QDRANT_COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", f"{_QDRANT_BASE_NAME}_{_DEFAULT_SUFFIX}_father_mineru")
QDRANT_COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", f"{_QDRANT_BASE_NAME}_{_DEFAULT_SUFFIX}")

# ===================== 嵌入模型服务 (bge-m3) =====================
BGE_M3_API_URL = os.environ.get("BGE_M3_API_URL", "http://10.20.2.11:7002/v1")
BGE_M3_MODEL = os.environ.get("BGE_M3_MODEL", "bge-m3")
FALLBACK_EMB_MODEL = "BAAI/bge-small-zh-v1.5"

# ===================== 重排模型服务 (bge-reranker) =====================
RERANK_SERVICE_URL = os.environ.get("RERANK_SERVICE_URL", "http://10.20.2.11:7001")
RERANK_MODEL = os.environ.get("RERANK_MODEL", "bge-reranker-v2-m3")

# ===================== Elasticsearch =====================
# ES_HOST = os.environ.get("ES_HOST", "http://127.0.0.1:9200")
# ES_HOST = os.environ.get("ES_HOST", "http://10.20.2.11:9200")
# ES_HOST = os.environ.get("ES_HOST", "http://172.28.106.163:9020")
ES_HOST = os.environ.get("ES_HOST", "http://10.0.2.25:9020")
# ES_FATHER_INDEX = os.environ.get("ES_FATHER_INDEX", "doc_father_chunk_hybrid")
# ES_FINE_INDEX = os.environ.get("ES_FINE_INDEX", "doc_fine_chunk_hybrid")
# ES_FATHER_INDEX = os.environ.get("ES_FATHER_INDEX", "all_father_chunk_hybrid")
# ES_FINE_INDEX = os.environ.get("ES_FINE_INDEX", "all_fine_chunk_hybrid")

# 基础名称（不含后缀）与后缀，用于意图识别后动态切换
_ES_FATHER_BASE_NAME = "all_father_chunk_hybrid"
_ES_FINE_BASE_NAME = "all_fine_chunk_hybrid"

# ES_FATHER_INDEX = os.environ.get("ES_FATHER_INDEX", f"{_ES_FATHER_BASE_NAME}_{_DEFAULT_SUFFIX}")
# ES_FINE_INDEX = os.environ.get("ES_FINE_INDEX", f"{_ES_FINE_BASE_NAME}_{_DEFAULT_SUFFIX}")
ES_FATHER_INDEX = os.environ.get("ES_FATHER_INDEX", f"{_ES_FATHER_BASE_NAME}_{_DEFAULT_SUFFIX}")
ES_FINE_INDEX = os.environ.get("ES_FINE_INDEX", f"{_ES_FINE_BASE_NAME}_{_DEFAULT_SUFFIX}")

# ===================== LLM 大模型服务 =====================
# LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://10.20.2.11:8006/v1/")
# LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://10.20.2.11:8004/v1/")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://10.20.2.21:9002/v1/")
# LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen3.6-27B-FP8")
# LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen3-235B-A22B-Instruct-2507")
# LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "DeepSeek-V4-Flash")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "Qwen38-27B")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "none")

# ===================== 多模态 VL 模型服务（用于文件视觉解析） =====================
# 如果 VL 模型与 LLM 同地址，可不设 VLM_BASE_URL，默认复用 LLM_BASE_URL
VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://10.20.2.11:8006/v1/")
VLM_MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "Qwen3.6-27B-FP8")
VLM_API_KEY = os.environ.get("VLM_API_KEY", LLM_API_KEY)
# PDF 转图片参数（VL 模型解析时使用）
VLM_IMAGE_DPI = int(os.environ.get("VLM_IMAGE_DPI", "150"))
VLM_MAX_PAGES = int(os.environ.get("VLM_MAX_PAGES", "30"))

# ===================== Embedding 模型服务 =====================
# 若 vLLM 部署了 embedding 模型，可复用 LLM_BASE_URL，也可独立部署
EMB_BASE_URL = os.environ.get("EMB_BASE_URL", os.environ.get("LLM_BASE_URL", "http://10.20.2.11:7001/"))
# EMB_MODEL = os.environ.get("EMB_MODEL", "Qwen3-235B-A22B-Instruct-2507")
EMB_MODEL = os.environ.get("EMB_MODEL", "DeepSeek-V4-Flash")
EMB_API_KEY = os.environ.get("EMB_API_KEY", "none")
EMB_DIM = int(os.environ.get("EMB_DIM", "1536"))


# ===================== LightRAG 知识图谱服务 =====================
LIGHTRAG_HOST = os.environ.get("LIGHTRAG_HOST", "10.20.2.11")
LIGHTRAG_PORT = int(os.environ.get("LIGHTRAG_PORT", "7687"))
LIGHTRAG_BASE_URL = os.environ.get("LIGHTRAG_BASE_URL", f"http://{LIGHTRAG_HOST}:{LIGHTRAG_PORT}")
LIGHTRAG_DEFAULT_WORKSPACE = os.environ.get("LIGHTRAG_DEFAULT_WORKSPACE", f"policies_all_{_DEFAULT_SUFFIX}")


# ===================== Rerank 分数阈值 =====================
# 提示词上下文构建时的最低 rerank 分数阈值，低于此分数的结果不加入提示词
MIN_RERANK_SCORE = float(os.environ.get("MIN_RERANK_SCORE", "0.1"))

# ===================== zmdms 文件上传服务 =====================
ZMDMS_BASE_URL = os.environ.get("ZMDMS_BASE_URL", "http://10.0.2.25:8901")
ZMDMS_UPLOAD_URL = os.environ.get("ZMDMS_UPLOAD_URL", f"{ZMDMS_BASE_URL}/file-manage/upload")
ZMDMS_LOGIN_URL = os.environ.get("ZMDMS_LOGIN_URL", f"{ZMDMS_BASE_URL}/api/auth/login")
ZMDMS_LOGIN_USERNAME = os.environ.get("ZMDMS_LOGIN_USERNAME", "10005361")
ZMDMS_LOGIN_PASSWORD = os.environ.get("ZMDMS_LOGIN_PASSWORD", "10005361")


# ===================== Schema 元数据库（knowledge_stage） =====================
# 存储 Schema 定义（t_doc_schema）和字段定义（t_doc_schema_field）
# 用于元数据提取提示词的动态加载，替代硬编码数据结构
# SCHEMA_DB_URL = os.environ.get(
#     "SCHEMA_DB_URL",
#     "mysql+pymysql://root:Knowledge%402026root@172.28.106.162:8906/knowledge_stage?charset=utf8mb4",
# )
SCHEMA_DB_URL = os.environ.get(
    "SCHEMA_DB_URL",
    "mysql+pymysql://doc_schema_reader:DocSchema%40Rd2026@10.0.2.25:3306/knowledge_pro?charset=utf8mb4",
)


# ===================== 意图识别动态切换 =====================

def apply_intent_suffix(is_law: bool):
    """
    根据意图识别结果动态切换检索库后缀。

    - is_law=True:  后缀 _4 → _law（法律专用库）
    - is_law=False: 后缀保持 _4（通用库）

    调用后模块级变量 QDRANT_COLLECTION_NAME / ES_FATHER_INDEX / ES_FINE_INDEX 会被更新，
    后续检索模块导入时即使用新值。
    """
    global QDRANT_COLLECTION_NAME, ES_FATHER_INDEX, ES_FINE_INDEX

    suffix = _LAW_SUFFIX if is_law else _DEFAULT_SUFFIX

    QDRANT_COLLECTION_NAME = f"{_QDRANT_BASE_NAME}_{suffix}"
    ES_FATHER_INDEX = f"{_ES_FATHER_BASE_NAME}_{suffix}"
    ES_FINE_INDEX = f"{_ES_FINE_BASE_NAME}_{suffix}"

    import logging
    _logger = logging.getLogger(__name__)
    _logger.info(f"[意图切换] is_law={is_law}, suffix=_{suffix}, "
                 f"QDRANT={QDRANT_COLLECTION_NAME}, "
                 f"ES_FATHER={ES_FATHER_INDEX}, ES_FINE={ES_FINE_INDEX}")
