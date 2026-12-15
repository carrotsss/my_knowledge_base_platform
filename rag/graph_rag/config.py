"""
LightRAG KG 服务统一配置文件

所有脚本的配置都集中在这里，改一处全生效。
所有脚本共享同一份配置，改一处全生效。

使用方式：
    from config import *

各脚本使用情况：
  - aa_query_server.py  : 全部配置（服务端 + 存储 + LLM + Rerank）
  - aa_reset_storage.py : 存储配置（Neo4j + Qdrant + WorkingDir）
  - aa_index_post.py    : SERVER_URL + DEFAULT_WORKSPACE
  - aa_query_client.py  : SERVER_URL + DEFAULT_WORKSPACE
  - aa_delete_post.py   : SERVER_URL + DEFAULT_WORKSPACE
"""

import os
from pathlib import Path


# ==================================================
# 服务配置
# ==================================================

# FastAPI 监听地址；"0.0.0.0" 表示所有网卡（容器/远程访问友好）
# 本机调试可改 "127.0.0.1"
HOST = "0.0.0.0"

# 服务端口；客户端的 SERVER_URL 要跟这里对齐
PORT = 8080

# LightRAG 工作目录：
#   - 存放 kv_store_*.json + workspaces.json + graphml 兜底文件
#   - 不同 workspace 共用同一目录，靠内存分片隔离
#   - 相对路径，解析时基于当前工作目录（cwd）；首次启动会自动创建
#   - 用法：cd 到你想存数据的目录，再启动 server，数据就在那里
WORKING_DIR = "LightRAG_Data"


# ==================================================
# 向量存储（Qdrant）
# ==================================================
# 启用时所有 chunk/entity/relation 的向量都写入 Qdrant
# 关闭后会 fallback 到 NanoVectorDB（本地文件，不推荐生产用）
USE_QDRANT = True
QDRANT_URL = "http://localhost:6333"      # Qdrant 服务地址
QDRANT_API_KEY = ""                       # 本地无 auth 时留空；Qdrant Cloud 必填

# Qdrant collection 名前缀（重置存储时按前缀匹配删除）
QDRANT_COLLECTION_PREFIX = "lightrag_vdb_"


# ==================================================
# 图存储（Neo4j）
# ==================================================
# 存实体节点 + 关系边；查询时按 workspace label 物理隔离
# 关闭后 fallback 到 NetworkX（graphml 文件，单机兜底）
USE_NEO4J = True
NEO4J_URI = "bolt://localhost:7687"       # Neo4j Bolt 协议地址
NEO4J_USERNAME = "neo4j"                  # 登录用户名
NEO4J_PASSWORD = "135790abc"              # 改成你部署时设的密码
NEO4J_DATABASE = "neo4j"                  # 数据库名；Community 版只能用 "neo4j"


# ==================================================
# 查询默认参数（客户端可以在请求里覆盖）
# ==================================================

# 检索模式：决定从哪儿找实体/关系
#   local   - 从具体实体出发，沿图找邻居关系（查"湖北中拓"这种具体对象）
#   global  - 从关系出发，反查关联实体（查"所有合作伙伴关系"这种宏观网）
#   hybrid  - local + global 并行 + round-robin 合并（兼顾细节和宏观）
#   mix     - hybrid + chunks_vdb 直搜原文（当前 server 不用）
#   naive   - 纯 chunks_vdb 向量搜索，不走 KG（当前 server 不用）
#   bypass  - 不检索，直接 LLM 回答（当前 server 不用）
DEFAULT_MODE = "local"

# 关键词抽取模式（服务端自定义 prompt，绕过 LightRAG 内置）
#   raw         - 不抽，直接用原 query 当关键词（最快，召回最差）
#   llm_strict  - LLM 只从原文取关键词（保守，零扩展）
#   llm_rewrite - LLM 允许同义词/上下位词扩展（推荐，召回最广）
DEFAULT_KEYWORD_MODE = "llm_rewrite"


# ==================================================
# Qdrant 余弦相似度阈值（全局，影响所有 workspace）
# ==================================================

# 向量召回时，余弦相似度低于此值的结果根本不进 top_k
# 这是召回路径上的"第一道闸门"，在 top_k 之前
# 注意：不是 per-request 参数，改了要重启 server 重建所有 LightRAG 实例
#   0.1  - 宽松，召回多但混入边缘结果
#   0.2  - 默认，平衡
#   0.4+ - 严格，召回少但精准
COSINE_BETTER_THAN_THRESHOLD = 0.1

# 向量召回 top N（实体或关系的入口数量）
# 注意：实际返回数量还会被 max_entity_tokens / max_relation_tokens 砍
DEFAULT_TOP_K = 300


# ----- Token 截断阈值（真正决定最终返回数量）-----
# 这是召回路径上的"第二道闸门"，紧接在 top_k 之后
# 调大 → 保留更多实体/关系；调小 → 只保留高分头部
DEFAULT_MAX_ENTITY_TOKENS = 20000          # LightRAG 默认值；实体上下文上限
DEFAULT_MAX_RELATION_TOKENS = 24000        # LightRAG 默认值；关系上下文上限
DEFAULT_MAX_TOTAL_TOKENS = 92768          # 总 token 上限（实体+关系+chunks）

# 文本块返回数量；0 = 不返回 chunks
# 当前业务只需要实体+关系，所以默认 0
DEFAULT_CHUNK_TOP_K = 0


# ==================================================
# Workspace 池配置
# ==================================================

# 同时常驻内存的最大 workspace 实例数
# 超过 → LRU 淘汰最久没用的（finalize + 释放内存）
# 调大 → 并发更多 workspace 但内存吃紧；调小 → 切换更频繁
MAX_ACTIVE_WORKSPACES = 20


# ==================================================
# 索引并发控制
# ==================================================

# 单个 doc 内 chunk 级并发：多个 chunk 同时调 LLM 抽实体
# LightRAG 默认 4；每个 chunk 会触发 1 次首抽 + 1 次 gleaning + 1 次 if_loop 判断
# 实际峰值 LLM 并发 = 此值 × 3，要确保 LLM 服务（LLM_BASE_URL）能扛住
#   调大 → 索引快，但 LLM 服务压力大
#   调小 → 索引慢，但稳定（单卡部署建议 2）
LLM_MAX_ASYNC = 4

# doc 级并发：同时处理多少个 doc
# LightRAG 默认 2；单次 /index 只 1 个 doc 时这层不生效
# 批量索引（多个 /index 同时到达）时才用
#   调大 → 并发处理更多 doc；但每个 doc 又会触发 LLM_MAX_ASYNC 并发，乘积别超过 LLM 服务能力
MAX_PARALLEL_INSERT = 2


# ==================================================
# Rerank 配置（bge-reranker-v2-m3 二次重排）
# ==================================================

# rerank 服务的 OpenAI 兼容端点
RERANK_URL = "http://0.0.0.0:7001/v1/rerank"

# 模型名（跟 rerank 服务里部署的模型一致）
RERANK_MODEL = "bge-reranker-v2-m3"

# 是否在 LightRAG 出结果后再做一次 bge-reranker 重排
# 关掉的话直接按 LightRAG 内部排序返回
DEFAULT_RERANK_ENABLED = True

# rerank 后保留 top N；通常不会到这个数（前面已被 token 截断砍过）
# 设大点保险，真正限制数量的是 min_score
RERANK_TOP_N = 20

# rerank 分数低于此值直接丢
# bge-reranker-v2-m3 的分数普遍偏低（0.3~0.6 居多），别设太高
#   0.03 - 几乎不过滤，召回多但混入噪音
#   0.05 - 宽松，能召回字面不匹配但语义相关的结果（如"领导"→董事长）
#   0.1  - 默认，但对中文称谓偏严
#   0.3  - 严格，只保留强相关
RERANK_MIN_SCORE = 0.05

# 保底数：当过阈值的候选少于这个数时，无视阈值，直接从 top 候选里取这么多
# 避免"全被过滤 → 客户端看到 0 结果"的尴尬
#   0  - 关闭保底，纯靠阈值
#   2  - 默认，至少返回 2 个（前提是候选数 >= 2）
#   5  - 更宽松的保底
RERANK_MIN_RESULTS = 2

# 给 rerank 输入时 description 截断长度（字符数）
# 避免长描述导致 reranker 偏向长文本（length bias）
RERANK_DESC_LIMIT = 250

# 关系最终分数中 weight（LLM 抽取时给的分）的占比
#   final = (1-ratio) * rerank_score + ratio * min(weight/10, 1)
#   0   - 纯 rerank（当前默认）
#   0.3 - rerank 为主，weight 作为 tiebreaker
#   1   - 纯 weight（不推荐，丢掉 rerank 的语义匹配能力）
RERANK_WEIGHT_RATIO = 0


# ==================================================
# LLM Rerank 配置（用大模型从候选里挑最相关的，替代 bge-reranker）
# ==================================================
# 适用场景：bge-reranker 对短文本（实体描述）打分偏低，且会被字面匹配欺骗
#   （如查"领导"时，"领导点评"打高分）。LLM 能理解语义，识别"领导点评 ≠
#   用户想要的领导"，但调用慢（~2-3s）。
# 通过 QueryRequest.rerank_method="llm" 启用，默认仍是 "bge"。
#
# 实现方式：让 LLM 直接输出"最相关的编号列表"（按相关度降序），不让它打分。
# 原因：LLM 打分不稳定（同样查询每次跑分可能差 1-2 分）；选编号更稳定。

# 候选过多时先按余弦相似度截断到这个数量（避免 prompt 太长，且 LLM 注意力分散）
LLM_RERANK_MAX_CANDIDATES = 50

# 给 LLM 输入时 description 截断长度（字符）
LLM_RERANK_DESC_LIMIT = 200

# 让 LLM 最多挑出多少个（按相关度从高到低）
LLM_RERANK_TOP_N = 30


# ==================================================
# LLM / Embedding 服务配置
# ==================================================

# LLM 服务（Qwen3-235B 本地部署）
LLM_BASE_URL = "http://0.0.0.0:8004/v1"
LLM_API_KEY = "not_needed"                          # 本地服务无 auth 时用 "not_needed"
LLM_MODEL = "Qwen3-235B-A22B-Instruct-2507"
LLM_TIMEOUT = 600                                   # 单次调用超时（秒）；抽实体可能慢

# Embedding 服务（bge-m3 本地部署）
EMBEDDING_BASE_URL = "http://0.0.0.0:7002/v1"
EMBEDDING_API_KEY = "not_needed"
EMBEDDING_MODEL = "bge-m3"
EMBEDDING_DIM = 1024
EMBEDDING_MAX_TOKEN_SIZE = 8192


# ==================================================
# 客户端默认配置
# ==================================================

# 服务端地址（跟 HOST/PORT 对齐）
# 注意：客户端连接用 localhost / 127.0.0.1，不要用 0.0.0.0
SERVER_URL = f"http://localhost:{PORT}"

# 默认 workspace（客户端脚本用）
# 推荐：用业务类别命名，如 companies / policies / contracts / rules
DEFAULT_WORKSPACE = "tales"


# ==================================================
# 存储清理脚本配置（aa_reset_storage.py 用）
# ==================================================

# 重置存储时要清理的本地文件列表
WORKING_DIR_FILES = [
    "graph_chunk_entity_relation.graphml",
    "kv_store_doc_status.json",
    "kv_store_entity_chunks.json",
    "kv_store_full_docs.json",
    "kv_store_full_entities.json",
    "kv_store_full_relations.json",
    "kv_store_relation_chunks.json",
    "kv_store_text_chunks.json",
    "vdb_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
]

# LLM 响应缓存文件（--keep-cache 时保留）
CACHE_FILE = "kv_store_llm_response_cache.json"




# ==================================================
# 便捷函数
# ==================================================

def working_dir_abs() -> str:
    """解析 WORKING_DIR 到绝对路径。

    绝对路径直接用；相对路径基于当前工作目录（cwd）解析。
    这样 cd 到哪，数据就在哪。
    """
    p = Path(WORKING_DIR)
    return str(p.resolve() if not p.is_absolute() else p)
