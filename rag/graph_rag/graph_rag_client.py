"""
graph_rag_client.py - LightRAG 知识图谱服务客户端

封装 LightRAG KG Server 的 API 调用，提供：
  1. 文本索引（实体/关系抽取）
  2. 知识图谱查询
  3. 文档删除
  4. 工作区管理
  5. 健康检查

服务地址从统一配置文件导入，支持环境变量覆盖。
"""

import logging
import time
from typing import Optional, Dict, Any, List

import requests

# 从统一配置文件导入服务地址
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.dirname(_SCRIPT_DIR)
_PROJECT_ROOT = os.path.dirname(_RAG_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import LIGHTRAG_BASE_URL

logger = logging.getLogger(__name__)

# 默认超时配置（秒）
DEFAULT_TIMEOUT_INDEX = 300  # 索引操作耗时较长
DEFAULT_TIMEOUT_QUERY = 60   # 查询操作（增加到60s，应对复杂查询）
DEFAULT_TIMEOUT_DELETE = 60  # 删除操作
DEFAULT_TIMEOUT_HEALTH = 10  # 健康检查（增加到10s）


# ===================== 【核心请求封装】 =====================

def _build_curl_command(method: str, url: str, timeout: int, **kwargs) -> str:
    """
    构建等效的 curl 命令字符串

    Args:
        method: HTTP 方法
        url: 请求 URL
        timeout: 超时时间
        **kwargs: requests 参数（json, data, headers 等）

    Returns:
        完整的 curl 命令字符串
    """
    import json as json_module

    parts = [f"curl -X {method.upper()}"]
    parts.append(f"  '{url}'")

    # 添加 headers
    headers = kwargs.get('headers', {})
    if 'json' in kwargs:
        headers.setdefault('Content-Type', 'application/json')
    for k, v in headers.items():
        parts.append(f"  -H '{k}: {v}'")

    # 添加 body
    if 'json' in kwargs:
        body = json_module.dumps(kwargs['json'], ensure_ascii=False)
        # 转义单引号
        body = body.replace("'", "'\\''")
        parts.append(f"  -d '{body}'")
    elif 'data' in kwargs:
        data = kwargs['data']
        if isinstance(data, dict):
            data = json_module.dumps(data, ensure_ascii=False)
        data = str(data).replace("'", "'\\''")
        parts.append(f"  -d '{data}'")

    # 添加超时
    parts.append(f"  --max-time {timeout}")

    return " \\\n".join(parts)


def _request(
    method: str,
    endpoint: str,
    timeout: int = DEFAULT_TIMEOUT_QUERY,
    max_retries: int = 2,
    **kwargs
) -> Dict[str, Any]:
    """
    发送 HTTP 请求到 LightRAG 服务（带重试机制）

    Args:
        method: HTTP 方法 ("GET" / "POST")
        endpoint: API 路径（如 "/index"）
        timeout: 超时时间（秒）
        max_retries: 最大重试次数（默认 2 次）
        **kwargs: 传递给 requests.request 的参数

    Returns:
        响应 JSON 字典

    Raises:
        requests.RequestException: 网络请求失败
    """
    url = f"{LIGHTRAG_BASE_URL}{endpoint}"

    # 打印等效 curl 命令
    curl_cmd = _build_curl_command(method, url, timeout, **kwargs)
    logger.info(f"[LightRAG] curl 命令:\n{curl_cmd}")

    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            t0 = time.time()
            response = requests.request(
                method=method,
                url=url,
                timeout=timeout,
                **kwargs
            )
            elapsed = time.time() - t0

            # 检查 HTTP 状态
            response.raise_for_status()

            # 解析 JSON
            result = response.json()
            logger.info(f"[LightRAG] {method} {endpoint} | 状态: {response.status_code} | 耗时: {elapsed:.2f}s")

            return result

        except requests.Timeout:
            logger.error(f"[LightRAG] {method} {endpoint} | 请求超时 ({timeout}s)")
            last_exception = requests.Timeout(f"请求超时 ({timeout}s)")
            if attempt < max_retries:
                logger.info(f"[LightRAG] 重试 {attempt + 1}/{max_retries}...")
                time.sleep(1)
            continue

        except requests.ConnectionError as e:
            logger.error(f"[LightRAG] {method} {endpoint} | 连接失败: {e}")
            last_exception = e
            if attempt < max_retries:
                logger.info(f"[LightRAG] 重试 {attempt + 1}/{max_retries}...")
                time.sleep(2)  # 连接错误等待稍长
            continue

        except requests.HTTPError as e:
            logger.error(f"[LightRAG] {method} {endpoint} | HTTP 错误: {e.response.status_code} - {e.response.text}")
            raise  # HTTP 错误不重试

        except Exception as e:
            logger.error(f"[LightRAG] {method} {endpoint} | 请求失败: {e}")
            last_exception = e
            if attempt < max_retries:
                logger.info(f"[LightRAG] 重试 {attempt + 1}/{max_retries}...")
                time.sleep(1)
            continue

    # 所有重试都失败
    raise last_exception


# ===================== 【索引接口】 =====================

def index_text(
    workspace: str,
    text: str,
    file_path: str = "",
    sync: bool = True,
    timeout: int = DEFAULT_TIMEOUT_INDEX
) -> Dict[str, Any]:
    """
    索引文本到 LightRAG 知识图谱

    将文本发送到指定 workspace，LightRAG 会自动：
    1. 按 chunk_token_size=1024 切块
    2. 调用 LLM 抽取实体和关系
    3. 写入 Neo4j（图数据库）+ Qdrant（向量库）

    Args:
        workspace: 工作区名称（首次使用会自动创建）
        text: 要索引的文本内容
        file_path: 文本来源路径（用于溯源，建议带类别前缀）
        sync: 是否同步等待处理完成（默认 True）
        timeout: 超时时间（秒），默认 300s

    Returns:
        {
            "status": "ok" | "error",
            "text_len": 文本字符数,
            "file_path": 文件路径,
            "workspace": 工作区名,
            "elapsed": 处理耗时（秒）,
            "message": 错误信息（成功时为空）
        }

    注意：
        - 相同内容（按 MD5）不会重复抽取，但会创建 dup-xxx 记录
        - 200 字文本约 5-15 秒；5000 字约 30-90 秒
    """
    if not workspace or not workspace.strip():
        raise ValueError("workspace 不能为空")
    if not text or not text.strip():
        raise ValueError("text 不能为空")

    payload = {
        "workspace": workspace.strip(),
        "text": text,
        "file_path": file_path,
        "sync": sync
    }

    logger.info(f"[LightRAG] 索引文本: workspace={workspace}, file_path={file_path}, "
                f"text_len={len(text)}, sync={sync}")

    result = _request("POST", "/index", timeout=timeout, json=payload)

    status = result.get("status", "unknown")
    elapsed = result.get("elapsed", 0)
    logger.info(f"[LightRAG] 索引完成: status={status}, elapsed={elapsed:.2f}s, "
                f"text_len={result.get('text_len', 0)}")

    return result


# ===================== 【查询接口】 =====================

def query_knowledge(
    workspace: str,
    query: str,
    timeout: int = DEFAULT_TIMEOUT_QUERY
) -> Dict[str, Any]:
    """
    查询 LightRAG 知识图谱

    按 workspace 查询，返回结构化的实体+关系列表（不含 LLM 生成的答案）。

    Args:
        workspace: 要查询的工作区名称
        query: 查询语句
        timeout: 超时时间（秒），默认 30s

    Returns:
        {
            "query": 查询语句,
            "workspace": 工作区名,
            "mode": 查询模式（local/global/hybrid）,
            "keyword_mode": 关键词模式,
            "keywords": {"hl": [...], "ll": [...]},  # 高/低层关键词
            "cleaned_query": LLM 清洗后的查询,
            "entities": [
                {
                    "entity_name": 实体名,
                    "entity_type": 实体类型,
                    "description": 实体描述,
                    "score": rerank 分数
                }, ...
            ],
            "relationships": [
                {
                    "src_id": 源实体,
                    "tgt_id": 目标实体,
                    "keywords": 关系关键词,
                    "description": 关系描述,
                    "weight": 置信度（0-10）,
                    "score": rerank 分数
                }, ...
            ],
            "chunks": [],
            "timings": {
                "keyword_extract": 关键词提取耗时,
                "lightrag_query": LightRAG 查询耗时,
                "rerank_entities": 实体重排耗时,
                "rerank_relations": 关系重排耗时,
                "total": 总耗时
            }
        }

    注意：
        - local + bge rerank: 1-2s
        - hybrid + llm rerank: 3-5s
        - 关闭 rerank: 0.5-1s
    """
    if not workspace or not workspace.strip():
        raise ValueError("workspace 不能为空")
    if not query or not query.strip():
        raise ValueError("query 不能为空")

    payload = {
        "workspace": workspace.strip(),
        "query": query.strip()
    }

    logger.info(f"[LightRAG] 查询知识: workspace={workspace}, query={query[:100]}")

    result = _request("POST", "/query", timeout=timeout, json=payload)

    # 提取关键信息用于日志
    entities = result.get("entities", [])
    relationships = result.get("relationships", [])
    timings = result.get("timings", {})
    total_time = timings.get("total", 0)

    logger.info(f"[LightRAG] 查询完成: entities={len(entities)}, relationships={len(relationships)}, "
                f"total_time={total_time:.2f}s")

    return result


# ===================== 【删除接口】 =====================

def delete_document(
    workspace: str,
    file_path: str,
    delete_llm_cache: bool = False,
    timeout: int = DEFAULT_TIMEOUT_DELETE
) -> Dict[str, Any]:
    """
    删除 LightRAG 中的文档

    按 file_path 删除指定 workspace 内的文档，会自动：
    1. 删除 Qdrant 中的 chunk 向量
    2. 删除仅被该文档引用的孤立实体
    3. 重建被多个文档共享的实体（去重描述）
    4. 删除文档元数据

    Args:
        workspace: 工作区名称
        file_path: 文件路径（需与索引时一致）
        delete_llm_cache: 是否同时删除 LLM 缓存（默认 False）
        timeout: 超时时间（秒），默认 30s

    Returns:
        {
            "status": "success" | "partial" | "not_found" | "fail",
            "workspace": 工作区名,
            "file_path": 文件路径,
            "deleted_count": 删除数量,
            "deleted_doc_ids": [已删除的文档 ID 列表],
            "message": 提示信息,
            "status_code": HTTP 状态码,
            "elapsed": 耗时（秒）
        }

    状态说明：
        - success (200): 全部删除成功
        - partial (207): 部分成功
        - not_found (404): 未找到匹配的 file_path
        - fail (500): 全部失败
    """
    if not workspace or not workspace.strip():
        raise ValueError("workspace 不能为空")
    if not file_path or not file_path.strip():
        raise ValueError("file_path 不能为空")

    payload = {
        "workspace": workspace.strip(),
        "file_path": file_path.strip(),
        "delete_llm_cache": delete_llm_cache
    }

    logger.info(f"[LightRAG] 删除文档: workspace={workspace}, file_path={file_path}, "
                f"delete_llm_cache={delete_llm_cache}")

    result = _request("POST", "/delete", timeout=timeout, json=payload)

    status = result.get("status", "unknown")
    deleted_count = result.get("deleted_count", 0)
    elapsed = result.get("elapsed", 0)

    logger.info(f"[LightRAG] 删除完成: status={status}, deleted_count={deleted_count}, "
                f"elapsed={elapsed:.2f}s")

    return result


# ===================== 【工作区管理】 =====================

def list_workspaces(timeout: int = DEFAULT_TIMEOUT_HEALTH) -> Dict[str, Any]:
    """
    列出所有工作区

    Returns:
        {
            "known": ["workspace1", "workspace2", ...],  # 所有注册过的
            "active": ["workspace1"],  # 当前在内存池中的
            "max_active": 20  # 池容量
        }
    """
    logger.info("[LightRAG] 获取工作区列表")

    result = _request("GET", "/workspaces", timeout=timeout)

    known = result.get("known", [])
    active = result.get("active", [])
    max_active = result.get("max_active", 0)

    logger.info(f"[LightRAG] 工作区: known={len(known)}, active={len(active)}, max_active={max_active}")

    return result


# ===================== 【健康检查】 =====================

def health_check(timeout: int = DEFAULT_TIMEOUT_HEALTH) -> Dict[str, Any]:
    """
    检查 LightRAG 服务健康状态

    Returns:
        {
            "status": "ok",
            "pool_initialized": True,
            "max_active_workspaces": 20,
            "active_workspaces": ["workspace1"],
            "known_workspaces": ["workspace1", "workspace2"]
        }
    """
    logger.info("[LightRAG] 健康检查")

    result = _request("GET", "/health", timeout=timeout)

    status = result.get("status", "unknown")
    pool_init = result.get("pool_initialized", False)

    logger.info(f"[LightRAG] 健康状态: status={status}, pool_initialized={pool_init}")

    return result


def is_available() -> bool:
    """
    检查 LightRAG 服务是否可用

    Returns:
        True: 服务可用
        False: 服务不可用
    """
    try:
        result = health_check(timeout=3)
        return result.get("status") == "ok"
    except Exception:
        return False


# ===================== 【命令行测试】 =====================

if __name__ == "__main__":
    print("=" * 60)
    print("LightRAG 知识图谱服务客户端测试")
    print("=" * 60)
    print(f"服务地址: {LIGHTRAG_BASE_URL}")
    print()

    # 1. 健康检查
    print("1. 健康检查...")
    try:
        health = health_check()
        print(f"   ✅ 服务状态: {health.get('status')}")
        print(f"   已知工作区: {health.get('known_workspaces', [])}")
        print(f"   活跃工作区: {health.get('active_workspaces', [])}")
    except Exception as e:
        print(f"   ❌ 健康检查失败: {e}")

    print()

    # 2. 列出工作区
    print("2. 列出工作区...")
    try:
        workspaces = list_workspaces()
        print(f"   ✅ 已知: {workspaces.get('known', [])}")
        print(f"   ✅ 活跃: {workspaces.get('active', [])}")
    except Exception as e:
        print(f"   ❌ 获取工作区失败: {e}")

    print()
    print("=" * 60)
    print("测试完成")
    print("=" * 60)
