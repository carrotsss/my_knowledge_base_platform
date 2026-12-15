"""
知识中台 - 统一文档上传接口
============================
合并 api_parse.py (deepdoc) 和 mineru_es.py (MinerU) 的上传与批量上传接口。
支持同时导入 ES、Qdrant 和知识图谱，默认 ES+Qdrant 都传。

解析引擎根据存储目标自动选择（无需手动指定）：
  - target=qdrant → 使用 deepdoc（本地解析 → 切块 → 向量入库 Qdrant）
  - target=es     → 使用 mineru（远程解析切块 → 导入 ES）
  - target=both   → 两者都执行：deepdoc→Qdrant + mineru→ES（默认）

知识图谱（可选）：
  - enable_graph_rag=True 时，deepdoc 解析后的段落文本自动索引到 LightRAG
  - 需要指定 graph_workspace（工作区名称）

使用 run_in_executor 避免阻塞事件循环
"""

import os
import sys
import json
import time
import hashlib
import shutil
import logging
import asyncio
import httpx
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Any
from urllib.parse import urlparse, unquote

from fastapi import APIRouter, UploadFile, File, Form, Query
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/doc-upload", tags=["统一文档上传"])

# ─── deepdoc 相关导入 ─────────────────────────────────────────────────────────────
from rag.parse.api_parser_service import (
    parse_single_file,
    save_parsed_result,
    SUPPORTED_EXTENSIONS as DEEPDOC_SUPPORTED_EXTENSIONS,
    TEMP_UPLOAD_DIR,
)

# api_parse 中的切块、向量入库、批次目录管理
from routers.api_parse import (
    _make_batch_dir,
    _run_chunk,
    _run_vectorize,
    _process_single_file as deepdoc_process_single,
    _process_batch_files as deepdoc_process_batch,
)

# ─── Qdrant 默认 collection 配置 ────────────────────────────────────────────────
from config.service_config import QDRANT_COLLECTION_NAME, QDRANT_HOST, QDRANT_PORT
from config.service_config import (
    ALL_QDRANT_COLLECTIONS,
    ALL_ES_FATHER_INDICES,
    ALL_ES_FINE_INDICES,
    ALL_GRAPH_WORKSPACES,
)

# ─── mineru 相关导入 ─────────────────────────────────────────────────────────────
from routers.mineru_es import (
    ALLOWED_SUFFIXES as MINERU_ALLOWED_SUFFIXES,
    TEMP_OUTPUT_DIR as MINERU_TEMP_OUTPUT_DIR,
    check_service_health as mineru_check_health,
    process_file_and_import as mineru_process_file,
)

# ─── Qdrant MinerU 向量入库 ──────────────────────────────────────────────────────
from rag.embed.api_semantic_qdrant import build_mineru

# ─── 知识图谱相关导入 ────────────────────────────────────────────────────────────
from rag.graph_rag.graph_rag_client import (
    index_text as graph_rag_index_text,
    is_available as graph_rag_is_available,
)

# ─── 时间提取工具 ────────────────────────────────────────────────────────────────
from tools.time_extractor import extract_document_time


# ─── 支持的文件格式（取两个引擎的并集） ─────────────────────────────────────────
ALL_SUPPORTED_SUFFIXES = DEEPDOC_SUPPORTED_EXTENSIONS | MINERU_ALLOWED_SUFFIXES

# 可转换为 PDF 处理的文件后缀（txt 和图片类型）
# 上传这些格式时，先自动转为 PDF 再进入后续解析管线
CONVERTIBLE_TO_PDF_EXTENSIONS = {
    ".txt",
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp",
}

# 有效的 target 值
VALID_TARGETS = {"es", "qdrant", "both", "graph"}

# 默认知识图谱工作区
DEFAULT_GRAPH_WORKSPACE = "policies_all"

# target → parser 映射
TARGET_PARSER_MAP = {
    "qdrant": "deepdoc",
    "es": "mineru",
    "both": "both",  # 两者都执行
    "graph": "deepdoc",  # 仅知识图谱：使用 deepdoc 解析，不写入 Qdrant/ES
}


def _parse_collection_names(collection_name: str) -> list:
    """解析 collection_name 参数，支持逗号分隔的多个 collection 名称

    Returns:
        collection 名称列表，如传入 "a,b" 返回 ["a", "b"]；
        空字符串返回 [""]（表示使用默认值）。
    """
    if not collection_name:
        return [""]
    names = [n.strip() for n in collection_name.split(",") if n.strip()]
    return names if names else [""]


def _parse_es_index_pairs(es_father_index: str, es_fine_index: str) -> list:
    """解析 ES 索引名参数，支持逗号分隔的多个索引名

    将 father 和 fine 索引名配对：
    - 两者都有多个 → 按位置一一配对
    - 只有一个有多个 → 该值与另一个的单个值配对
    - 都为空 → 返回 [("", "")]  表示使用默认值

    Returns:
        [(father_1, fine_1), (father_2, fine_2), ...]
    """
    fathers = _parse_collection_names(es_father_index)
    fines = _parse_collection_names(es_fine_index)

    # 如果都是单值（默认情况），直接返回
    if len(fathers) == 1 and len(fines) == 1:
        return [(fathers[0], fines[0])]

    # 多值情况：按位置配对，短的补齐
    max_len = max(len(fathers), len(fines))
    while len(fathers) < max_len:
        fathers.append(fathers[0])
    while len(fines) < max_len:
        fines.append(fines[0])
    return list(zip(fathers, fines))


def _merge_dedup(param_val: str, config_list: list) -> str:
    """将 API 参数（逗号分隔）与配置列表合并去重，保持顺序

    上传/删除共用：确保 API 传入的库名与 service_config 全量库名合在一起，不遗漏。
    """
    seen = set()
    merged = []
    # 先加配置文件的
    for name in config_list:
        if name and name not in seen:
            seen.add(name)
            merged.append(name)
    # 再加 API 参数的
    if param_val:
        for name in (n.strip() for n in param_val.split(",") if n.strip()):
            if name not in seen:
                seen.add(name)
                merged.append(name)
    return ",".join(merged)


def _extract_filename_from_url(url: str) -> str:
    """从 URL 中提取文件名"""
    parsed = urlparse(url)
    path = unquote(parsed.path)
    name = os.path.basename(path)
    return name if name else "downloaded_file"


def _extract_filename_from_content_disposition(resp_headers: dict) -> str:
    """从 Content-Disposition 响应头中提取真实文件名

    支持两种格式：
    - 标准格式: filename="xxx.pdf"
    - RFC 5987 编码格式: filename*=UTF-8''xxx.pdf
    """
    cd = resp_headers.get("content-disposition", "")
    if not cd:
        return ""

    # 优先匹配 RFC 5987 格式: filename*=UTF-8''xxx.pdf
    import re
    rfc5987_match = re.search(r"filename\*\s*=\s*(?:UTF-8|utf-8)''(.+?)(?:;|$)", cd)
    if rfc5987_match:
        name = unquote(rfc5987_match.group(1).strip())
        if name:
            return name

    # 标准格式: filename="xxx.pdf" 或 filename=xxx.pdf
    std_match = re.search(r'filename\s*=\s*"?([^";]+)"?', cd)
    if std_match:
        name = std_match.group(1).strip()
        if name:
            return name

    return ""


def _extract_filename_from_content_type(resp_headers: dict) -> str:
    """从 Content-Type 推断文件后缀"""
    content_type = resp_headers.get("content-type", "")
    mime_map = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/msword": ".doc",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "text/plain": ".txt",
        "text/html": ".html",
        "text/markdown": ".md",
        "text/csv": ".csv",
    }
    ext = mime_map.get(content_type.split(";")[0].strip(), ".bin")
    return f"downloaded_file{ext}"


async def _download_file_from_url(url: str, save_dir: str, filename: str = "") -> tuple:
    """
    从 URL 下载文件并保存到本地。

    文件名获取优先级：
    1. Content-Disposition 响应头（服务器提供的真实文件名）
    2. 调用方传入的 filename（通常从 URL 路径截取）
    3. 从 URL 路径提取
    4. 从 Content-Type 推断后缀

    Returns:
        (本地文件路径, 文件名)
    """
    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    resp_headers = dict(resp.headers)

    # 优先级1: 从 Content-Disposition 提取服务器返回的真实文件名
    real_filename = _extract_filename_from_content_disposition(resp_headers)
    if real_filename:
        filename = real_filename
        logger.info(f"[URL下载] 使用 Content-Disposition 真实文件名: {real_filename}")
        # 兜底：Content-Disposition 文件名无后缀时，从 URL 或 Content-Type 补充
        if "." not in real_filename:
            url_name = _extract_filename_from_url(url)
            if "." in url_name:
                ext = Path(url_name).suffix
                filename = f"{real_filename}{ext}"
                logger.info(f"[URL下载] Content-Disposition 无后缀，从 URL 补充: {ext}")
            else:
                ct_name = _extract_filename_from_content_type(resp_headers)
                if "." in ct_name:
                    ext = Path(ct_name).suffix
                    filename = f"{real_filename}{ext}"
                    logger.info(f"[URL下载] Content-Disposition 无后缀，从 Content-Type 补充: {ext}")
    elif not filename:
        # 优先级2/3: 调用方未传 filename，从 URL 路径提取
        filename = _extract_filename_from_url(url)
        # 确保有后缀
        if "." not in filename:
            # 优先级4: 从 Content-Type 推断后缀
            filename = _extract_filename_from_content_type(resp_headers)

    file_path = os.path.join(save_dir, filename)
    with open(file_path, "wb") as f:
        f.write(resp.content)

    logger.info(f"[URL下载] 完成: {url} -> {file_path} ({len(resp.content)} bytes)")
    return file_path, filename


def _check_file_id_exists(file_id: str, collection_name: str = "", es_father_index: str = "", es_fine_index: str = "") -> dict:
    """检查 file_id 是否已存在于 Qdrant 或 ES 中

    collection_name 支持逗号分隔传入多个 collection，任一存在即视为已存在。

    Returns:
        {"qdrant_exists": bool, "es_father_exists": bool, "es_fine_exists": bool}
    """
    result = {
        "qdrant_exists": False,
        "es_father_exists": False,
        "es_fine_exists": False
    }

    if not file_id:
        return result

    # 检查 Qdrant（支持多个 collection）
    collections = _parse_collection_names(collection_name)
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import get_full_collection_name

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)

        for coll in collections:
            target_collection = get_full_collection_name(coll)

            query_filter = Filter(
                must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
            )

            try:
                count_result = client.count(
                    collection_name=target_collection,
                    count_filter=query_filter,
                    exact=True
                )

                if count_result.count > 0:
                    result["qdrant_exists"] = True
                    logger.info(f"[去重检查] Qdrant 已存在 file_id={file_id} in {target_collection} ({count_result.count} 条记录)")
                    break  # 任一 collection 存在即可
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "Not Found" in err_str:
                    logger.info(f"[去重检查] Qdrant collection '{target_collection}' 不存在，跳过去重检查 (file_id={file_id})")
                else:
                    logger.warning(f"[去重检查] Qdrant 检查失败 (file_id={file_id}, collection={target_collection}): {e}")

        client.close()

    except Exception as e:
        err_str = str(e)
        if "404" in err_str or "Not Found" in err_str:
            logger.info(f"[去重检查] Qdrant collection '{target_collection}' 不存在，跳过去重检查 (file_id={file_id})")
        else:
            logger.warning(f"[去重检查] Qdrant 检查失败 (file_id={file_id}): {e}")

    # 检查 ES
    try:
        from elasticsearch import Elasticsearch
        from config.service_config import ES_HOST, ES_FATHER_INDEX, ES_FINE_INDEX

        es = Elasticsearch([ES_HOST], request_timeout=10)
        father_idx = es_father_index or ES_FATHER_INDEX
        fine_idx = es_fine_index or ES_FINE_INDEX

        # 检查父块
        search_query = {
            "query": {
                "term": {
                    "file_id": file_id
                }
            },
            "size": 0
        }

        resp = es.search(index=father_idx, body=search_query)
        if resp["hits"]["total"]["value"] > 0:
            result["es_father_exists"] = True
            logger.info(f"[去重检查] ES 父块已存在 file_id={file_id} ({resp['hits']['total']['value']} 条)")

        # 检查子块
        resp = es.search(index=fine_idx, body=search_query)
        if resp["hits"]["total"]["value"] > 0:
            result["es_fine_exists"] = True
            logger.info(f"[去重检查] ES 子块已存在 file_id={file_id} ({resp['hits']['total']['value']} 条)")

    except Exception as e:
        logger.warning(f"[去重检查] ES 检查失败 (file_id={file_id}): {e}")

    return result


def _delete_qdrant_by_file_id(file_id: str, collection_name: str = "") -> dict:
    """根据 file_id 从 Qdrant 中删除旧数据

    collection_name 支持逗号分隔传入多个 collection，逐个删除。

    Returns:
        {"deleted": N, "error": str|None, "details": [{"collection":..., "deleted":...}, ...]}
    """
    if not file_id:
        return {"deleted": 0, "error": None, "details": []}

    total_deleted = 0
    errors = []
    details = []

    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import get_full_collection_name

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)

        # 构建过滤条件：file_id 匹配
        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )

        collections = _parse_collection_names(collection_name)
        for coll in collections:
            target_collection = get_full_collection_name(coll)
            try:
                # 先统计有多少条
                count_result = client.count(
                    collection_name=target_collection,
                    count_filter=query_filter,
                    exact=True
                )
                deleted_count = count_result.count

                if deleted_count > 0:
                    logger.info(f"[去重] Qdrant 发现 {deleted_count} 条旧记录 (file_id={file_id}, collection={target_collection}), 开始删除...")
                    # 删除所有匹配的记录
                    client.delete(
                        collection_name=target_collection,
                        points_selector=query_filter,
                        wait=True
                    )
                    logger.info(f"[去重] Qdrant 删除完成: {deleted_count} 条 (collection={target_collection})")
                else:
                    logger.info(f"[去重] Qdrant 无旧记录 (file_id={file_id}, collection={target_collection})")

                total_deleted += deleted_count
                details.append({"collection": target_collection, "deleted": deleted_count})
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "Not Found" in err_str:
                    logger.info(f"[去重] Qdrant collection '{target_collection}' 不存在，跳过")
                    details.append({"collection": target_collection, "deleted": 0, "not_found": True})
                else:
                    logger.warning(f"[去重] Qdrant 删除失败 (file_id={file_id}, collection={target_collection}): {e}")
                    errors.append(f"{target_collection}: {e}")
                    details.append({"collection": target_collection, "deleted": 0, "error": str(e)})

        client.close()

    except Exception as e:
        logger.error(f"[去重] Qdrant 删除失败 (file_id={file_id}): {e}")
        errors.append(str(e))

    return {"deleted": total_deleted, "error": "; ".join(errors) if errors else None, "details": details}


def _delete_es_by_file_id(file_id: str, es_father_index: str = "", es_fine_index: str = "") -> dict:
    """根据 file_id 从 ES 中删除旧数据

    es_father_index / es_fine_index 支持逗号分隔传入多个索引名（按位置配对），逐对删除。

    Returns:
        {"father_deleted": N, "fine_deleted": N, "father_error": str|None, "fine_error": str|None,
         "details": [{"father_index":..., "father_deleted":..., "fine_index":..., "fine_deleted":...}, ...]}
    """
    if not file_id:
        return {"father_deleted": 0, "fine_deleted": 0, "father_error": None, "fine_error": None, "details": []}

    result = {"father_deleted": 0, "fine_deleted": 0, "father_error": None, "fine_error": None, "details": []}
    father_errors = []
    fine_errors = []

    try:
        from elasticsearch import Elasticsearch
        from config.service_config import ES_HOST, ES_FATHER_INDEX, ES_FINE_INDEX

        es = Elasticsearch([ES_HOST], request_timeout=60)

        delete_query = {
            "query": {
                "term": {
                    "file_id": file_id
                }
            }
        }

        # 多索引对：按位置配对，逐个删除
        es_pairs = _parse_es_index_pairs(es_father_index, es_fine_index)
        for (father_param, fine_param) in es_pairs:
            father_idx = father_param or ES_FATHER_INDEX
            fine_idx = fine_param or ES_FINE_INDEX
            pair_detail = {"father_index": father_idx, "father_deleted": 0, "fine_index": fine_idx, "fine_deleted": 0}

            # 删除父块
            try:
                resp = es.delete_by_query(index=father_idx, body=delete_query, refresh=False, scroll_size=100, conflicts="proceed")
                father_deleted = resp.get("deleted", 0)
                pair_detail["father_deleted"] = father_deleted
                result["father_deleted"] += father_deleted
                if father_deleted > 0:
                    logger.info(f"[去重] ES 父块删除 {father_deleted} 条 (file_id={file_id}, index={father_idx})")
                else:
                    logger.info(f"[去重] ES 父块无旧记录 (file_id={file_id}, index={father_idx})")
            except Exception as e:
                logger.warning(f"[去重] ES 父块删除失败 (index={father_idx}): {e}")
                pair_detail["father_error"] = str(e)
                father_errors.append(f"{father_idx}: {e}")

            # 删除子块
            try:
                resp = es.delete_by_query(index=fine_idx, body=delete_query, refresh=False, scroll_size=100, conflicts="proceed")
                fine_deleted = resp.get("deleted", 0)
                pair_detail["fine_deleted"] = fine_deleted
                result["fine_deleted"] += fine_deleted
                if fine_deleted > 0:
                    logger.info(f"[去重] ES 子块删除 {fine_deleted} 条 (file_id={file_id}, index={fine_idx})")
                else:
                    logger.info(f"[去重] ES 子块无旧记录 (file_id={file_id}, index={fine_idx})")
            except Exception as e:
                logger.warning(f"[去重] ES 子块删除失败 (index={fine_idx}): {e}")
                pair_detail["fine_error"] = str(e)
                fine_errors.append(f"{fine_idx}: {e}")

            result["details"].append(pair_detail)

        result["father_error"] = "; ".join(father_errors) if father_errors else None
        result["fine_error"] = "; ".join(fine_errors) if fine_errors else None
        return result

    except Exception as e:
        logger.error(f"[去重] ES 删除失败 (file_id={file_id}): {e}")
        result["father_error"] = result["father_error"] or str(e)
        result["fine_error"] = result["fine_error"] or str(e)
        return result


def _validate_file(filename: str, parser: str) -> str | None:
    """校验文件格式，返回错误信息，None 表示通过"""
    suffix = Path(filename).suffix.lower()
    if parser == "deepdoc":
        if suffix not in DEEPDOC_SUPPORTED_EXTENSIONS:
            return f"deepdoc 不支持格式 {suffix}，支持: {sorted(DEEPDOC_SUPPORTED_EXTENSIONS)}"
    elif parser == "mineru":
        if suffix not in MINERU_ALLOWED_SUFFIXES:
            return f"MinerU 不支持格式 {suffix}，支持: {sorted(MINERU_ALLOWED_SUFFIXES)}"
    return None


def _validate_target(target: str) -> str | None:
    """校验 target 参数"""
    if target not in VALID_TARGETS:
        return f"不支持的存储目标: {target}，可选: {sorted(VALID_TARGETS)}"
    return None


def _validate_file_for_target(filename: str, target: str) -> str | None:
    """根据 target 校验文件格式
    target=both 时，只要至少一个引擎支持即可通过（不支持的引擎会被跳过）
    target=qdrant/es 时，对应引擎必须支持
    target=graph 时，需要 deepdoc 支持（知识图谱依赖 deepdoc 解析）

    txt 和图片格式虽不被 mineru 直接支持，但会自动转为 PDF，因此校验时放行。
    """
    suffix = Path(filename).suffix.lower()

    # 可转 PDF 的格式：deepdoc 可直接处理 PDF，mineru 也支持 PDF，所以都视为通过
    if suffix in CONVERTIBLE_TO_PDF_EXTENSIONS:
        return None

    need_deepdoc = target in ("qdrant", "both", "graph")
    need_mineru = target in ("es", "both")

    deepdoc_ok = not need_deepdoc or suffix in DEEPDOC_SUPPORTED_EXTENSIONS
    mineru_ok = not need_mineru or suffix in MINERU_ALLOWED_SUFFIXES

    if not deepdoc_ok and not mineru_ok:
        return f"无解析引擎支持格式 {suffix}，deepdoc 支持: {sorted(DEEPDOC_SUPPORTED_EXTENSIONS)}, mineru 支持: {sorted(MINERU_ALLOWED_SUFFIXES)}"
    return None


# ─── 失败文件记录 ──────────────────────────────────────────────────────────────

# 管线各阶段失败文件存档根目录
PIPELINE_FAILURE_DIR = Path(__file__).resolve().parent.parent / "error_files" / "pipeline_failure"
PIPELINE_FAILURE_DIR.mkdir(parents=True, exist_ok=True)


def _record_failed_file(
        tmp_file_path: str,
        filename: str,
        stage: str,
        error: Exception,
        source_url: str = "",
        file_id: str = "",
):
    """记录管线处理失败的文件

    将失败文件复制到 error_files/pipeline_failure/{日期}/{时间戳}_{阶段}/ 目录，
    同时生成 error_info.json 记录错误详情。

    Args:
        tmp_file_path: 本地临时文件路径
        filename: 文件名
        stage: 失败阶段标识 (deepdoc_parse / deepdoc_chunk / deepdoc_vectorize /
               deepdoc_graph_rag / mineru_es_import)
        error: 异常对象
        source_url: 文件来源 URL
        file_id: 文件 ID
    """
    try:
        date_str = datetime.now().strftime("%Y%m%d")
        error_ts = datetime.now().strftime("%H%M%S_%f")
        failure_dir = PIPELINE_FAILURE_DIR / date_str / f"{error_ts}_{stage}"
        failure_dir.mkdir(parents=True, exist_ok=True)

        file_path_obj = Path(tmp_file_path) if tmp_file_path else None

        # 错误详情
        error_info = {
            "file_name": filename,
            "file_path": str(tmp_file_path) if tmp_file_path else "",
            "file_ext": Path(filename).suffix.lower() if filename else "",
            "file_size": file_path_obj.stat().st_size if file_path_obj and file_path_obj.exists() else 0,
            "source_url": source_url,
            "file_id": file_id,
            "failure_stage": stage,
            "error_time": datetime.now().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
        error_json = failure_dir / "error_info.json"
        with open(error_json, "w", encoding="utf-8") as f:
            json.dump(error_info, f, ensure_ascii=False, indent=2)

        # 复制原始文件
        if file_path_obj and file_path_obj.exists():
            shutil.copy2(str(file_path_obj), str(failure_dir / filename))

        logger.info(f"[失败记录] 已存档到: {failure_dir}")
    except Exception as record_err:
        logger.error(f"[失败记录] 存档失败文件时出错: {record_err}")


# ─── 两路并行管线工作函数 ────────────────────────────────────────────────────────

def _convert_to_pdf(src_path: str, src_filename: str) -> str:
    """将 txt 或图片文件转换为 PDF，返回转换后的文件路径

    - txt: 使用 reportlab 生成 PDF（支持中文）
    - 图片: 使用 Pillow 将图片嵌入 PDF
    """
    src_ext = Path(src_filename).suffix.lower()
    pdf_dir = Path(src_path).parent
    pdf_filename = Path(src_filename).stem + ".pdf"
    pdf_path = str(pdf_dir / pdf_filename)

    if src_ext == ".txt":
        # ── txt → PDF（reportlab）──
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib.units import mm

        # 尝试多种编码读取文本文件
        content = ""
        for enc in ["utf-8", "gbk", "gb2312", "gb18030", "latin-1"]:
            try:
                with open(src_path, "r", encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        if not content:
            with open(src_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import ParagraphStyle

        # 注册中文字体（Windows: msyh.ttf, Linux: simsun.ttf / WenQuanYi）
        font_registered = False
        for font_path in [
            "C:/Windows/Fonts/msyh.ttf",
            "C:/Windows/Fonts/simsun.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
        ]:
            if os.path.exists(font_path):
                try:
                    pdfmetrics.registerFont(TTFont("ChineseFont", font_path))
                    font_registered = True
                    break
                except Exception:
                    continue

        font_name = "ChineseFont" if font_registered else "Helvetica"

        doc = SimpleDocTemplate(
            pdf_path, pagesize=A4,
            leftMargin=25*mm, rightMargin=25*mm,
            topMargin=25*mm, bottomMargin=25*mm,
        )
        style = ParagraphStyle(
            "Default",
            fontName=font_name,
            fontSize=10,
            leading=14,
        )
        story = []
        for line in content.split("\n"):
            safe_line = line if line.strip() else "&nbsp;"
            story.append(Paragraph(safe_line, style))
            story.append(Spacer(1, 2))
        doc.build(story)
        logger.info(f"[格式转换] txt→PDF 完成: {src_filename} -> {pdf_filename} ({len(content)} 字符)")

    elif src_ext in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}:
        # ── 图片 → PDF（Pillow）──
        from PIL import Image
        img = Image.open(src_path)
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img.save(pdf_path, "PDF", resolution=150)
        logger.info(f"[格式转换] 图片→PDF 完成: {src_filename} -> {pdf_filename} "
                    f"(尺寸={img.size[0]}x{img.size[1]})")
    else:
        raise ValueError(f"不支持的转换格式: {src_ext}")

    return pdf_path


def _deepdoc_pipeline_worker(
        file, filename, source_url, auto_chunk,
        need_qdrant, enable_graph_rag, graph_workspace,
        file_id, doc_name, tmp_file_path,
        es_father_index, es_fine_index,
        collection_name,
        file_directory, extracted_time,
) -> dict:
    """路径 B 工作线程: deepdoc 解析 → 切块 → Qdrant 向量入库 → 知识图谱索引"""
    result = {"filename": filename}
    stem = doc_name if doc_name else Path(filename).stem

    if file_directory:
        result["file_directory"] = file_directory
    if extracted_time:
        result["extracted_time"] = extracted_time

    suffix_lower = Path(filename).suffix.lower()

    # ─── deepdoc 流程：解析 → 切块 → Qdrant 向量入库 ───────────────────
    need_deepdoc = need_qdrant or enable_graph_rag
    parsed_data = None

    if need_deepdoc and suffix_lower not in DEEPDOC_SUPPORTED_EXTENSIONS:
        logger.warning(f"[deepdoc管线] deepdoc 不支持格式 {suffix_lower}，跳过: {filename}")
        need_deepdoc = False

    if need_deepdoc:
        logger.info(f"[deepdoc管线] 流程开始: {filename}")
        batch_dir = _make_batch_dir() if auto_chunk else None

        try:
            parsed_data = parse_single_file(Path(tmp_file_path), source_url=source_url)
            output_path = save_parsed_result(parsed_data, filename)
            parsed_file = str(output_path)
            result["deepdoc_parse_info"] = {"total_elements": parsed_data.get("total_elements", 0)}
            logger.info(f"[deepdoc管线] 解析完成: {parsed_data.get('total_elements', 0)} 元素")

            if need_qdrant:
                chunk_info = None
                if auto_chunk:
                    logger.info(f"[deepdoc管线] 开始切块")
                    chunk_info = _run_chunk(parsed_file, file_id=file_id, chunked_dir=batch_dir, simple=False)
                    result["chunk_info"] = chunk_info
                    logger.info(f"[deepdoc管线] 切块完成: {chunk_info.get('chunks', 0)} 块")

                    if batch_dir and (file_directory or extracted_time or doc_name):
                        try:
                            for jf in os.listdir(batch_dir):
                                if jf.endswith(".json"):
                                    jf_path = os.path.join(batch_dir, jf)
                                    with open(jf_path, "r", encoding="utf-8") as jf_handle:
                                        jdata = json.load(jf_handle)
                                    if doc_name:
                                        jdata["source_file"] = doc_name
                                    if file_directory:
                                        jdata["file_directory"] = file_directory
                                    if extracted_time:
                                        jdata["extracted_time"] = extracted_time
                                    with open(jf_path, "w", encoding="utf-8") as jf_handle:
                                        json.dump(jdata, jf_handle, ensure_ascii=False, indent=2)
                            logger.info(f"[deepdoc管线] 已将 doc_name={doc_name}, file_directory={file_directory}, extracted_time={extracted_time} 写入切块 JSON")
                        except Exception as e:
                            logger.warning(f"[deepdoc管线] 写入切块 JSON 额外字段失败: {e}")

                if chunk_info and chunk_info.get("status") != "error":
                    collections = _parse_collection_names(collection_name)
                    logger.info(f"[deepdoc管线] 开始向量入库 (Qdrant), collections={collections or ['默认']}")
                    all_vec_info = []
                    for coll in collections:
                        coll_label = coll or "默认"
                        logger.info(f"[deepdoc管线] 向量入库 -> {coll_label}")
                        vec_info = _run_vectorize(chunked_dir=batch_dir, collection_name=coll)
                        all_vec_info.append({"collection": coll_label, **vec_info})
                    result["qdrant_info"] = all_vec_info if len(all_vec_info) > 1 else all_vec_info[0]
                    logger.info(f"[deepdoc管线] Qdrant 入库完成 ({len(all_vec_info)} 个库)")
                elif need_qdrant:
                    logger.error(f"[deepdoc管线] 切块失败: chunk_info={chunk_info}")
                    _record_failed_file(
                        tmp_file_path, filename, "deepdoc_chunk",
                        Exception(f"切块失败: {chunk_info}"), source_url=source_url, file_id=file_id,
                    )
                    result["qdrant_info"] = {"status": "error", "error": f"切块失败: {chunk_info}"}
        except Exception as e:
            logger.error(f"[deepdoc管线] 流程失败: {e}")
            _record_failed_file(tmp_file_path, filename, "deepdoc_parse", e, source_url=source_url, file_id=file_id)
            if need_qdrant:
                result["qdrant_info"] = {"status": "error", "error": str(e)}

    # ─── 知识图谱索引 ─────────────────────────────────────────────────
    if enable_graph_rag and parsed_data:
        elements = parsed_data.get("elements", [])
        text_parts = []
        for elem in elements:
            content = elem.get("content", "").strip()
            if content:
                text_parts.append(content)
        full_text = "\n\n".join(text_parts)

        if full_text.strip():
            graph_workspaces = _parse_collection_names(graph_workspace)
            all_graph_info = []
            for ws in graph_workspaces:
                ws_label = ws or DEFAULT_GRAPH_WORKSPACE
                try:
                    logger.info(f"[deepdoc管线] 开始知识图谱索引: workspace={ws_label}")
                    graph_result = graph_rag_index_text(
                        workspace=ws_label,
                        text=full_text,
                        file_path=filename,
                        sync=True,
                    )
                    all_graph_info.append({"workspace": ws_label, **graph_result})
                    logger.info(f"[deepdoc管线] 知识图谱索引完成: workspace={ws_label}, text_len={len(full_text)}")
                except Exception as e:
                    logger.error(f"[deepdoc管线] 知识图谱索引失败: workspace={ws_label} - {e}")
                    _record_failed_file(tmp_file_path, filename, "deepdoc_graph_rag", e, source_url=source_url, file_id=file_id)
                    all_graph_info.append({"workspace": ws_label, "status": "error", "error": str(e)})
            result["graph_rag_info"] = all_graph_info if len(all_graph_info) > 1 else all_graph_info[0]
        else:
            result["graph_rag_info"] = {"status": "warning", "message": "无有效段落文本"}
            logger.warning(f"[deepdoc管线] 无有效段落文本，跳过知识图谱索引")

    result["status"] = "ok"
    return result


def _mineru_pipeline_worker(
        filename, need_es,
        doc_name, rebuild_es, import_father, import_fine,
        file_id, es_father_index, es_fine_index,
        tmp_file_path,
        file_directory, extracted_time,
        collection_name: str = "",
) -> dict:
    """路径 A 工作线程: mineru 解析 → ES 导入 + Qdrant 向量入库"""
    result = {"filename": filename}
    stem = doc_name if doc_name else Path(filename).stem
    es_doc_name = doc_name if doc_name else filename

    if file_directory:
        result["file_directory"] = file_directory
    if extracted_time:
        result["extracted_time"] = extracted_time

    suffix_lower = Path(filename).suffix.lower()

    if need_es and suffix_lower not in MINERU_ALLOWED_SUFFIXES:
        logger.warning(f"[mineru管线] mineru 不支持格式 {suffix_lower}，跳过: {filename}")
        need_es = False

    if need_es:
        logger.info(f"[mineru管线] 流程开始: {filename}")
        output_dir = str(MINERU_TEMP_OUTPUT_DIR / stem)
        try:
            # ES 支持多索引对写入
            es_pairs = _parse_es_index_pairs(es_father_index, es_fine_index)
            all_es_info = []
            parse_info = None
            for (father_idx, fine_idx) in es_pairs:
                pair_label = f"father={father_idx or '默认'}, fine={fine_idx or '默认'}"
                logger.info(f"[mineru管线] ES 导入 -> {pair_label}")
                parse_info = mineru_process_file(
                    tmp_file_path, es_doc_name, output_dir,
                    rebuild_es,
                    import_father,
                    import_fine,
                    file_id=file_id,
                    es_father_index=father_idx,
                    es_fine_index=fine_idx,
                    file_directory=file_directory,
                    extracted_time=extracted_time,
                )
                all_es_info.append({"father_index": father_idx or "默认", "fine_index": fine_idx or "默认", "status": "ok"})
            result["mineru_parse_info"] = parse_info
            result["es_info"] = all_es_info if len(all_es_info) > 1 else {"status": "ok", "message": "mineru 已完成 ES 导入"}
            logger.info(f"[mineru管线] ES 导入完成 ({len(all_es_info)} 个索引)")

            # ── 同时将 mineru 父子块存入 Qdrant 向量库（collection 加 _mineru 后缀）──
            _collections = _parse_collection_names(collection_name)
            all_mineru_q_info = []
            for _coll in _collections:
                try:
                    _qdrant_base = _coll or QDRANT_COLLECTION_NAME
                    logger.info(f"[mineru管线] 开始 Qdrant 向量入库: base={_qdrant_base}")
                    build_mineru(
                        data_dir=output_dir,
                        doc_name=es_doc_name,
                        append_mode=True,
                        file_id=file_id,
                        file_directory=file_directory,
                        extracted_time=extracted_time,
                        collection_name=_qdrant_base,
                    )
                    all_mineru_q_info.append({"status": "ok", "base_collection": _qdrant_base})
                    logger.info(f"[mineru管线] Qdrant 向量入库完成: {_qdrant_base}")
                except Exception as qe:
                    logger.error(f"[mineru管线] Qdrant 向量入库失败（不影响 ES）: {_coll or '默认'} - {qe}")
                    all_mineru_q_info.append({"status": "error", "base_collection": _coll or "默认", "error": str(qe)})
            result["mineru_qdrant_info"] = all_mineru_q_info if len(all_mineru_q_info) > 1 else all_mineru_q_info[0]
        except Exception as e:
            logger.error(f"[mineru管线] ES 导入失败: {e}")
            _record_failed_file(tmp_file_path, filename, "mineru_es_import", e, file_id=file_id)
            result["es_info"] = {"status": "error", "error": str(e)}

    result["status"] = "ok"
    return result


# ─── 单文件上传 ─────────────────────────────────────────────────────────────────

@router.post("/upload", summary="统一上传（ES + Qdrant + 知识图谱）")
async def upload_file(
        file: Optional[UploadFile] = File(None, description="上传的文件（与 file_url 二选一）"),
        file_url: str = Form(default="", description="文件 URL（不传 file 时从 URL 下载）"),
        target: str = Form("both", description="存储目标: es / qdrant / both（默认两者都传）"),
        # deepdoc 专用参数
        source_url: str = Form(default="", description="[deepdoc] 文件来源 URL"),
        auto_chunk: bool = Form(True, description="是否自动切块"),
        file_id: str = Form(default="", description="文件ID（用于向量库关联）"),
        # mineru 专用参数
        doc_name: str = Form(default="", description="[mineru] 文档名称（不传则从文件名提取）"),
        rebuild_es: bool = Form(False, description="是否重建 ES 索引"),
        import_father: bool = Form(True, description="是否导入父块到 ES"),
        import_fine: bool = Form(True, description="是否导入子块到 ES"),
        es_father_index: str = Form(default="", description="自定义 ES 父块索引名，支持逗号分隔传入多个（不传则使用默认配置）"),
        es_fine_index: str = Form(default="", description="自定义 ES 子块索引名，支持逗号分隔传入多个（不传则使用默认配置）"),
        # 知识图谱参数
        enable_graph_rag: bool = Form(True, description="是否将 deepdoc 解析内容索引到知识图谱"),
        graph_workspace: str = Form(DEFAULT_GRAPH_WORKSPACE, description="知识图谱工作区名称，支持逗号分隔传入多个"),
        # Qdrant collection 参数
        collection_name: str = Form(default="", description=f"Qdrant collection 名称，支持逗号分隔传入多个库（不传则使用配置默认值: {QDRANT_COLLECTION_NAME}）"),
        # 文件目录参数
        file_directory: str = Form(default="", description="文件目录（用于分类管理，保存到 Qdrant payload 和 ES 索引中）"),
):
    """
    统一文件上传接口，支持上传文件或通过 URL 下载：

    **file 和 file_url 二选一**：
    - 传了 file → 直接使用上传的文件
    - 没传 file 且传了 file_url → 从 URL 下载文件后处理

    **target 参数**（存储目标，默认 both）：
    - `both`: deepdoc→Qdrant + mineru→ES（默认）
    - `qdrant`: 只使用 deepdoc 解析并导入 Qdrant 向量库
    - `es`: 只使用 mineru 解析并导入 ES
    - `graph`: 仅使用 deepdoc 解析并索引到知识图谱，不写入 Qdrant 和 ES

    **知识图谱**（默认启用）：
    - `enable_graph_rag=True`: 将 deepdoc 解析后的段落文本索引到 LightRAG
    - `graph_workspace`: 知识图谱工作区名称（默认 "policies"）

    **请求示例：**

    方式1 - 上传文件：
    ```bash
    curl -X POST "http://host:port/api/doc-upload/upload" \
      -F "file=@report.pdf" \
      -F "target=both" \
      -F "file_id=doc_001"
    ```

    方式2 - 通过 URL 下载：
    ```bash
    curl -X POST "http://host:port/api/doc-upload/upload" \
      -F "file_url=http://example.com/report.pdf" \
      -F "target=es" \
      -F "file_id=doc_001"
    ```
    """
    # 校验：file 和 file_url 至少传一个
    if not file and not file_url:
        return {"code": 400, "message": "file 和 file_url 至少传一个"}

    # 清理参数两端空白（防止 curl/前端误传空格导致后缀匹配失败）
    file_url = file_url.strip()
    doc_name = doc_name.strip() if doc_name else ""
    collection_name = collection_name.strip() if collection_name else ""
    es_father_index = es_father_index.strip() if es_father_index else ""
    es_fine_index = es_fine_index.strip() if es_fine_index else ""
    graph_workspace = graph_workspace.strip() if graph_workspace else ""
    file_id = file_id.strip() if file_id else ""

    # 确定文件名
    if file:
        filename = (file.filename or "document").strip()
    else:
        filename = _extract_filename_from_url(file_url).strip()
        if "." not in filename:
            filename = "downloaded_file"

    logger.info(f"[统一上传] 文件名={filename}, target={target}, from_url={bool(file_url)}, graph_rag={enable_graph_rag}, collection={collection_name or '默认'}")

    # 参数校验：至少一个引擎支持该格式（含可转为 PDF 的格式）
    err = _validate_file_for_target(filename, target)
    if err:
        return {"code": 400, "message": err}

    err = _validate_target(target)
    if err:
        return {"code": 400, "message": err}

    # # mineru 需要先检查服务状态（线程池执行，避免阻塞事件循环）
    # need_mineru = target in ("es", "both")
    # if need_mineru:
    #     loop = asyncio.get_event_loop()
    #     health = await loop.run_in_executor(None, mineru_check_health)
    #     if not health.get("available"):
    #         logger.warning(f"[统一上传] doc_chunk_service 不可用: {health.get('error')}")
    #         return {"code": 503, "message": f"doc_chunk_service 不可用: {health.get('error')}"}
    #
    # # 知识图谱服务检查
    # if enable_graph_rag:
    #     if not graph_rag_is_available():
    #         logger.warning(f"[统一上传] LightRAG 知识图谱服务不可用")
    #         return {"code": 503, "message": "LightRAG 知识图谱服务不可用"}

    # 计算是否需要各目标
    need_qdrant = target in ("qdrant", "both")
    need_es = target in ("es", "both")
    # target="graph" 时 need_qdrant=False, need_es=False，仅走 deepdoc 解析 + 知识图谱索引

    # ─── 合并 API 参数与 service_config 全量库名，去重 ─────────────────────────────
    # API 传的 + 配置文件里的，合在一起去重，确保不遗漏
    collection_name = _merge_dedup(collection_name, ALL_QDRANT_COLLECTIONS)
    es_father_index = _merge_dedup(es_father_index, ALL_ES_FATHER_INDICES)
    es_fine_index = _merge_dedup(es_fine_index, ALL_ES_FINE_INDICES)
    graph_workspace = _merge_dedup(graph_workspace, ALL_GRAPH_WORKSPACES)
    logger.info(f"[统一上传] 合并后写入库: Qdrant=[{collection_name}], "
                f"ES_father=[{es_father_index}], ES_fine=[{es_fine_index}], "
                f"Graph=[{graph_workspace}]")

    # ─── 去重逻辑：上传前检查 file_id 是否已存在 ─────────────────────────────
    # target="graph" 时跳过 Qdrant/ES 去重检查，因为不写入这两个存储
    if file_id and target != "graph":
        logger.info(f"[去重] 检测到 file_id={file_id}, 开始检查是否已存在...")

        exists_info = _check_file_id_exists(file_id, collection_name, es_father_index, es_fine_index)

        # 如果 Qdrant 或 ES 任一存在，则跳过上传
        if exists_info["qdrant_exists"] or exists_info["es_father_exists"] or exists_info["es_fine_exists"]:
            logger.warning(f"[去重] file_id={file_id} 已存在数据，跳过上传")
            return {
                "code": 200,
                "message": f"file_id={file_id} 已存在，跳过上传",
                "data": {
                    "filename": filename,
                    "target": target,
                    "status": "skipped",
                    "reason": "file_id already exists",
                    "exists_in": {
                        "qdrant": exists_info["qdrant_exists"],
                        "es_father": exists_info["es_father_exists"],
                        "es_fine": exists_info["es_fine_exists"]
                    }
                }
            }

        logger.info(f"[去重] file_id={file_id} 不存在，继续上传流程")
    elif file_id and target == "graph":
        logger.info(f"[去重] target=graph，跳过 Qdrant/ES 去重检查 (file_id={file_id})")

    # 准备本地临时文件路径
    temp_upload_save_dir = None   # 直接上传文件时保存的临时目录
    temp_download_dir = None      # URL 下载时的临时目录
    local_file_path = None
    extracted_time = ""

    if not file and file_url:
        # 从 URL 下载文件
        temp_download_dir = TEMP_UPLOAD_DIR / f"url_dl_{hashlib.md5(file_url.encode()).hexdigest()[:8]}"
        temp_download_dir.mkdir(parents=True, exist_ok=True)
        try:
            local_file_path, filename = await _download_file_from_url(file_url, str(temp_download_dir), filename)
            # doc_name 仅作为显示名/入库名，不覆盖 filename（保留后缀用于格式检测）
            if not doc_name:
                doc_name = filename
            logger.info(f"[统一上传] URL 下载完成: {filename}, doc_name={doc_name}")
        except Exception as e:
            logger.error(f"[统一上传] URL 下载失败: {e}")
            return {"code": 500, "message": f"URL 下载失败: {str(e)}"}
    elif file and not local_file_path:
        # 直接上传的文件，先保存到临时目录供两路管线使用
        task_id = hashlib.md5(f"{filename}_{time.time()}".encode()).hexdigest()[:12]
        temp_upload_save_dir = TEMP_UPLOAD_DIR / f"upload_{task_id}"
        temp_upload_save_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = temp_upload_save_dir / filename
        try:
            with open(tmp_file, "wb") as f:
                content = await file.read()
                f.write(content)
            local_file_path = str(tmp_file)
            logger.info(f"[统一上传] 文件已保存到临时目录: {local_file_path}")
        except Exception as e:
            logger.error(f"[统一上传] 保存上传文件失败: {e}")
            return {"code": 500, "message": f"保存上传文件失败: {str(e)}"}

    # 校验：filename 必须有后缀，否则管线无法检测格式
    if not Path(filename).suffix:
        # 清理临时文件
        if temp_upload_save_dir and temp_upload_save_dir.exists():
            try: shutil.rmtree(temp_upload_save_dir)
            except Exception: pass
        if temp_download_dir and temp_download_dir.exists():
            try: shutil.rmtree(temp_download_dir)
            except Exception: pass
        return {
            "code": 400,
            "message": f"文件名无后缀，无法检测格式: {filename}。"
                       f"请确保 file_url 返回的文件名、Content-Disposition 或上传的 file 带有后缀（如 .pdf/.docx），"
                       f"或在 doc_name 中包含后缀（如 doc_name=xxx.pdf）",
        }

    # ─── txt/图片 → PDF 转换 ──────────────────────────────────────────────
    # 将 txt 和图片格式统一转为 PDF，使后续 deepdoc/mineru 管线都能处理
    original_filename_for_log = filename
    if local_file_path and Path(filename).suffix.lower() in CONVERTIBLE_TO_PDF_EXTENSIONS:
        try:
            logger.info(f"[统一上传] 检测到可转换格式 {Path(filename).suffix.lower()}，开始转为 PDF: {original_filename_for_log}")
            converted_pdf_path = _convert_to_pdf(local_file_path, filename)
            local_file_path = converted_pdf_path
            filename = Path(filename).stem + ".pdf"
            logger.info(f"[统一上传] 格式转换完成，新文件名: {filename}")
        except Exception as e:
            logger.error(f"[统一上传] 格式转换失败: {e}")
            return {"code": 500, "message": f"文件转 PDF 失败: {str(e)}"}

    # 提取文档时间
    if local_file_path:
        try:
            extracted_time = extract_document_time(local_file_path, filename) or ""
            if extracted_time:
                logger.info(f"[统一上传] 提取到文档时间: {extracted_time}")
        except Exception as e:
            logger.warning(f"[统一上传] 时间提取失败: {e}")

    # 在线程池中并行执行两路流程：
    # 路径 B: deepdoc 解析 + Qdrant 入库 + 知识图谱
    # 路径 A: mineru 解析 + ES 导入
    try:
        async def _run_pipelines():
            deepdoc_task = asyncio.to_thread(
                _deepdoc_pipeline_worker,
                file, filename, source_url, auto_chunk,
                need_qdrant, enable_graph_rag, graph_workspace,
                file_id, doc_name, local_file_path,
                es_father_index, es_fine_index,
                collection_name,
                file_directory, extracted_time,
            )
            mineru_task = asyncio.to_thread(
                _mineru_pipeline_worker,
                filename, need_es,
                doc_name, rebuild_es, import_father, import_fine,
                file_id, es_father_index, es_fine_index,
                local_file_path,
                file_directory, extracted_time,
                collection_name,
            )
            return await asyncio.gather(deepdoc_task, mineru_task, return_exceptions=True)

        pipeline_results = await _run_pipelines()
        result = {}
        for r in pipeline_results:
            if isinstance(r, Exception):
                logger.error(f"[统一上传] 管线执行异常: {r}")
                result["error"] = str(r)
            elif isinstance(r, dict):
                result.update(r)
    finally:
        # 清理直接上传文件的临时目录
        if temp_upload_save_dir and temp_upload_save_dir.exists():
            try:
                shutil.rmtree(temp_upload_save_dir)
            except Exception:
                pass
        # 清理 URL 下载的临时目录
        if temp_download_dir and temp_download_dir.exists():
            try:
                shutil.rmtree(temp_download_dir)
            except Exception:
                pass

    return {
        "code": 200,
        "message": f"处理完成，目标: {target}",
        "data": result,
    }


def _process_single_unified(
        file: UploadFile, filename: str, target: str,
        source_url: str, auto_chunk: bool, need_qdrant: bool, need_es: bool,
        file_id: str, doc_name: str, rebuild_es: bool, import_father: bool, import_fine: bool,
        enable_graph_rag: bool = False, graph_workspace: str = DEFAULT_GRAPH_WORKSPACE,
        local_file_path: str = None,
        es_father_index: str = "", es_fine_index: str = "",
        collection_name: str = "",
        file_directory: str = "", extracted_time: str = "",
) -> dict:
    """统一处理单文件上传（同步，在线程池中运行）

    根据 target 自动选择解析引擎：
    - need_qdrant=True → deepdoc 解析 → 切块 → 向量入库 Qdrant
    - need_es=True     → mineru 解析 → 切块 → 导入 ES
    - 两者都 True      → 依次执行 deepdoc→Qdrant 和 mineru→ES
    - enable_graph_rag → deepdoc 解析后索引段落文本到知识图谱

    file_id: 文件ID，同时用于 Qdrant 向量库和 ES 存储关联
    local_file_path: URL 下载时的本地文件路径（优先级高于 file 上传）
    file_directory: 文件目录，保存到 Qdrant payload 和 ES 索引中
    extracted_time: 文档时间，保存到 Qdrant payload 和 ES 索引中
    """
    result = {"filename": filename, "target": target}

    # 保存上传文件
    suffix = Path(filename).suffix.lower()
    stem = doc_name if doc_name else Path(filename).stem
    es_doc_name = doc_name if doc_name else filename  # ES doc_name 含后缀

    task_id = hashlib.md5(f"{filename}_{time.time()}".encode()).hexdigest()[:12]
    upload_dir = TEMP_UPLOAD_DIR / task_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = upload_dir / filename

    if local_file_path and os.path.isfile(local_file_path):
        # URL 下载的文件，直接复制过来
        shutil.copy2(local_file_path, str(tmp_file))
        logger.info(f"[统一上传] 使用 URL 下载文件: {local_file_path}")
    elif file:
        with open(tmp_file, "wb") as f:
            f.write(file.file.read())
    else:
        return {"filename": filename, "target": target, "status": "error",
                "error": "无文件数据：file 和 file_url 均未提供"}

    # 提取文档时间（如果未传入 extracted_time）
    if not extracted_time:
        try:
            extracted_time = extract_document_time(str(tmp_file), filename) or ""
            if extracted_time:
                logger.info(f"[统一上传] 提取到文档时间: {extracted_time}")
        except Exception as e:
            logger.warning(f"[统一上传] 时间提取失败: {e}")

    if file_directory:
        logger.info(f"[统一上传] 文件目录: {file_directory}")
    if extracted_time:
        result["extracted_time"] = extracted_time
    if file_directory:
        result["file_directory"] = file_directory

    try:
        # ─── 检查各引擎是否支持当前文件格式 ─────────────────────────────
        suffix_lower = Path(filename).suffix.lower()
        deepdoc_supported = suffix_lower in DEEPDOC_SUPPORTED_EXTENSIONS
        mineru_supported = suffix_lower in MINERU_ALLOWED_SUFFIXES

        # ─── 两路顺序执行（已在 run_in_executor 线程池中，不再嵌套 asyncio.run + to_thread 避免死锁）──
        # deepdoc 管线
        deepdoc_result = _deepdoc_pipeline_worker(
            file, filename, source_url, auto_chunk,
            need_qdrant, enable_graph_rag, graph_workspace,
            file_id, doc_name, str(tmp_file),
            es_father_index, es_fine_index,
            collection_name,
            file_directory, extracted_time,
        )
        if isinstance(deepdoc_result, Exception):
            logger.error(f"[上传] deepdoc 管线执行异常: {deepdoc_result}")
            result["error"] = str(deepdoc_result)
        elif isinstance(deepdoc_result, dict):
            result.update(deepdoc_result)

        # mineru 管线
        mineru_result = _mineru_pipeline_worker(
            filename, need_es,
            doc_name, rebuild_es, import_father, import_fine,
            file_id, es_father_index, es_fine_index,
            str(tmp_file),
            file_directory, extracted_time,
            collection_name,
        )
        if isinstance(mineru_result, Exception):
            logger.error(f"[上传] mineru 管线执行异常: {mineru_result}")
            result["error"] = str(mineru_result)
        elif isinstance(mineru_result, dict):
            result.update(mineru_result)

        result["status"] = "ok"
        return result

    finally:
        # 清理临时上传目录
        try:
            if upload_dir.exists():
                shutil.rmtree(upload_dir)
        except Exception:
            pass


def _import_deepdoc_chunks_to_es(chunked_dir: str, doc_name: str, rebuild: bool = False) -> dict:
    """将 deepdoc 切块结果导入 ES

    deepdoc 切块输出格式：
      chunked_dir/ 下有 chunked_{name}_{ext}_{hash}.json 文件
      每个 JSON 内含 {"chunks": [{"index", "title", "content", "summary", "char_count", "token_count", ...}]}

    需要转换为 import_father_to_es / import_fine_to_es 期望的格式。
    """
    from routers.mineru_es import import_father_to_es, import_fine_to_es

    result = {"status": "ok"}

    if not chunked_dir or not os.path.isdir(chunked_dir):
        result["status"] = "error"
        result["error"] = f"切块目录不存在: {chunked_dir}"
        return result

    # 读取 deepdoc 切块结果 JSON 文件
    all_chunks = []
    for fname in sorted(os.listdir(chunked_dir)):
        if not fname.startswith("chunked_") or not fname.endswith(".json"):
            continue
        fpath = os.path.join(chunked_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            chunks = data.get("chunks", [])
            logger.info(f"[deepdoc→ES] 读取 {fname}: {len(chunks)} 个 chunk")
            all_chunks.extend(chunks)
        except Exception as e:
            logger.warning(f"[deepdoc→ES] 读取失败 {fname}: {e}")

    if not all_chunks:
        result["status"] = "warning"
        result["message"] = "未找到 deepdoc 切块数据"
        return result

    # ── 构造 father_chunks（import_father_to_es 期望的格式）──
    father_chunks = []
    for c in all_chunks:
        father_chunks.append({
            "chunk_id": f"{doc_name}_father_{c['index']}",
            "doc_name": doc_name,
            "merge_type": c.get("title", ""),
            "title_count": 1 if c.get("title") else 0,
            "total_token_count": c.get("token_count", 0),
            "total_char_count": c.get("char_count", 0),
            "summary": c.get("summary", ""),
            "content_text": c.get("content", ""),
            "content_struct": [],
            "create_time": int(time.time()),
        })

    # ── 构造 fine_chunks（按 ~3000 字符拆分 father 内容）──
    FINE_MAX_CHARS = 3000
    fine_chunks = []
    global_idx = 0
    for fc in father_chunks:
        content = fc["content_text"]
        father_id = fc["chunk_id"]
        local_idx = 0
        for start in range(0, max(len(content), 1), FINE_MAX_CHARS):
            segment = content[start:start + FINE_MAX_CHARS]
            if not segment.strip():
                continue
            fine_chunks.append({
                "fine_chunk_id": f"{doc_name}_fine_{global_idx}",
                "doc_name": doc_name,
                "father_chunk_id": father_id,
                "fine_global_index": global_idx,
                "fine_local_index": local_idx,
                "target_length": FINE_MAX_CHARS,
                "actual_length": len(segment),
                "content": segment,
            })
            global_idx += 1
            local_idx += 1

    logger.info(f"[deepdoc→ES] 构造 father={len(father_chunks)}, fine={len(fine_chunks)}")

    # ── 导入 ES ──
    if father_chunks:
        try:
            es_result = import_father_to_es(father_chunks, rebuild=rebuild)
            result["father_imported"] = es_result.get("imported", 0)
        except Exception as e:
            logger.error(f"[deepdoc→ES] 父块导入失败: {e}")
            result["father_error"] = str(e)

    if fine_chunks:
        try:
            es_result = import_fine_to_es(fine_chunks, rebuild=False)
            result["fine_imported"] = es_result.get("imported", 0)
        except Exception as e:
            logger.error(f"[deepdoc→ES] 子块导入失败: {e}")
            result["fine_error"] = str(e)

    return result


# ─── 批量上传 ───────────────────────────────────────────────────────────────────

@router.post("/upload_batch", summary="统一批量上传（ES + Qdrant + 知识图谱）")
async def upload_batch(
        files: List[Any] = File(default=[], description="多个上传文件（与 file_urls 二选一）"),
        file_urls: str = Form(default="", description="文件 URL 列表 (JSON 数组，不传 files 时从 URL 下载)"),
        target: str = Form("both", description="存储目标: es / qdrant / both（默认两者都传）"),
        # deepdoc 专用参数
        source_urls: str = Form(default="", description="[deepdoc] 文件来源 URL 列表 (JSON 数组)"),
        auto_chunk: bool = Form(True, description="是否自动切块"),
        file_ids: str = Form(default="", description="文件ID列表 (JSON 数组)"),
        # mineru 专用参数
        doc_names: str = Form(default="", description="[mineru] 文档名称列表 (JSON 数组)"),
        rebuild_es: bool = Form(False, description="是否重建 ES 索引"),
        import_father: bool = Form(True, description="是否导入父块到 ES"),
        import_fine: bool = Form(True, description="是否导入子块到 ES"),
        es_father_index: str = Form(default="", description="自定义 ES 父块索引名，支持逗号分隔传入多个（不传则使用默认配置）"),
        es_fine_index: str = Form(default="", description="自定义 ES 子块索引名，支持逗号分隔传入多个（不传则使用默认配置）"),
        # 知识图谱参数
        enable_graph_rag: bool = Form(True, description="是否将 deepdoc 解析内容索引到知识图谱"),
        graph_workspace: str = Form(DEFAULT_GRAPH_WORKSPACE, description="知识图谱工作区名称，支持逗号分隔传入多个"),
        # Qdrant collection 参数
        collection_name: str = Form(default="", description=f"Qdrant collection 名称，支持逗号分隔传入多个库（不传则使用配置默认值: {QDRANT_COLLECTION_NAME}）"),
        # 文件目录参数（支持 JSON 数组，每个文件独立目录；或单个值应用于所有文件）
        file_directory: str = Form(default="", description="文件目录（JSON 数组或单值，保存到 Qdrant payload 和 ES 索引中）"),
):
    """
    统一批量上传接口，支持上传文件或通过 URL 下载：

    **files 和 file_urls 二选一**：
    - 传了 files → 直接使用上传的文件
    - 没传 files 且传了 file_urls → 从 URL 下载文件后处理

    **target 参数**（存储目标，默认 both）：
    - `both`: deepdoc→Qdrant + mineru→ES（默认）
    - `qdrant`: 只使用 deepdoc 解析并导入 Qdrant 向量库
    - `es`: 只使用 mineru 解析并导入 ES
    - `graph`: 仅使用 deepdoc 解析并索引到知识图谱，不写入 Qdrant 和 ES

    **知识图谱**（默认启用）：
    - `enable_graph_rag=True`: 将 deepdoc 解析后的段落文本索引到 LightRAG
    - `graph_workspace`: 知识图谱工作区名称（默认 "policies"）

    **请求示例：**

    方式1 - 上传多个文件：
    ```bash
    curl -X POST "http://host:port/api/doc-upload/upload_batch" \\
      -F "files=@report1.pdf" \\
      -F "files=@report2.docx" \\
      -F "target=both" \\
      -F 'file_ids=["id001","id002"]' \\
      -F 'doc_names=["报告1.pdf","报告2.docx"]'
    ```

    方式2 - 通过 URL 下载：
    ```bash
    curl -X POST "http://host:port/api/doc-upload/upload_batch" \\
      -F 'file_urls=["http://example.com/a.pdf","http://example.com/b.docx"]' \\
      -F "target=es" \\
      -F 'file_ids=["id001","id002"]'
    ```

    方式3 - 混合（上传 + URL 同时）：
    ```bash
    curl -X POST "http://host:port/api/doc-upload/upload_batch" \\
      -F "files=@local.pdf" \\
      -F 'file_urls=["http://example.com/remote.docx"]' \\
      -F "target=both" \\
      -F "enable_graph_rag=true"
    ```
    """
    # 校验：files 和 file_urls 至少传一个
    if not files and not file_urls:
        return {"code": 400, "message": "files 和 file_urls 至少传一个"}

    logger.info(f"[统一批量上传] files={len(files) if files else 0}, "
                f"file_urls={bool(file_urls)}, target={target}, graph_rag={enable_graph_rag}, collection={collection_name or '默认'}")

    # 参数校验
    err = _validate_target(target)
    if err:
        return {"code": 400, "message": err}

    # # mineru 先检查服务状态（线程池执行，避免阻塞事件循环）
    # need_mineru = target in ("es", "both")
    # if need_mineru:
    #     loop = asyncio.get_event_loop()
    #     health = await loop.run_in_executor(None, mineru_check_health)
    #     if not health.get("available"):
    #         logger.warning(f"[批量上传] doc_chunk_service 不可用: {health.get('error')}")
    #         return {"code": 503, "message": f"doc_chunk_service 不可用: {health.get('error')}"}
    #
    # # 知识图谱服务检查
    # if enable_graph_rag:
    #     if not graph_rag_is_available():
    #         logger.warning(f"[批量上传] LightRAG 知识图谱服务不可用")
    #         return {"code": 503, "message": "LightRAG 知识图谱服务不可用"}

    need_qdrant = target in ("qdrant", "both")
    need_es = target in ("es", "both")

    # ── 构建统一任务列表 ──────────────────────────────────────────────
    # 解析列表参数（支持 JSON 数组和逗号分隔的普通字符串）
    def _parse_list_param(value: str) -> list:
        """解析列表参数，支持 JSON 数组或逗号分隔的字符串"""
        if not value:
            return []
        try:
            result = json.loads(value)
            return result if isinstance(result, list) else [result]
        except json.JSONDecodeError:
            # 非 JSON 格式，按逗号分隔
            return [item.strip() for item in value.split(",") if item.strip()]

    url_list = _parse_list_param(source_urls)
    file_id_list = _parse_list_param(file_ids)
    name_list = _parse_list_param(doc_names)
    download_url_list = _parse_list_param(file_urls)
    # file_directory 支持 JSON 数组（每个文件独立目录）或单值
    file_directory_list = _parse_list_param(file_directory)

    # ─── 去重逻辑：上传前检查 file_id 是否已存在（与单文件上传一致） ───────────
    # target="graph" 时跳过 Qdrant/ES 去重检查，因为不写入这两个存储
    skipped_file_ids = set()
    if file_id_list and target != "graph":
        logger.info(f"[批量去重] 检测到 {len(file_id_list)} 个 file_id, 开始检查是否已存在...")

        for idx, fid in enumerate(file_id_list):
            if not fid:
                continue

            exists_info = _check_file_id_exists(fid, collection_name, es_father_index, es_fine_index)

            if exists_info["qdrant_exists"] or exists_info["es_father_exists"] or exists_info["es_fine_exists"]:
                logger.warning(f"[批量去重] file_id={fid} 已存在数据，跳过该文件")
                skipped_file_ids.add(fid)
            else:
                logger.info(f"[批量去重] file_id={fid} 不存在，继续上传流程")
    elif file_id_list and target == "graph":
        logger.info(f"[批量去重] target=graph，跳过 Qdrant/ES 去重检查 ({len(file_id_list)} 个 file_id)")

    # 构建 file_tasks: [{"local_path": ..., "filename": ..., "source_url": ..., "file_id": ..., "doc_name": ...}]
    file_tasks = []
    temp_dirs = []  # 用于清理临时目录
    idx = 0

    # 处理上传的文件（跳过 Swagger UI 发送的字符串占位符）
    if files:
        for file in files:
            # Swagger UI 可能发送字符串而非 UploadFile，跳过
            if not hasattr(file, "file"):
                logger.info(f"[批量上传] 跳过非文件项: {file}")
                continue
            filename = file.filename or f"document_{idx}"
            task_id = hashlib.md5(f"{filename}_{time.time()}_{idx}".encode()).hexdigest()[:12]
            upload_dir = TEMP_UPLOAD_DIR / task_id
            upload_dir.mkdir(parents=True, exist_ok=True)
            temp_dirs.append(upload_dir)

            tmp_file = upload_dir / filename
            with open(tmp_file, "wb") as f:
                f.write(file.file.read())

            file_tasks.append({
                "local_path": str(tmp_file),
                "filename": filename,
                "source_url": url_list[idx] if idx < len(url_list) else "",
                "file_id": file_id_list[idx] if file_id_list and idx < len(file_id_list) else "",
                "doc_name": name_list[idx] if name_list and idx < len(name_list) else "",
                "file_directory": file_directory_list[idx] if file_directory_list and idx < len(file_directory_list) else (file_directory_list[0] if file_directory_list and len(file_directory_list) == 1 else ""),
            })
            idx += 1

    # 处理 URL 下载
    if download_url_list:
        for url in download_url_list:
            filename = _extract_filename_from_url(url)
            if "." not in filename:
                filename = "downloaded_file"

            task_id = hashlib.md5(f"{filename}_{time.time()}_{idx}".encode()).hexdigest()[:12]
            download_dir = TEMP_UPLOAD_DIR / f"url_dl_{task_id}"
            download_dir.mkdir(parents=True, exist_ok=True)
            temp_dirs.append(download_dir)

            try:
                local_path, filename = await _download_file_from_url(url, str(download_dir), filename)
                # doc_name 仅作为显示名/入库名，不覆盖 filename（保留后缀用于格式检测）
                task_doc_name = name_list[idx] if name_list and idx < len(name_list) and name_list[idx] else ""
                if not task_doc_name:
                    task_doc_name = filename
                file_tasks.append({
                    "local_path": local_path,
                    "filename": filename,
                    "source_url": url,
                    "file_id": file_id_list[idx] if file_id_list and idx < len(file_id_list) else "",
                    "doc_name": task_doc_name,
                    "file_directory": file_directory_list[idx] if file_directory_list and idx < len(file_directory_list) else (file_directory_list[0] if len(file_directory_list) == 1 else ""),
                })
                logger.info(f"[批量上传] URL 下载完成: {filename}, doc_name={task_doc_name}")
            except Exception as e:
                logger.error(f"[批量上传] URL 下载失败: {url} - {e}")
                # 失败的不阻塞其他文件
            idx += 1

    if not file_tasks:
        return {"code": 400, "message": "没有可处理的文件（上传或 URL 下载均失败）"}

    # ─── 过滤掉 file_id 已存在的文件（跳过处理） ─────────────────────────────
    if skipped_file_ids:
        original_count = len(file_tasks)
        file_tasks = [t for t in file_tasks if not t.get("file_id") or t["file_id"] not in skipped_file_ids]
        skipped_count = original_count - len(file_tasks)
        logger.info(f"[批量去重] 共跳过 {skipped_count} 个已存在文件，剩余 {len(file_tasks)} 个待处理")

    if not file_tasks:
        return {
            "code": 200,
            "message": "所有文件 file_id 已存在，全部跳过",
            "data": {
                "total": original_count if skipped_file_ids else 0,
                "skipped": skipped_count,
                "success": 0,
                "failed": 0,
                "results": [],
                "skipped_file_ids": list(skipped_file_ids)
            }
        }

    # 在线程池中执行耗时操作
    loop = asyncio.get_event_loop()

    try:
        result = await loop.run_in_executor(
            None,
            _process_batch_unified,
            file_tasks, target,
            auto_chunk, need_qdrant, need_es,
            rebuild_es, import_father, import_fine,
            enable_graph_rag, graph_workspace,
            es_father_index, es_fine_index,
            collection_name,
        )
    finally:
        # 清理临时目录
        for temp_dir in temp_dirs:
            try:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
            except Exception:
                pass

    return {
        "code": 200,
        "message": f"批量处理完成，目标: {target}（{result.get('success', 0)} 成功, {result.get('failed', 0)} 失败）",
        "data": result,
    }


def _process_batch_unified(
        file_tasks: List[dict], target: str,
        auto_chunk: bool, need_qdrant: bool, need_es: bool,
        rebuild_es: bool, import_father: bool, import_fine: bool,
        enable_graph_rag: bool = True, graph_workspace: str = DEFAULT_GRAPH_WORKSPACE,
        es_father_index: str = "", es_fine_index: str = "",
        collection_name: str = "",
) -> dict:
    """统一处理批量上传（同步，在线程池中运行）

    file_tasks: 任务列表，每项包含:
        - local_path: 本地文件路径（已保存或已下载）
        - filename: 文件名
        - source_url: 文件来源 URL
        - file_id: 文件 ID
        - doc_name: 文档名称
        - file_directory: 文件目录
    """

    if not file_tasks:
        return {"total": 0, "success": 0, "failed": 0, "results": [], "message": "没有可处理的有效文件"}

    # 逐个处理
    results = []
    success = 0
    failed = 0

    for idx, info in enumerate(file_tasks):
        filename = info["filename"]
        # 按引擎检查格式支持
        suffix_lower = Path(filename).suffix.lower()

        # 文件名无后缀 → 直接报错
        if not suffix_lower:
            logger.error(f"[批量上传] 文件名无后缀，无法检测格式，跳过: {filename}")
            results.append({"filename": filename, "status": "error",
                            "error": f"文件名无后缀，无法检测格式: {filename}"})
            failed += 1
            continue

        # ─── txt/图片 → PDF 转换（与单文件上传逻辑一致）───
        if suffix_lower in CONVERTIBLE_TO_PDF_EXTENSIONS:
            try:
                logger.info(f"[批量上传] 检测到可转换格式 {suffix_lower}，开始转为 PDF: {filename}")
                converted_path = _convert_to_pdf(info["local_path"], filename)
                info["local_path"] = converted_path
                filename = Path(filename).stem + ".pdf"
                suffix_lower = ".pdf"
                logger.info(f"[批量上传] 格式转换完成，新文件名: {filename}")
            except Exception as conv_err:
                logger.error(f"[批量上传] 格式转换失败: {filename} - {conv_err}")
                results.append({"filename": filename, "status": "error",
                                "error": f"文件转 PDF 失败: {str(conv_err)}"})
                failed += 1
                continue

        deepdoc_supported = suffix_lower in DEEPDOC_SUPPORTED_EXTENSIONS
        mineru_supported = suffix_lower in MINERU_ALLOWED_SUFFIXES

        if need_qdrant and not deepdoc_supported:
            logger.warning(f"[批量上传] deepdoc 不支持格式 {suffix_lower}，跳过: {filename}")
        if need_es and not mineru_supported:
            logger.warning(f"[批量上传] mineru 不支持格式 {suffix_lower}，跳过: {filename}")
        if not deepdoc_supported and not mineru_supported:
            logger.warning(f"[批量上传] 无引擎支持格式 {suffix_lower}，跳过: {filename}")
            continue

        logger.info(f"[批量上传] 处理文件 [{idx+1}/{len(file_tasks)}]: {filename}")
        try:
            # 为每个文件创建独立的批次目录
            batch_dir = _make_batch_dir() if auto_chunk else None

            # 复用单文件处理逻辑
            result = _process_single_file_internal(
                info["local_path"], filename, target,
                info.get("source_url", ""), auto_chunk, need_qdrant, need_es,
                info.get("file_id", ""), info.get("doc_name", ""), batch_dir,
                rebuild_es and idx == 0,  # 只在第一个文件时重建索引
                import_father, import_fine,
                enable_graph_rag, graph_workspace,
                es_father_index, es_fine_index,
                collection_name,
                info.get("file_directory", ""),
                )
            result["status"] = "ok"
            results.append(result)
            success += 1
        except Exception as e:
            logger.error(f"[批量上传] 处理失败: {filename} - {e}")
            results.append({"filename": filename, "status": "error", "error": str(e)})
            failed += 1

    logger.info(f"[批量上传] 全部完成: 成功={success}, 失败={failed}")
    return {"total": len(file_tasks), "success": success, "failed": failed, "results": results}


def _process_single_file_internal(
        tmp_file: str, filename: str, target: str,
        source_url: str, auto_chunk: bool, need_qdrant: bool, need_es: bool,
        file_id: str, doc_name: str, batch_dir: str,
        rebuild_es: bool, import_father: bool, import_fine: bool,
        enable_graph_rag: bool = False, graph_workspace: str = DEFAULT_GRAPH_WORKSPACE,
        es_father_index: str = "", es_fine_index: str = "",
        collection_name: str = "",
        file_directory: str = "",
) -> dict:
    """内部方法：处理单个文件（批量上传复用）

    与单文件上传 _process_single_unified 保持一致的容错逻辑：
    - deepdoc 失败不影响 mineru 流程
    - 每步都有日志和异常捕获

    file_id: 文件ID，同时用于 Qdrant 向量库和 ES 存储关联
    file_directory: 文件目录，保存到 Qdrant payload 和 ES 索引中
    """
    result = {"filename": filename, "target": target}
    stem = doc_name if doc_name else Path(filename).stem
    es_doc_name = doc_name if doc_name else filename  # ES doc_name 含后缀

    # 提取文档时间
    extracted_time = ""
    try:
        extracted_time = extract_document_time(tmp_file, filename) or ""
        if extracted_time:
            logger.info(f"[批量上传] 提取到文档时间: {extracted_time}")
    except Exception as e:
        logger.warning(f"[批量上传] 时间提取失败: {e}")

    if file_directory:
        logger.info(f"[批量上传] 文件目录: {file_directory}")
    if extracted_time:
        result["extracted_time"] = extracted_time
    if file_directory:
        result["file_directory"] = file_directory

    # ─── 检查各引擎是否支持当前文件格式 ─────────────────────────────────
    suffix_lower = Path(filename).suffix.lower()
    deepdoc_supported = suffix_lower in DEEPDOC_SUPPORTED_EXTENSIONS
    mineru_supported = suffix_lower in MINERU_ALLOWED_SUFFIXES

    # ─── 两路顺序执行（已在 run_in_executor 线程池中，不再嵌套 asyncio.run + to_thread 避免死锁）──
    # deepdoc 管线
    deepdoc_result = _deepdoc_pipeline_worker(
        None, filename, source_url, auto_chunk,
        need_qdrant, enable_graph_rag, graph_workspace,
        file_id, doc_name, tmp_file,
        es_father_index, es_fine_index,
        collection_name,
        file_directory, extracted_time,
    )
    if isinstance(deepdoc_result, Exception):
        logger.error(f"[批量上传] deepdoc 管线执行异常: {deepdoc_result}")
        result["error"] = str(deepdoc_result)
    elif isinstance(deepdoc_result, dict):
        result.update(deepdoc_result)

    # mineru 管线
    mineru_result = _mineru_pipeline_worker(
        filename, need_es,
        doc_name, rebuild_es, import_father, import_fine,
        file_id, es_father_index, es_fine_index,
        tmp_file,
        file_directory, extracted_time,
    )
    if isinstance(mineru_result, Exception):
        logger.error(f"[批量上传] mineru 管线执行异常: {mineru_result}")
        result["error"] = str(mineru_result)
    elif isinstance(mineru_result, dict):
        result.update(mineru_result)

    return result


# ─── 按 file_id 删除接口 ────────────────────────────────────────────────────────────

def _get_doc_name_from_qdrant(file_id: str, collection_name: str = "") -> str:
    """从 Qdrant 中查询 file_id 对应的 doc_name（用于知识图谱删除）

    collection_name 支持逗号分隔传入多个 collection，任一查到即返回。

    Returns:
        doc_name 字符串，未找到返回空字符串
    """
    if not file_id:
        return ""
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import get_full_collection_name

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)

        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )

        doc_name = ""
        for coll in _parse_collection_names(collection_name):
            target_collection = get_full_collection_name(coll)
            try:
                results = client.scroll(
                    collection_name=target_collection,
                    scroll_filter=query_filter,
                    limit=1,
                    with_payload=True,
                )
                if results and results[0]:
                    payload = results[0][0].payload or {}
                    doc_name = payload.get("doc_name", "") or payload.get("_source_file", "")
                    if doc_name:
                        break  # 任一 collection 查到即可
            except Exception as e:
                logger.warning(f"[删除接口] 从 Qdrant collection '{target_collection}' 查询 doc_name 失败 (file_id={file_id}): {e}")

        client.close()
        return doc_name
    except Exception as e:
        logger.warning(f"[删除接口] 从 Qdrant 查询 doc_name 失败 (file_id={file_id}): {e}")
    return ""


def _delete_mineru_qdrant_by_file_id(file_id: str, collection_name: str = "") -> dict:
    """根据 file_id 从 Qdrant mineru collection 中删除数据

    mineru 向量入库时每个 base 使用两个 collection:
      - {base}_father_mineru_{dim}
      - {base}_fine_mineru_{dim}

    collection_name 支持逗号分隔传入多个 base 名称，逐个删除。

    Returns:
        {"father_deleted": N, "fine_deleted": N, "details": [...], ...}
    """
    if not file_id:
        return {"father_deleted": 0, "fine_deleted": 0, "father_error": None, "fine_error": None, "details": []}

    result = {"father_deleted": 0, "fine_deleted": 0, "father_error": None, "fine_error": None, "details": []}
    father_errors = []
    fine_errors = []

    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from rag.embed.api_semantic_qdrant import _init_backend, _VEC_DIM as _unused_vec_dim
        import rag.embed.api_semantic_qdrant as _qdrant_module

        # 确保维度已初始化
        _init_backend()
        _vec_dim = _qdrant_module._VEC_DIM

        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)

        query_filter = Filter(
            must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))]
        )

        # 多 base collection：逐个删除对应的 father/fine mineru collection
        bases = [b for b in _parse_collection_names(collection_name) if b] or [QDRANT_COLLECTION_NAME]
        for _base in bases:
            base_detail = {"base_collection": _base, "father_deleted": 0, "fine_deleted": 0}

            # 删除 father_mineru collection
            father_col = f"{_base}_father_mineru_{_vec_dim}"
            try:
                count_result = client.count(
                    collection_name=father_col, count_filter=query_filter, exact=True
                )
                if count_result.count > 0:
                    client.delete(
                        collection_name=father_col,
                        points_selector=query_filter,
                        wait=True,
                    )
                    base_detail["father_deleted"] = count_result.count
                    result["father_deleted"] += count_result.count
                    logger.info(f"[删除接口] Qdrant mineru 父块删除 {count_result.count} 条 (file_id={file_id}, collection={father_col})")
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "Not Found" in err_str:
                    logger.info(f"[删除接口] Qdrant mineru 父块 collection '{father_col}' 不存在，跳过")
                else:
                    logger.warning(f"[删除接口] Qdrant mineru 父块删除失败 (file_id={file_id}, collection={father_col}): {e}")
                    father_errors.append(f"{father_col}: {e}")
                    base_detail["father_error"] = str(e)

            # 删除 fine_mineru collection
            fine_col = f"{_base}_fine_mineru_{_vec_dim}"
            try:
                count_result = client.count(
                    collection_name=fine_col, count_filter=query_filter, exact=True
                )
                if count_result.count > 0:
                    client.delete(
                        collection_name=fine_col,
                        points_selector=query_filter,
                        wait=True,
                    )
                    base_detail["fine_deleted"] = count_result.count
                    result["fine_deleted"] += count_result.count
                    logger.info(f"[删除接口] Qdrant mineru 子块删除 {count_result.count} 条 (file_id={file_id}, collection={fine_col})")
            except Exception as e:
                err_str = str(e)
                if "404" in err_str or "Not Found" in err_str:
                    logger.info(f"[删除接口] Qdrant mineru 子块 collection '{fine_col}' 不存在，跳过")
                else:
                    logger.warning(f"[删除接口] Qdrant mineru 子块删除失败 (file_id={file_id}, collection={fine_col}): {e}")
                    fine_errors.append(f"{fine_col}: {e}")
                    base_detail["fine_error"] = str(e)

            result["details"].append(base_detail)

        client.close()
    except Exception as e:
        logger.error(f"[删除接口] Qdrant mineru 删除失败 (file_id={file_id}): {e}")
        father_errors.append(str(e))

    result["father_error"] = "; ".join(father_errors) if father_errors else None
    result["fine_error"] = "; ".join(fine_errors) if fine_errors else None
    return result


@router.delete("/delete-by-file-id", summary="根据 file_id 删除 ES/Qdrant/知识图谱数据")
async def delete_by_file_id(
        file_id: str = Form(default="", description="文件ID（Form 方式）"),
        file_id_query: str = Query(default="", alias="file_id", description="文件ID（Query 方式）"),
        collection_name: str = Form(default="", description=f"Qdrant collection 名称，支持逗号分隔；会自动合并配置全量库（默认: {QDRANT_COLLECTION_NAME}）"),
        es_father_index: str = Form(default="", description="自定义 ES 父块索引名，支持逗号分隔；会自动合并配置全量索引"),
        es_fine_index: str = Form(default="", description="自定义 ES 子块索引名，支持逗号分隔；会自动合并配置全量索引"),
        enable_graph_rag: bool = Form(default=True, description="是否同时删除知识图谱中的数据"),
        graph_workspace: str = Form(default=DEFAULT_GRAPH_WORKSPACE, description="知识图谱工作区名称，支持逗号分隔；会自动合并配置全量工作区"),
        file_path: str = Form(default="", description="知识图谱中的文件路径（需与索引时一致；不传则自动从 Qdrant 查询 doc_name）"),
):
    """
    根据 file_id 删除 ES、Qdrant 和知识图谱中对应的 chunk 数据。

    **与上传对称的多库删除**：传入的库名会与 service_config 配置的全量库名
    （ALL_QDRANT_COLLECTIONS / ALL_ES_FATHER_INDICES / ALL_ES_FINE_INDICES / ALL_GRAPH_WORKSPACES）
    合并去重后逐个删除，确保上传时同步写入的所有库都能被清理。

    **删除范围：**
    - **Qdrant deepdoc collection**：通过 file_id 过滤删除所有匹配的 point（遍历全部合并后的 collection）
    - **Qdrant mineru collection**：每个 base 同时删除 father/fine mineru collection 中的对应数据
    - **ES 父块索引**：通过 delete_by_query 删除 file_id 匹配的文档（遍历全部合并后的索引对）
    - **ES 子块索引**：同上
    - **知识图谱（可选）**：通过 file_path 删除对应的文档及其孤立实体（遍历全部合并后的 workspace）

    **知识图谱删除说明：**
    - 知识图谱按 file_path 删除，需要与索引时传入的 file_path 一致
    - 若不传 file_path，会自动从 Qdrant 中查询 doc_name 作为 file_path
    - 若自动查询也找不到，知识图谱删除将跳过

    **请求示例：**
    ```bash
    curl -X DELETE "http://host:port/api/doc-upload/delete-by-file-id" \\
      -F "file_id=doc_001" \\
      -F "enable_graph_rag=true" \\
      -F "graph_workspace=policies_all"
    ```
    """
    # Query 和 Form 都支持 file_id，优先用 Form，Form 为空则取 Query
    file_id = file_id or file_id_query
    if not file_id:
        return {"code": 400, "message": "file_id 不能为空"}

    # ─── 合并 API 参数与 service_config 全量库名，去重（与上传对称）───────────
    # 上传时同步写入了配置里的所有库，删除时也要遍历所有库，确保不残留
    collection_name = _merge_dedup(collection_name, ALL_QDRANT_COLLECTIONS)
    es_father_index = _merge_dedup(es_father_index, ALL_ES_FATHER_INDICES)
    es_fine_index = _merge_dedup(es_fine_index, ALL_ES_FINE_INDICES)
    graph_workspace = _merge_dedup(graph_workspace, ALL_GRAPH_WORKSPACES)

    logger.info(f"[删除接口] 开始删除 file_id={file_id}, graph_rag={enable_graph_rag}")
    logger.info(f"[删除接口] 合并后删除库: Qdrant=[{collection_name}], "
                f"ES_father=[{es_father_index}], ES_fine=[{es_fine_index}], "
                f"Graph=[{graph_workspace}]")

    delete_result = {
        "file_id": file_id,
        "qdrant_deepdoc": {"status": "skipped", "deleted": 0},
        "qdrant_mineru": {"status": "skipped", "father_deleted": 0, "fine_deleted": 0},
        "es_father": {"status": "skipped", "deleted": 0},
        "es_fine": {"status": "skipped", "deleted": 0},
        "graph_rag": {"status": "skipped", "message": "未启用"},
    }

    # ─── 1. 知识图谱删除（先执行，因为后续 Qdrant 删除后无法查询 doc_name）───
    if enable_graph_rag:
        try:
            graph_file_path = file_path
            if not graph_file_path:
                # 自动从 Qdrant 查询 doc_name 作为 file_path（遍历合并后的全部 collection）
                graph_file_path = _get_doc_name_from_qdrant(file_id, collection_name)
                if graph_file_path:
                    logger.info(f"[删除接口] 自动从 Qdrant 查询到 doc_name={graph_file_path}，用于知识图谱删除")
                else:
                    logger.warning(f"[删除接口] 无法从 Qdrant 查询到 doc_name，知识图谱删除将跳过 (file_id={file_id})")

            if graph_file_path:
                from rag.graph_rag.graph_rag_client import delete_document as graph_delete_document
                loop = asyncio.get_event_loop()

                # 遍历合并后的全部 workspace，逐个删除
                graph_workspaces = _parse_collection_names(graph_workspace)
                all_graph_details = []
                total_graph_deleted = 0
                for ws in graph_workspaces:
                    ws_label = ws or DEFAULT_GRAPH_WORKSPACE
                    try:
                        graph_result = await loop.run_in_executor(
                            None,
                            graph_delete_document,
                            ws_label,
                            graph_file_path,
                        )
                        graph_status = graph_result.get("status", "unknown")
                        graph_deleted = graph_result.get("deleted_count", 0)
                        ws_success = graph_status in ("success", "partial", "not_found")
                        total_graph_deleted += graph_deleted
                        all_graph_details.append({
                            "workspace": ws_label,
                            "status": "success" if ws_success else "failure",
                            "graph_status": graph_status,
                            "deleted_count": graph_deleted,
                            "message": graph_result.get("message", ""),
                        })
                        logger.info(f"[删除接口] 知识图谱删除完成: workspace={ws_label}, status={graph_status}, deleted={graph_deleted}")
                    except Exception as ws_err:
                        logger.error(f"[删除接口] 知识图谱删除失败: workspace={ws_label} (file_id={file_id}): {ws_err}")
                        all_graph_details.append({"workspace": ws_label, "status": "failure", "message": str(ws_err)})

                delete_result["graph_rag"] = {
                    "status": "failure" if all_graph_details and all(
                        d.get("status") == "failure" for d in all_graph_details) else "success",
                    "deleted_count": total_graph_deleted,
                    "file_path": graph_file_path,
                    "workspaces": len(all_graph_details),
                    "details": all_graph_details,
                }
            else:
                delete_result["graph_rag"] = {
                    "status": "skipped",
                    "message": "未提供 file_path 且无法从 Qdrant 自动查询到 doc_name",
                }
        except Exception as e:
            logger.error(f"[删除接口] 知识图谱删除失败 (file_id={file_id}): {e}")
            delete_result["graph_rag"] = {"status": "failure", "message": str(e)}

    # ─── 2. Qdrant deepdoc collection 删除 ────────────────────────────────────
    try:
        loop = asyncio.get_event_loop()
        qdrant_result = await loop.run_in_executor(
            None, _delete_qdrant_by_file_id, file_id, collection_name
        )
        if qdrant_result.get("error"):
            delete_result["qdrant_deepdoc"] = {
                "status": "failure",
                "deleted": qdrant_result.get("deleted", 0),
                "message": qdrant_result["error"],
                "details": qdrant_result.get("details", []),
            }
        else:
            delete_result["qdrant_deepdoc"] = {
                "status": "success",
                "deleted": qdrant_result.get("deleted", 0),
                "details": qdrant_result.get("details", []),
            }
        logger.info(f"[删除接口] Qdrant deepdoc 删除完成: {qdrant_result.get('deleted', 0)} 条 (file_id={file_id})")
    except Exception as e:
        logger.error(f"[删除接口] Qdrant deepdoc 删除失败 (file_id={file_id}): {e}")
        delete_result["qdrant_deepdoc"] = {"status": "failure", "message": str(e)}

    # ─── 3. Qdrant mineru collection 删除 ─────────────────────────────────────
    try:
        loop = asyncio.get_event_loop()
        mineru_result = await loop.run_in_executor(
            None, _delete_mineru_qdrant_by_file_id, file_id, collection_name
        )
        if mineru_result.get("father_error") or mineru_result.get("fine_error"):
            delete_result["qdrant_mineru"] = {
                "status": "failure",
                "father_deleted": mineru_result.get("father_deleted", 0),
                "fine_deleted": mineru_result.get("fine_deleted", 0),
                "message": mineru_result.get("father_error") or mineru_result.get("fine_error"),
                "details": mineru_result.get("details", []),
            }
        else:
            delete_result["qdrant_mineru"] = {
                "status": "success",
                "father_deleted": mineru_result.get("father_deleted", 0),
                "fine_deleted": mineru_result.get("fine_deleted", 0),
                "details": mineru_result.get("details", []),
            }
        logger.info(f"[删除接口] Qdrant mineru 删除完成: father={mineru_result.get('father_deleted', 0)}, "
                    f"fine={mineru_result.get('fine_deleted', 0)} (file_id={file_id})")
    except Exception as e:
        logger.error(f"[删除接口] Qdrant mineru 删除失败 (file_id={file_id}): {e}")
        delete_result["qdrant_mineru"] = {"status": "failure", "message": str(e)}

    # ─── 4. ES 父块 + 子块删除 ────────────────────────────────────────────────
    try:
        loop = asyncio.get_event_loop()
        es_result = await loop.run_in_executor(
            None, _delete_es_by_file_id, file_id, es_father_index, es_fine_index
        )
        if es_result.get("father_error") or es_result.get("fine_error"):
            delete_result["es_father"] = {
                "status": "failure" if es_result.get("father_error") else "success",
                "deleted": es_result.get("father_deleted", 0),
                "details": es_result.get("details", []),
            }
            if es_result.get("father_error"):
                delete_result["es_father"]["message"] = es_result["father_error"]
            delete_result["es_fine"] = {
                "status": "failure" if es_result.get("fine_error") else "success",
                "deleted": es_result.get("fine_deleted", 0),
                "details": es_result.get("details", []),
            }
            if es_result.get("fine_error"):
                delete_result["es_fine"]["message"] = es_result["fine_error"]
        else:
            delete_result["es_father"] = {
                "status": "success",
                "deleted": es_result.get("father_deleted", 0),
                "details": es_result.get("details", []),
            }
            delete_result["es_fine"] = {
                "status": "success",
                "deleted": es_result.get("fine_deleted", 0),
                "details": es_result.get("details", []),
            }
        logger.info(f"[删除接口] ES 删除完成: father={es_result.get('father_deleted', 0)}, "
                    f"fine={es_result.get('fine_deleted', 0)} (file_id={file_id})")
    except Exception as e:
        logger.error(f"[删除接口] ES 删除失败 (file_id={file_id}): {e}")
        delete_result["es_father"] = {"status": "failure", "message": str(e)}
        delete_result["es_fine"] = {"status": "failure", "message": str(e)}

    total_deleted = (
            delete_result["qdrant_deepdoc"].get("deleted", 0)
            + delete_result["qdrant_mineru"].get("father_deleted", 0)
            + delete_result["qdrant_mineru"].get("fine_deleted", 0)
            + delete_result["es_father"].get("deleted", 0)
            + delete_result["es_fine"].get("deleted", 0)
    )

    logger.info(f"[删除接口] 全部删除完成 (file_id={file_id}), 总计删除 {total_deleted} 条")

    return {
        "code": 200,
        "message": f"删除完成，file_id={file_id}，共删除 {total_deleted} 条记录",
        "data": delete_result,
    }


# ─── 辅助接口 ───────────────────────────────────────────────────────────────────

@router.get("/health", summary="统一上传健康检查")
async def health_check():
    """检查各解析引擎的服务状态"""
    mineru_health = {}
    try:
        mineru_health = mineru_check_health()
    except Exception as e:
        mineru_health = {"available": False, "error": str(e)}

    graph_rag_available = False
    try:
        graph_rag_available = graph_rag_is_available()
    except Exception:
        pass

    return {
        "code": 200,
        "data": {
            "status": "ok",
            "supported_targets": sorted(VALID_TARGETS),
            "target_parser_mapping": {
                "qdrant": "deepdoc（本地解析 → 切块 → 向量入库）",
                "es": "mineru（远程解析切块 → ES 导入）",
                "both": "deepdoc→Qdrant + mineru→ES",
                "graph": "deepdoc 解析 → 仅索引知识图谱（不写入 Qdrant/ES）",
            },
            "deepdoc": {
                "supported_formats": sorted(DEEPDOC_SUPPORTED_EXTENSIONS),
            },
            "mineru": {
                "doc_chunk_service": mineru_health,
                "supported_formats": sorted(MINERU_ALLOWED_SUFFIXES),
            },
            "convertible_to_pdf": {
                "formats": sorted(CONVERTIBLE_TO_PDF_EXTENSIONS),
                "description": "这些格式上传后会自动转为 PDF 再处理",
            },
            "graph_rag": {
                "available": graph_rag_available,
                "default_workspace": DEFAULT_GRAPH_WORKSPACE,
            },
        },
    }


@router.get("/supported-formats", summary="获取支持的文件格式")
async def get_supported_formats():
    """获取两种解析引擎支持的文件格式"""
    return {
        "code": 200,
        "data": {
            "deepdoc": sorted(DEEPDOC_SUPPORTED_EXTENSIONS),
            "mineru": sorted(MINERU_ALLOWED_SUFFIXES),
            "convertible_to_pdf": {
                "formats": sorted(CONVERTIBLE_TO_PDF_EXTENSIONS),
                "description": "这些格式上传后会自动转为 PDF 再处理",
            },
            "targets": sorted(VALID_TARGETS),
            "target_parser_mapping": {
                "qdrant": "deepdoc",
                "es": "mineru",
                "both": "deepdoc→Qdrant + mineru→ES",
                "graph": "deepdoc → 仅知识图谱",
            },
        },
    }
