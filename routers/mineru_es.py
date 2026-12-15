"""
知识中台 - MinerU 文档解析 + ES 导入路由

功能：
    1. 上传文件 → 调用 doc_chunk_service (7003) 解析并分块
    2. 将分块结果保存到 rag/category_chunk/temp
    3. 将父块 / 子块导入本地 Elasticsearch（复用 rag/es 下的导入方法）

依赖：
    - doc_chunk_service 服务已在 7003 端口运行
    - MinerU 解析服务已在 8000 端口运行
    - Elasticsearch 服务已在 9200 端口运行
    - 向量嵌入服务 (bge-m3) 已在 7002 端口运行
"""

import os
import json
import time
import shutil
import hashlib
import zipfile
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Optional

import requests
from fastapi import APIRouter, UploadFile, File, Form, Query
from fastapi.responses import JSONResponse
from elasticsearch import Elasticsearch

from config.service_config import ES_HOST, ES_FATHER_INDEX, ES_FINE_INDEX, ZMDMS_UPLOAD_URL, ZMDMS_LOGIN_URL, ZMDMS_LOGIN_USERNAME, ZMDMS_LOGIN_PASSWORD

# 复用 rag/es 下的导入方法
from rag.es.es_father_import import (
    INDEX_MAPPING as FATHER_INDEX_MAPPING,
    create_index as es_create_index,
    bulk_import as es_bulk_import,
    build_content_text,
    strip_html_tags,
    safe_strip,
)
from rag.es.es_fine_import import INDEX_MAPPING as FINE_INDEX_MAPPING

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/mineru-es", tags=["MinerU解析+ES导入"])

# ===================== 【配置区】 =====================

# doc_chunk_service 接口地址
CHUNK_SERVICE_URL = "http://10.20.2.11:7003"
PARSE_AND_CHUNK_URL = f"{CHUNK_SERVICE_URL}/parse_and_chunk"
HEALTH_URL = f"{CHUNK_SERVICE_URL}/health"

# 解析结果保存目录
_BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_OUTPUT_DIR = _BASE_DIR / "rag" / "category_chunk" / "temp"

# ES 索引名（从统一配置导入）
FATHER_INDEX = ES_FATHER_INDEX
FINE_INDEX = ES_FINE_INDEX

# 向量模型配置
VECTOR_DIM = 1024
VLLM_BASE_URL = "http://10.20.2.11:7002/v1"
VLLM_API_KEY = "EMPTY"
EMBED_MODEL = "bge-m3"
EMBED_BATCH_SIZE = 8
MAX_CHARS_FATHER = 5000
MAX_CHARS_FINE = 3000

# 支持的文件格式
ALLOWED_SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx", ".doc", ".ppt", ".xls"}

# 图片文件后缀
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".tiff", ".tif"}

# 请求超时（秒）
REQUEST_TIMEOUT = 3600

# 健康检查重试配置
HEALTH_CHECK_TIMEOUT = 3600  # 单次请求超时时间
HEALTH_CHECK_RETRIES = 3   # 最大重试次数
HEALTH_CHECK_INTERVAL = 5  # 重试间隔（秒）

# 是否重建索引（每次导入时先删除再创建）
REBUILD_INDEX = False


# ===================== 【客户端初始化（懒加载）】 =====================

_es_client: Optional[Elasticsearch] = None


def get_es_client() -> Elasticsearch:
    global _es_client
    if _es_client is None:
        _es_client = Elasticsearch([ES_HOST], request_timeout=120)
    return _es_client


# ===================== 【工具函数（strip_html_tags / safe_strip / build_content_text 复用 es_father_import）】 =====================


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """批量生成向量嵌入（使用 requests 直接调用 OpenAI 兼容接口）"""
    url = f"{VLLM_BASE_URL}/embeddings"
    payload = {"model": EMBED_MODEL, "input": texts}
    headers = {"Authorization": f"Bearer {VLLM_API_KEY}", "Content-Type": "application/json"}
    logger.info(f"[嵌入] 请求 {len(texts)} 条文本，url={url}, model={EMBED_MODEL}")
    resp = requests.post(url, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    vectors = [item["embedding"] for item in data["data"]]
    logger.info(f"[嵌入] 成功，返回 {len(vectors)} 个向量，维度={len(vectors[0]) if vectors else 0}")
    return vectors


# ===================== 【阶段1：调用 doc_chunk_service 解析分块】 =====================

def check_service_health() -> dict:
    """检查 doc_chunk_service 服务状态（支持重试）"""
    last_error = ""
    
    for attempt in range(1, HEALTH_CHECK_RETRIES + 1):
        try:
            logger.info(f"[健康检查] 第 {attempt}/{HEALTH_CHECK_RETRIES} 次尝试，超时={HEALTH_CHECK_TIMEOUT}s")
            resp = requests.get(HEALTH_URL, timeout=HEALTH_CHECK_TIMEOUT)
            if resp.status_code == 200:
                logger.info(f"[健康检查] 成功（第 {attempt} 次）")
                return {"available": True, "info": resp.json()}
            else:
                last_error = f"HTTP {resp.status_code}"
                logger.warning(f"[健康检查] 第 {attempt} 次返回 {last_error}")
        except requests.exceptions.Timeout:
            last_error = f"请求超时({HEALTH_CHECK_TIMEOUT}s)"
            logger.warning(f"[健康检查] 第 {attempt} 次超时")
        except requests.exceptions.ConnectionError:
            last_error = f"无法连接到 {CHUNK_SERVICE_URL}"
            logger.warning(f"[健康检查] 第 {attempt} 次连接失败")
        except Exception as e:
            last_error = str(e)
            logger.warning(f"[健康检查] 第 {attempt} 次异常: {e}")
        
        # 非最后一次时等待后重试
        if attempt < HEALTH_CHECK_RETRIES:
            logger.info(f"[健康检查] {HEALTH_CHECK_INTERVAL}s 后重试...")
            time.sleep(HEALTH_CHECK_INTERVAL)
    
    # 所有重试均失败
    logger.error(f"[健康检查] 全部 {HEALTH_CHECK_RETRIES} 次尝试失败: {last_error}")
    return {"available": False, "error": last_error}


def call_parse_and_chunk(file_path: str, output_dir: str) -> dict:
    """
    调用 /parse_and_chunk 接口，上传文件并保存返回的分块结果

    返回：
        dict，含 father_chunk 数、fine_chunk 数等统计信息
    """
    filename = os.path.basename(file_path)
    stem = Path(filename).stem

    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"[MinerU解析] 开始处理：{filename}")
    logger.info(f"[MinerU解析] 请求地址：{PARSE_AND_CHUNK_URL}")
    logger.info(f"[MinerU解析] 请求参数：filename={filename}, output_dir={output_dir}, timeout={REQUEST_TIMEOUT}s")
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    logger.info(f"[MinerU解析] 文件大小：{file_size_mb:.2f} MB")

    start_time = time.time()
    with open(file_path, "rb") as f:
        files = {"file": (filename, f)}
        data = {"output_dir": output_dir}
        logger.info(f"[MinerU解析] 发送 POST 请求: files={{'file': ('{filename}', <file>)}}, data=")
        resp = requests.post(
            PARSE_AND_CHUNK_URL,
            files=files,
            # data=data,
            timeout=REQUEST_TIMEOUT,
        )

    elapsed = time.time() - start_time
    logger.info(f"[MinerU解析] 响应：status={resp.status_code}, size={len(resp.content) / 1024:.2f} KB, 耗时={elapsed:.2f}s")

    if resp.status_code != 200:
        logger.info(f"[MinerU解析] 请求失败: status={resp.status_code}, url={PARSE_AND_CHUNK_URL}")
        raise RuntimeError(f"接口错误 {resp.status_code}: {resp.text[:500]}")

    father_chunks = int(resp.headers.get("X-Father-Chunks", 0))
    fine_chunks = int(resp.headers.get("X-Fine-Chunks", 0))

    # 保存 zip 并解压
    zip_filename = f"{stem}_chunks.zip"
    temp_zip = os.path.join(output_dir, zip_filename)
    with open(temp_zip, "wb") as f:
        f.write(resp.content)

    with zipfile.ZipFile(temp_zip, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    os.remove(temp_zip)

    stats = {
        "filename": filename,
        "output_dir": output_dir,
        "father_chunks": father_chunks,
        "fine_chunks": fine_chunks,
        "elapsed_seconds": round(elapsed, 2),
    }
    logger.info(f"[MinerU解析] 完成：{filename}，父块={father_chunks}，子块={fine_chunks}，耗时={elapsed:.2f}s")
    return stats


# ===================== 【阶段2：加载分块数据】 =====================

# build_content_text / strip_html_tags / safe_strip 均复用 es_father_import 导入


def load_father_chunks(doc_dir: str, doc_name: str, file_id: str = "",
                       file_directory: str = "", extracted_time: str = "") -> List[Dict]:
    """从指定文档目录加载所有父块"""
    chunks = []
    father_dir = os.path.join(doc_dir, "father_chunk")
    if not os.path.isdir(father_dir):
        return chunks

    for fname in sorted(os.listdir(father_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(father_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            summary_node = data[0]
            content_text = ""
            content_struct = []
            for elem in data[1:]:
                etype = elem.get("type", "")
                if etype == "chunk_text":
                    content_text = elem.get("content", "")
                else:
                    content_struct.append(elem)

            if not content_text:
                content_text = summary_node.get("content_text", "") or build_content_text(content_struct)

            # 图片相对路径 → 绝对路径
            for elem in content_struct:
                if elem.get("type") == "image" and elem.get("image_source"):
                    rel_path = elem["image_source"]
                    abs_path = os.path.abspath(os.path.join(doc_dir, rel_path))
                    elem["image_source"] = abs_path

            chunk_id = fname.replace(".json", "")
            chunks.append({
                "chunk_id": chunk_id,
                "doc_name": doc_name,
                "file_id": file_id,
                "file_directory": file_directory,
                "extracted_time": extracted_time,
                "merge_type": summary_node.get("merge_type", ""),
                "title_count": summary_node.get("title_count", 0),
                "total_token_count": summary_node.get("total_token_count", 0),
                "total_char_count": summary_node.get("total_char_count", 0),
                "summary": summary_node.get("content", ""),
                "content_text": content_text,
                "content_struct": content_struct,
                "create_time": int(time.time()),
            })
        except Exception as e:
            logger.warning(f"[加载父块] 读取失败 {fpath}: {e}")

    return chunks


def load_fine_chunks(doc_dir: str, doc_name: str, file_id: str = "",
                     file_directory: str = "", extracted_time: str = "") -> List[Dict]:
    """从指定文档目录加载所有子块"""
    chunks = []
    fine_dir = os.path.join(doc_dir, "fine_chunk")
    if not os.path.isdir(fine_dir):
        return chunks

    for fname in sorted(os.listdir(fine_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(fine_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            content = ""
            if isinstance(data, dict):
                content = data.get("content", "")
                if not content and "chunks" in data:
                    for chunk in data["chunks"]:
                        if chunk.get("type") == "chunk_meta":
                            content = chunk.get("content", "")
                            break

            fine_id = data.get("fine_chunk_id") or fname.replace(".json", "")
            father_id = data.get("father_chunk_id", "unknown")
            global_idx = data.get("fine_global_index", 0)
            local_idx = data.get("fine_local_index", 0)
            target_len = data.get("target_length", 0)
            actual_len = data.get("actual_length", len(content))

            chunks.append({
                "fine_chunk_id": fine_id,
                "doc_name": doc_name,
                "file_id": file_id,
                "file_directory": file_directory,
                "extracted_time": extracted_time,
                "father_chunk_id": str(father_id),
                "fine_global_index": global_idx,
                "fine_local_index": local_idx,
                "target_length": target_len,
                "actual_length": actual_len,
                "content": content,
            })
        except Exception as e:
            logger.warning(f"[加载子块] 读取失败 {fpath}: {e}")

    return chunks


# ===================== 【阶段3：向量生成 + ES 导入（复用 es_father_import 的 create_index / bulk_import）】 =====================


def import_father_to_es(father_chunks: List[Dict], rebuild: bool = False, es_father_index: str = "") -> dict:
    """生成向量并批量导入父块到 ES（复用 es_father_import.bulk_import）
    
    es_father_index: 自定义 ES 索引名，为空则使用默认配置
    """
    if not father_chunks:
        return {"imported": 0, "message": "无父块数据"}

    father_idx = es_father_index or FATHER_INDEX
    es = get_es_client()
    es_create_index(es, index_name=father_idx, mapping=FATHER_INDEX_MAPPING, force=rebuild)

    # 生成向量
    logger.info(f"[ES父块] 开始生成向量，共 {len(father_chunks)} 条")
    for i in range(0, len(father_chunks), EMBED_BATCH_SIZE):
        batch = father_chunks[i:i + EMBED_BATCH_SIZE]
        texts = []
        for c in batch:
            full_text = c["doc_name"] + "\n" + c["summary"] + "\n" + c["content_text"]
            if len(full_text) > MAX_CHARS_FATHER:
                full_text = full_text[:MAX_CHARS_FATHER]
            texts.append(full_text)
        try:
            vectors = get_embeddings(texts)
            for c, vec in zip(batch, vectors):
                c["content_vector"] = vec
        except Exception as e:
            logger.warning(f"[ES父块] 批次 {i} 批量向量失败，逐条重试：{e}")
            for idx, c in enumerate(batch):
                try:
                    vec = get_embeddings([texts[idx][:MAX_CHARS_FATHER]])[0]
                    c["content_vector"] = vec
                except Exception as e2:
                    logger.error(f"[ES父块] {c['doc_name']}/{c['chunk_id']} 向量失败：{e2}")
                    c["content_vector"] = [0.0] * VECTOR_DIM

    # 复用 es_father_import.bulk_import
    success = es_bulk_import(es, father_chunks, index_name=father_idx)
    logger.info(f"[ES父块] 导入完成：成功 {success} 条，索引={father_idx}")
    return {"imported": success, "index": father_idx}


def import_fine_to_es(fine_chunks: List[Dict], rebuild: bool = False, es_fine_index: str = "") -> dict:
    """生成向量并批量导入子块到 ES
    
    es_fine_index: 自定义 ES 索引名，为空则使用默认配置
    """
    if not fine_chunks:
        return {"imported": 0, "message": "无子块数据"}

    fine_idx = es_fine_index or FINE_INDEX
    es = get_es_client()
    es_create_index(es, index_name=fine_idx, mapping=FINE_INDEX_MAPPING, force=rebuild)

    # 生成向量 + 批量导入
    total = len(fine_chunks)
    logger.info(f"[ES子块] 开始生成向量并导入，共 {total} 条")

    for i in range(0, total, EMBED_BATCH_SIZE):
        batch = fine_chunks[i:i + EMBED_BATCH_SIZE]
        texts = [c["content"][:MAX_CHARS_FINE] for c in batch]

        try:
            vectors = get_embeddings(texts)
        except Exception as e:
            logger.warning(f"[ES子块] 批次 {i} 向量失败，逐条重试：{e}")
            vectors = []
            for t in texts:
                try:
                    vectors.append(get_embeddings([t[:MAX_CHARS_FINE]])[0])
                except Exception:
                    vectors.append([0.0] * VECTOR_DIM)

        bulk_body = []
        for j, c in enumerate(batch):
            doc_id = f"{c['doc_name']}_{c['father_chunk_id']}_{c['fine_local_index']}"
            doc = {
                **c,
                "content_vector": vectors[j],
                "create_time": int(time.time()),
            }
            bulk_body.append({"index": {"_id": doc_id}})
            bulk_body.append(doc)

        resp = es.bulk(index=fine_idx, body=bulk_body)
        if resp.get("errors"):
            logger.warning(f"[ES子块] 批次 {i} 有错误")

    es.indices.refresh(index=fine_idx)
    count = es.count(index=fine_idx)["count"]
    logger.info(f"[ES子块] 导入完成，索引={fine_idx}，共 {count} 条")
    return {"imported": total, "index": fine_idx, "total_in_index": count}


def login_to_zmdms(login_url: str = "", username: str = "", password: str = "") -> str:
    """
    调用 /api/auth/login 接口获取认证 token。

    返回：
        token 字符串，失败返回空字符串
    """
    if not login_url:
        login_url = ZMDMS_LOGIN_URL
    if not username:
        username = ZMDMS_LOGIN_USERNAME
    if not password:
        password = ZMDMS_LOGIN_PASSWORD

    try:
        resp = requests.post(
            login_url,
            json={"username": username, "password": password},
            timeout=30,
        )
        if resp.status_code != 200:
            msg = f"[登录] 失败: HTTP {resp.status_code}"
            logger.error(msg)
            print(msg)
            logger.error(f"[登录] 请求URL: {login_url}")
            print(f"[登录] 请求URL: {login_url}")
            logger.error(f"[登录] 完整响应: {resp.text}")
            print(f"[登录] 完整响应: {resp.text}")
            return ""

        data = resp.json()
        # 兼容多种响应格式
        token = (
            data.get("data", {}).get("token", "")
            or data.get("data", {}).get("access_token", "")
            or data.get("token", "")
            or data.get("access_token", "")
            or ""
        )
        if token:
            logger.info(f"[登录] 成功，获取 token（前20字符）: {token[:20]}...")
        else:
            msg = f"[登录] 响应中无 token 字段: {data}"
            logger.error(msg)
            print(msg)
        return token

    except Exception as e:
        logger.warning(f"[登录] 连接失败: {e}")
        return ""


def upload_images_to_zmdms(output_dir: str, upload_url: str = "", token: str = "") -> dict:
    """
    扫描 output_dir/images 目录，将所有图片上传到 zmdms 的 /file-manage/upload 接口，
    并将返回的 link（追加 ?response-content-type=image/jpeg）保存到同名 .txt 文件中。

    参数：
        output_dir: 文档解析输出目录（如 rag/category_chunk/temp/文档名）
        upload_url: 上传接口地址（默认使用 service_config 中的配置）
        token: 认证 token（为空时自动调用登录接口获取）

    返回：
        {"total": N, "success": N, "skipped": N, "failed": N, "details": [...]}
    """
    if not upload_url:
        upload_url = ZMDMS_UPLOAD_URL

    # 无 token 时自动登录获取
    if not token:
        token = login_to_zmdms()
        if not token:
            logger.error("[图片上传] 登录失败，无法获取 token，将不带 Authorization 头继续上传")

    # 构建请求头（模拟 Knife4j 网关请求，避免被路由到 MinIO）
    headers = {
        "knife4j-gateway-code": "ROOT",
        "Request-Origion": "Knife4j",
        "Referer": upload_url.rsplit("/", 2)[0] + "/doc.html",
    }
    if token:
        headers["Authorization"] = token

    images_dir = os.path.join(output_dir, "images")
    result = {"total": 0, "success": 0, "skipped": 0, "failed": 0, "details": []}

    if not os.path.isdir(images_dir):
        logger.info(f"[图片上传] 无 images 目录，跳过: {images_dir}")
        return result

    # 收集所有图片文件
    image_files = []
    for root, dirs, files in os.walk(images_dir):
        for fname in sorted(files):
            ext = Path(fname).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                image_files.append(os.path.join(root, fname))

    if not image_files:
        logger.info(f"[图片上传] images 目录中无图片文件: {images_dir}")
        return result

    logger.info(f"[图片上传] 开始处理 {len(image_files)} 张图片，上传地址: {upload_url}")

    for img_path in image_files:
        result["total"] += 1
        img_name = os.path.basename(img_path)
        txt_path = os.path.splitext(img_path)[0] + ".txt"

        # 已有 .txt 文件则跳过
        if os.path.isfile(txt_path):
            logger.info(f"[图片上传] 跳过（已有 txt）: {img_name}")
            result["skipped"] += 1
            continue

        try:
            with open(img_path, "rb") as f:
                files = {"file": (img_name, f)}
                resp = requests.post(upload_url, files=files, headers=headers, timeout=30)

            if resp.status_code != 200:
                msg = f"[图片上传] 失败 {img_name}: HTTP {resp.status_code}"
                logger.error(msg)
                print(msg)
                logger.error(f"[图片上传] 请求URL: {upload_url}")
                print(f"[图片上传] 请求URL: {upload_url}")
                logger.error(f"[图片上传] 请求头: {headers}")
                print(f"[图片上传] 请求头: {headers}")
                logger.error(f"[图片上传] 完整响应: {resp.text}")
                print(f"[图片上传] 完整响应: {resp.text}")
                result["failed"] += 1
                result["details"].append({"file": img_name, "error": f"HTTP {resp.status_code}"})
                continue

            data = resp.json()
            if not data.get("success"):
                msg = f"[图片上传] 失败 {img_name}: {data.get('msg', '未知错误')}"
                logger.error(msg)
                print(msg)
                logger.error(f"[图片上传] 完整响应: {data}")
                print(f"[图片上传] 完整响应: {data}")
                result["failed"] += 1
                result["details"].append({"file": img_name, "error": data.get("msg", "未知错误")})
                continue

            link = (data.get("data") or {}).get("link", "")
            if not link:
                msg = f"[图片上传] 失败 {img_name}: 响应中无 link 字段"
                logger.error(msg)
                print(msg)
                logger.error(f"[图片上传] 完整响应: {data}")
                print(f"[图片上传] 完整响应: {data}")
                result["failed"] += 1
                result["details"].append({"file": img_name, "error": "无 link 字段"})
                continue

            # 追加查询参数并保存到同名 txt
            final_url = f"{link}?response-content-type=image/jpeg"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(final_url)

            result["success"] += 1
            result["details"].append({"file": img_name, "url": final_url})
            logger.info(f"[图片上传] 成功 {img_name} -> {final_url}")

        except Exception as e:
            logger.warning(f"[图片上传] 失败 {img_name}: {e}")
            result["failed"] += 1
            result["details"].append({"file": img_name, "error": str(e)})

    logger.info(f"[图片上传] 完成: 总计={result['total']}, 成功={result['success']}, 跳过={result['skipped']}, 失败={result['failed']}")
    return result


# ===================== 【核心流程：解析 → 保存 → 导入 ES】 =====================


def process_file_and_import(
    file_path: str,
    stem: str,
    output_dir: str,
    rebuild_es: bool = False,
    import_father: bool = True,
    import_fine: bool = True,
    file_id: str = "",
    es_father_index: str = "",
    es_fine_index: str = "",
    file_directory: str = "",
    extracted_time: str = "",
) -> dict:
    """
    完整流程：解析 → 保存 → 加载 → 向量生成 → ES 导入

    参数：
        file_id: 文件ID，用于关联向量库和ES中的数据
        es_father_index: 自定义 ES 父块索引名，为空则使用默认配置
        es_fine_index: 自定义 ES 子块索引名，为空则使用默认配置

    返回：
        包含 parse_info、father_import_info、fine_import_info 的结果字典
    """
    result = {"filename": os.path.basename(file_path), "stem": stem}

    # 阶段1：解析分块
    try:
        logger.info(f"[流程] 开始解析分块：{os.path.basename(file_path)}")
        parse_info = call_parse_and_chunk(file_path, output_dir)
        result["parse_info"] = parse_info
    except Exception as e:
        result["parse_info"] = {"status": "error", "error": str(e)}
        logger.info(f"[流程] 解析失败：{e}")
        return result

    # 阶段2：加载分块数据
    father_chunks = load_father_chunks(output_dir, stem, file_id=file_id,
                                       file_directory=file_directory,
                                       extracted_time=extracted_time) if import_father else []
    fine_chunks = load_fine_chunks(output_dir, stem, file_id=file_id,
                                   file_directory=file_directory,
                                   extracted_time=extracted_time) if import_fine else []
    result["loaded_father"] = len(father_chunks)
    result["loaded_fine"] = len(fine_chunks)
    logger.info(f"[流程] 加载完成：父块={len(father_chunks)}，子块={len(fine_chunks)}")

    # 阶段3：导入 ES
    if import_father and father_chunks:
        try:
            logger.info(f"[流程] 开始导入父块到ES：{len(father_chunks)} 条")
            result["father_import_info"] = import_father_to_es(father_chunks, rebuild=rebuild_es, es_father_index=es_father_index)
        except Exception as e:
            logger.info(f"[流程] 父块导入ES失败：{e}")
            result["father_import_info"] = {"status": "error", "error": str(e)}

    if import_fine and fine_chunks:
        try:
            logger.info(f"[流程] 开始导入子块到ES：{len(fine_chunks)} 条")
            result["fine_import_info"] = import_fine_to_es(fine_chunks, rebuild=rebuild_es, es_fine_index=es_fine_index)
        except Exception as e:
            logger.info(f"[流程] 子块导入ES失败：{e}")
            result["fine_import_info"] = {"status": "error", "error": str(e)}

    # 阶段4：自动上传图片到 zmdms
    try:
        logger.info(f"[流程] 开始上传图片到 zmdms：{os.path.basename(file_path)}")
        result["image_upload_info"] = upload_images_to_zmdms(output_dir)
    except Exception as e:
        logger.info(f"[流程] 图片上传失败（不影响主流程）：{e}")
        result["image_upload_info"] = {"status": "error", "error": str(e)}

    return result


# ===================== 【路由接口】 =====================

@router.post("/parse_and_import", summary="上传文件 → MinerU解析 → 导入ES")
async def parse_and_import(
    file: UploadFile = File(..., description="上传的文件"),
    doc_name: str = Form("", description="文档名称（可选，用于输出目录名，不传则从文件名提取）"),
    rebuild_es: bool = Form(False, description="是否重建ES索引（删除旧数据后重新导入）"),
    import_father: bool = Form(True, description="是否导入父块"),
    import_fine: bool = Form(True, description="是否导入子块"),
):
    """
    上传文件并处理，同步返回结果。
    使用 run_in_executor 在线程池中执行耗时操作，不阻塞其他请求。
    """
    filename = file.filename or "document"
    suffix = Path(filename).suffix.lower()
    # 目录名用无后缀的 stem，ES doc_name 用含后缀的完整文件名
    dir_stem = doc_name if doc_name else Path(filename).stem
    es_doc_name = doc_name if doc_name else filename

    if suffix not in ALLOWED_SUFFIXES:
        return {"code": 400, "message": f"不支持的文件格式: {suffix}", "supported": sorted(ALLOWED_SUFFIXES)}

    # 快速检查服务状态（不阻塞）
    health = check_service_health()
    if not health.get("available"):
        return {"code": 503, "message": f"doc_chunk_service 不可用: {health.get('error')}"}

    # 保存上传文件
    upload_id = hashlib.md5(f"{dir_stem}_{time.time()}".encode()).hexdigest()[:12]
    upload_dir = TEMP_OUTPUT_DIR / "uploads" / upload_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = f"{upload_id}{suffix}"
    tmp_file = upload_dir / safe_filename
    output_dir = str(TEMP_OUTPUT_DIR / dir_stem)

    with open(tmp_file, "wb") as f:
        f.write(await file.read())

    # 在线程池中执行耗时操作，不阻塞事件循环
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        process_file_and_import,
        str(tmp_file),
        es_doc_name,
        output_dir,
        rebuild_es,
        import_father,
        import_fine,
    )

    # 清理临时上传文件
    try:
        if upload_dir.exists():
            shutil.rmtree(upload_dir)
    except Exception:
        pass

    return {
        "code": 200,
        "message": "处理完成",
        "data": result,
    }


@router.post("/parse_batch_and_import", summary="批量上传文件 → MinerU解析 → 导入ES")
async def parse_batch_and_import(
    files: List[UploadFile] = File(..., description="多个上传文件"),
    doc_names: str = Form("", description="文档名称列表（JSON数组，与files一一对应，可选）"),
    rebuild_es: bool = Form(False, description="是否重建ES索引"),
    import_father: bool = Form(True, description="是否导入父块"),
    import_fine: bool = Form(True, description="是否导入子块"),
):
    """
    批量上传文件并处理，同步返回结果。
    使用 run_in_executor 在线程池中执行耗时操作，不阻塞其他请求。
    """
    health = check_service_health()
    if not health.get("available"):
        return {"code": 503, "message": f"doc_chunk_service 不可用: {health.get('error')}"}

    # 解析 doc_names
    name_list = []
    if doc_names:
        try:
            name_list = json.loads(doc_names)
        except json.JSONDecodeError:
            name_list = [doc_names]

    # 保存所有文件并组装任务参数
    file_tasks = []  # [(tmp_file, stem, output_dir, should_rebuild, import_father, import_fine), ...]
    upload_dirs = []  # 用于清理
    for idx, file in enumerate(files):
        filename = file.filename or f"document_{idx}"
        suffix = Path(filename).suffix.lower()
        # 目录名用无后缀的 stem，ES doc_name 用含后缀的完整文件名
        dir_stem = name_list[idx] if idx < len(name_list) and name_list[idx] else Path(filename).stem
        es_doc_name = name_list[idx] if idx < len(name_list) and name_list[idx] else filename

        if suffix not in ALLOWED_SUFFIXES:
            continue

        upload_id = hashlib.md5(f"{dir_stem}_{time.time()}_{idx}".encode()).hexdigest()[:12]
        upload_dir = TEMP_OUTPUT_DIR / "uploads" / upload_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        upload_dirs.append(upload_dir)

        safe_filename = f"{upload_id}{suffix}"
        tmp_file = upload_dir / safe_filename
        with open(tmp_file, "wb") as f:
            f.write(await file.read())

        output_dir = str(TEMP_OUTPUT_DIR / dir_stem)
        should_rebuild = rebuild_es and idx == 0
        file_tasks.append((str(tmp_file), es_doc_name, output_dir, should_rebuild, import_father, import_fine))

    if not file_tasks:
        return {"code": 400, "message": "没有可处理的有效文件"}

    # 包装函数：逐个处理文件任务
    def _batch_process():
        results = []
        success = 0
        failed = 0
        for idx, args in enumerate(file_tasks):
            logger.info(f"[批量MinerU] 处理文件 [{idx+1}/{len(file_tasks)}]")
            try:
                r = process_file_and_import(*args)
                r["status"] = "ok"
                results.append(r)
                success += 1
            except Exception as e:
                logger.info(f"[批量MinerU] 处理失败: {e}")
                results.append({"status": "error", "error": str(e)})
                failed += 1
        logger.info(f"[批量MinerU] 全部完成: 成功={success}, 失败={failed}")
        return {"total": len(file_tasks), "success": success, "failed": failed, "results": results}

    # 在线程池中执行耗时操作，不阻塞事件循环
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _batch_process)

    # 清理临时上传目录
    for upload_dir in upload_dirs:
        try:
            if upload_dir.exists():
                shutil.rmtree(upload_dir)
        except Exception:
            pass

    return {
        "code": 200,
        "message": f"批量处理完成（{result['success']} 成功, {result['failed']} 失败）",
        "data": result,
    }


@router.get("/health", summary="健康检查")
async def health_check():
    """检查 doc_chunk_service 和 ES 服务状态"""
    chunk_health = check_service_health()

    es_status = "unknown"
    try:
        es = get_es_client()
        es_status = "ok" if es.ping() else "unreachable"
    except Exception as e:
        es_status = f"error: {e}"

    return {
        "code": 200,
        "data": {
            "doc_chunk_service": chunk_health,
            "elasticsearch": {
                "host": ES_HOST,
                "status": es_status,
                "father_index": FATHER_INDEX,
                "fine_index": FINE_INDEX,
            },
            "embed_model": {
                "model": EMBED_MODEL,
                "base_url": VLLM_BASE_URL,
                "dim": VECTOR_DIM,
            },
            "temp_output_dir": str(TEMP_OUTPUT_DIR),
        },
    }


@router.post("/import_existing", summary="导入已有分块文件到ES")
async def import_existing(
    doc_name: str = Form(..., description="文档名称（TEMP_OUTPUT_DIR 下的子目录名）"),
    rebuild_es: bool = Form(False, description="是否重建ES索引"),
    import_father: bool = Form(True, description="是否导入父块"),
    import_fine: bool = Form(True, description="是否导入子块"),
):
    """
    跳过解析步骤，直接将已有的分块结果导入ES。
    使用 run_in_executor 在线程池中执行耗时操作，不阻塞其他请求。
    """
    doc_dir = str(TEMP_OUTPUT_DIR / doc_name)
    if not os.path.isdir(doc_dir):
        return {"code": 404, "message": f"文档目录不存在: {doc_dir}"}

    def _do_import():
        result = {"doc_name": doc_name, "doc_dir": doc_dir}
        if import_father:
            father_chunks = load_father_chunks(doc_dir, doc_name)
            if father_chunks:
                result["father_import_info"] = import_father_to_es(father_chunks, rebuild=rebuild_es)
            else:
                result["father_import_info"] = {"imported": 0, "message": "未找到父块"}
        if import_fine:
            fine_chunks = load_fine_chunks(doc_dir, doc_name)
            if fine_chunks:
                result["fine_import_info"] = import_fine_to_es(fine_chunks, rebuild=rebuild_es)
            else:
                result["fine_import_info"] = {"imported": 0, "message": "未找到子块"}
        return result

    # 在线程池中执行耗时操作，不阻塞事件循环
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _do_import)

    return {
        "code": 200,
        "message": "导入完成",
        "data": result,
    }


# ─── 任务状态查询接口 ─────────────────────────────────────────────────────────────

@router.get("/list_temp_docs", summary="列出临时目录中已解析的文档")
async def list_temp_docs():
    """列出 rag/category_chunk/temp 下所有已解析的文档目录"""
    if not TEMP_OUTPUT_DIR.exists():
        return {"code": 200, "data": {"docs": [], "count": 0}}

    docs = []
    for item in sorted(TEMP_OUTPUT_DIR.iterdir()):
        if not item.is_dir() or item.name == "uploads":
            continue
        has_father = os.path.isdir(item / "father_chunk")
        has_fine = os.path.isdir(item / "fine_chunk")
        father_count = len(list((item / "father_chunk").glob("*.json"))) if has_father else 0
        fine_count = len(list((item / "fine_chunk").glob("*.json"))) if has_fine else 0
        docs.append({
            "name": item.name,
            "path": str(item),
            "has_father_chunk": has_father,
            "has_fine_chunk": has_fine,
            "father_chunk_count": father_count,
            "fine_chunk_count": fine_count,
        })

    return {"code": 200, "data": {"docs": docs, "count": len(docs)}}
