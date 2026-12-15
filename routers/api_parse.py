"""
知识中台 - API 文档解析路由
基于 deepdoc 提供文档解析接口，支持文件上传（带 URL）并解析
解析完成后可自动串联调用切块和向量入库

使用 run_in_executor 避免阻塞事件循环
"""
import os
import sys
import json
import time
import socket
import hashlib
import shutil
import logging
import subprocess
import asyncio
import threading

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/deepdoc-parse", tags=["deepdoc文档解析"])

# 导入解析方法模块
from rag.parse.api_parser_service import (
    parse_single_file,
    save_parsed_result,
    make_output_filename,
    list_parsed_files,
    get_supported_extensions,
    SUPPORTED_EXTENSIONS,
    TEMP_DIR,
    TEMP_UPLOAD_DIR,
    TEMP_PARSED_DIR,
)

# 切块和向量入库的基础目录（按批次隔离）
_CHUNKED_BASE_DIR = str(Path(__file__).resolve().parent.parent / "rag" / "category_chunk" / "temp" / "chunked")


def _make_batch_dir() -> str:
    """生成批次目录路径，格式: chunked/batch_{时间戳}_{随机后缀}"""
    import random
    # 确保基础目录存在
    os.makedirs(_CHUNKED_BASE_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    suffix = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=6))
    batch_dir = os.path.join(_CHUNKED_BASE_DIR, f"batch_{ts}_{suffix}")
    os.makedirs(batch_dir, exist_ok=True)
    logger.info(f"[批次] 创建批次目录: {batch_dir}")
    return batch_dir


def _run_chunk(parsed_file_path: str, file_id: str = "", simple: bool = False, chunked_dir: str = None) -> dict:
    """调用切块对解析结果进行分块

    Args:
        parsed_file_path: 解析结果 JSON 文件路径
        file_id: 文件ID
        simple: True=快速切块(无LLM,无相似度,毫秒级), False=语义切块(调LLM,较慢)
        chunked_dir: 切块输出目录，如不传则使用默认目录
    """
    import sys
    output_dir = chunked_dir or _CHUNKED_BASE_DIR
    input_filename = Path(parsed_file_path).name
    logger.info(f"[_run_chunk] 开始切块: {input_filename}, file_id: {file_id}")
    # 清除 api_parser_service 注册的 deepdoc stub（指向 rag/parse/deepdoc/）
    # 避免与 rag/category_chunk/deepdoc/ 冲突
    _keys_to_remove = [
        k for k in sys.modules
        if k == 'deepdoc' or k.startswith('deepdoc.')
        or k.endswith('api_semantic_chunker')
    ]
    for k in _keys_to_remove:
        sys.modules.pop(k, None)

    t0 = time.time()
    if simple:
        from rag.category_chunk.deepdoc.api_semantic_chunker import simple_chunk_single_parsed_file
        result = simple_chunk_single_parsed_file(
            input_path=str(parsed_file_path),
            output_dir=output_dir,
            file_id=file_id,
        )
    else:
        from rag.category_chunk.deepdoc.api_semantic_chunker import chunk_single_parsed_file
        result = chunk_single_parsed_file(
            input_path=str(parsed_file_path),
            output_dir=output_dir,
            file_id=file_id,
        )
    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[_run_chunk] 切块完成 ({'快速' if simple else '语义'}模式), {result.get('chunks', 0)} 块, 耗时: {elapsed}ms")
    return result


# ─── 常驻向量入库工作器（避免每次请求重新加载模型） ─────────────────────────────

_EMBED_WORKER_PORT = 9530
_embed_worker_proc: subprocess.Popen = None
_embed_worker_lock = threading.Lock()


def _ensure_embed_worker():
    """确保向量入库常驻工作器已启动，如未启动则自动拉起"""
    global _embed_worker_proc

    # 先检查已有进程是否还活着
    if _embed_worker_proc is not None and _embed_worker_proc.poll() is None:
        return True

    with _embed_worker_lock:
        # 双重检查
        if _embed_worker_proc is not None and _embed_worker_proc.poll() is None:
            return True

        _worker_script = str(Path(__file__).resolve().parent.parent / "rag" / "embed" / "embed_worker_server.py")
        _env = os.environ.copy()
        _env["PYTHONUNBUFFERED"] = "1"
        _env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        _env["PYTHONIOENCODING"] = "utf-8"

        logger.info(f"[_embed_worker] 启动常驻向量入库工作器: port={_EMBED_WORKER_PORT}")
        _embed_worker_proc = subprocess.Popen(
            [sys.executable, _worker_script, "--port", str(_EMBED_WORKER_PORT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=_env,
        )

        # 后台线程实时读取工作器日志（二进制模式 + 手动解码，避免 Windows GBK 问题）
        def _read_worker_log():
            for raw_line in iter(_embed_worker_proc.stdout.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip("\n\r")
                if line:
                    logger.info(f"[embed-worker] {line}")
            _embed_worker_proc.stdout.close()

        t = threading.Thread(target=_read_worker_log, daemon=True)
        t.start()

        # 等待工作器就绪（通过 ping 检测）
        for i in range(60):  # 最多等 60 秒
            time.sleep(1)
            try:
                resp = _send_worker_cmd({"command": "ping"})
                if resp and resp.get("status") == "ok":
                    logger.info(f"[_embed_worker] 工作器就绪 (模型已加载: {resp.get('model_loaded')})")
                    return True
            except Exception:
                pass
            if _embed_worker_proc.poll() is not None:
                logger.info(f"[_embed_worker] 工作器进程异常退出: code={_embed_worker_proc.returncode}")
                return False

        logger.info("[_embed_worker] 工作器启动超时 (60s)")
        return False


def _send_worker_cmd(req: dict, timeout: int = 300) -> dict:
    """向常驻工作器发送 TCP 命令并等待响应"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(("127.0.0.1", _EMBED_WORKER_PORT))
        msg = json.dumps(req, ensure_ascii=False) + "\n"
        sock.sendall(msg.encode())

        # 读取响应（按换行分割）
        buffer = ""
        while True:
            data = sock.recv(65536).decode("utf-8")
            if not data:
                break
            buffer += data
            if "\n" in buffer:
                resp_str = buffer.split("\n", 1)[0]
                sock.close()
                return json.loads(resp_str)
        sock.close()
        return json.loads(buffer.strip()) if buffer.strip() else {"status": "error", "error": "空响应"}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def _is_embed_worker_running() -> bool:
    """检查向量入库工作器是否已运行（不自动启动）"""
    try:
        resp = _send_worker_cmd({"command": "ping"}, timeout=3)
        return resp and resp.get("status") == "ok"
    except Exception:
        return False


def _run_vectorize(chunked_dir: str = None, collection_name: str = "") -> dict:
    """调用向量入库服务

    优先使用常驻工作器（如已启动），否则直接加载模型执行
    
    Args:
        chunked_dir: 切块结果目录，如不传则使用默认目录
        collection_name: 自定义 Qdrant collection 名称，为空则使用配置默认值
    """
    target_dir = chunked_dir or _CHUNKED_BASE_DIR
    batch_name = Path(target_dir).name if target_dir != _CHUNKED_BASE_DIR else "default"
    logger.info(f"[_run_vectorize] 开始向量入库, 批次: {batch_name}, collection: {collection_name or '默认'}")

    # 优先使用常驻工作器（如已启动）
    if _is_embed_worker_running():
        t0 = time.time()
        logger.info(f"[_run_vectorize] 使用常驻工作器 (port={_EMBED_WORKER_PORT})")
        result = _send_worker_cmd({
            "command": "build",
            "chunked_dir": target_dir,
            "collection_name": collection_name,
        }, timeout=300)

        elapsed = round(time.time() - t0, 1)
        logger.info(f"[_run_vectorize] 向量入库完成, 耗时: {elapsed}s")

        if result.get("status") != "ok":
            raise RuntimeError(f"向量入库失败: {result.get('error', '未知错误')}")

        result["chunked_dir"] = target_dir
        result.setdefault("elapsed_seconds", elapsed)
        return result
    
    # 工作器未启动，回退执行
    logger.info("[_run_vectorize] 工作器未运行，回退执行")

    if sys.platform == "win32":
        # Windows: 子进程隔离 DLL 环境，避免 c10.dll 与 deepdoc 冲突
        logger.info("[_run_vectorize] Windows 子进程隔离模式")
        _script = str(Path(__file__).resolve().parent.parent / "rag" / "embed" / "api_semantic_qdrant.py")
        cmd = [sys.executable, _script, "build", "--append", "--input", target_dir]
        if collection_name:
            cmd.extend(["--collection", collection_name])
        logger.info(f"[_run_vectorize] 子进程命令: {' '.join(cmd)}")

        _env = os.environ.copy()
        _env["PYTHONUNBUFFERED"] = "1"
        _env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        _env["PYTHONIOENCODING"] = "utf-8"

        t0 = time.time()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=_env,
        )

        # 实时读取子进程日志（二进制模式 + 手动解码，避免 Windows GBK 问题）
        for raw_line in iter(proc.stdout.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").rstrip("\n\r")
            if line:
                logger.info(f"[_run_vectorize][子进程] {line}")
        proc.stdout.close()
        proc.wait()
        elapsed = round(time.time() - t0, 1)

        if proc.returncode != 0:
            raise RuntimeError(f"向量入库子进程失败, exit code={proc.returncode}")

        logger.info(f"[_run_vectorize] 向量入库完成, 耗时: {elapsed}s")
        return {"status": "ok", "chunked_dir": target_dir, "elapsed_seconds": elapsed}
    else:
        # Linux/macOS: 无 DLL 冲突，直接导入执行
        logger.info("[_run_vectorize] Linux/macOS 直接导入模式")
        t0 = time.time()
        from rag.embed.api_semantic_qdrant import build
        build(append_mode=True, chunked_dir=target_dir, collection_name=collection_name)
        elapsed = round(time.time() - t0, 1)
        logger.info(f"[_run_vectorize] 向量入库完成, 耗时: {elapsed}s")
        return {"status": "ok", "chunked_dir": target_dir, "elapsed_seconds": elapsed}


def _process_single_file(tmp_file: str, filename: str, source_url: str,
                         auto_chunk: bool, auto_vectorize: bool,
                         file_id: str = "", batch_dir: str = None) -> dict:
    """执行：解析 → 切块 → 向量入库（在线程池中运行，不阻塞事件循环）
    
    Args:
        batch_dir: 批次目录路径，用于隔离不同批次的切块结果
    """
    result = {"filename": filename}
    tmp_file_path = Path(tmp_file)  # parse_single_file 需要 Path 对象

    # 阶段1: 解析
    logger.info(f"[解析] 阶段1-开始解析: {filename}")
    parsed = parse_single_file(tmp_file_path, source_url=source_url)
    output_path = save_parsed_result(parsed, filename)
    parsed["output_file"] = output_path
    logger.info(f"[解析] 阶段1-解析完成: {filename} -> {parsed['total_elements']} 元素")

    # 阶段2: 切块
    chunk_info = None
    if auto_chunk:
        try:
            logger.info(f"[解析] 阶段2-开始切块: {filename}")
            chunk_info = _run_chunk(output_path, file_id=file_id, chunked_dir=batch_dir)
            parsed["chunk_info"] = chunk_info
            logger.info(f"[解析] 阶段2-切块完成: {chunk_info.get('chunks', 0)} 块")
        except Exception as e:
            logger.info(f"[解析] 阶段2-切块失败: {e}")
            parsed["chunk_info"] = {"status": "error", "error": str(e)}

    # 阶段3: 向量入库
    if auto_vectorize and chunk_info and chunk_info.get("status") != "error":
        try:
            logger.info(f"[解析] 阶段3-开始向量入库: {filename}")
            vec_info = _run_vectorize(chunked_dir=batch_dir)
            parsed["vectorize_info"] = vec_info
            logger.info(f"[解析] 阶段3-向量入库完成: {filename}")
        except Exception as e:
            logger.info(f"[解析] 阶段3-向量入库失败: {e}")
            parsed["vectorize_info"] = {"status": "error", "error": str(e)}

    result.update(parsed)
    return result


def _process_batch_files(file_infos: list, auto_chunk: bool, auto_vectorize: bool,
                         file_ids: list = None) -> dict:
    """批量执行：解析 → 切块 → 向量入库（在线程池中运行）
    file_infos: [(tmp_file, filename, source_url), ...]
    file_ids: [file_id, ...] 与 file_infos 一一对应
    
    每次批量处理使用独立的批次目录，向量入库只处理本次上传的文件。
    """
    # 为本批次生成独立目录
    batch_dir = _make_batch_dir() if (auto_chunk or auto_vectorize) else None
    batch_name = Path(batch_dir).name if batch_dir else "none"
    logger.info(f"[批量] 批次: {batch_name}, 文件数: {len(file_infos)}")
    
    results = []
    success = 0
    failed = 0

    for idx, (tmp_file, filename, source_url) in enumerate(file_infos):
        logger.info(f"[批量] 处理 [{idx+1}/{len(file_infos)}]: {filename}")
        fid = file_ids[idx] if file_ids and idx < len(file_ids) else ""
        try:
            result = _process_single_file(tmp_file, filename, source_url, auto_chunk, auto_vectorize, file_id=fid, batch_dir=batch_dir)
            result["status"] = "ok"
            result["batch_dir"] = batch_dir
            results.append(result)
            success += 1
        except Exception as e:
            logger.info(f"[批量] 解析失败: {filename} - {e}")
            results.append({"filename": filename, "status": "error", "error": str(e)})
            failed += 1
        finally:
            # 清理临时上传目录
            try:
                upload_dir = os.path.dirname(tmp_file)
                if os.path.isdir(upload_dir) and "uploads" in upload_dir:
                    shutil.rmtree(upload_dir)
            except Exception:
                pass

    return {
        "total": len(file_infos),
        "success": success,
        "failed": failed,
        "batch_dir": batch_dir,
        "results": results,
    }


# ─── 文档解析接口（同步返回，但不阻塞事件循环） ────────────────────────────────────

@router.post("/parse_file", summary="上传单个文件并解析")
async def parse_file_api(
    file: UploadFile = File(..., description="上传的文件"),
    source_url: str = Form(default="", description="文件来源 URL"),
    auto_chunk: bool = Form(True, description="解析后是否自动切块"),
    auto_vectorize: bool = Form(False, description="切块后是否自动入库向量库"),
    file_id: str = Form(default="", description="文件ID，用于向量库关联"),
):
    """
    上传文件并解析，同步返回结果。
    使用 run_in_executor 在线程池中执行耗时操作，不阻塞其他请求。
    """
    logger.info(f"[parse_file_api] 接口被调用, 文件名: {file.filename}, auto_chunk: {auto_chunk}, auto_vectorize: {auto_vectorize}, file_id: {file_id}")
    filename = file.filename or "document"
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        return {
            "code": 400,
            "message": f"不支持的文件格式 {suffix}",
            "supported": sorted(SUPPORTED_EXTENSIONS),
        }

    # 保存上传文件到临时目录
    task_id = hashlib.md5(f"{filename}_{time.time()}".encode()).hexdigest()[:12]
    upload_dir = TEMP_UPLOAD_DIR / task_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    tmp_file = upload_dir / filename
    with open(tmp_file, "wb") as f:
        f.write(await file.read())

    logger.info(f"[parse_file_api] 文件已保存: {filename}, 大小: {tmp_file.stat().st_size} bytes")

    # 为本次处理创建批次目录
    batch_dir = _make_batch_dir() if (auto_chunk or auto_vectorize) else None

    # 在线程池中执行耗时操作，不阻塞事件循环
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        _process_single_file,
        str(tmp_file),
        filename,
        source_url,
        auto_chunk,
        auto_vectorize,
        file_id,
        batch_dir,
    )

    return {
        "code": 200,
        "message": "解析完成",
        "data": result,
    }


@router.post("/parse_batch", summary="批量上传文件并解析")
async def parse_batch_api(
    files: List[UploadFile] = File(..., description="多个上传文件"),
    source_urls: str = Form(default="", description="文件来源 URL 列表（JSON 数组字符串）"),
    auto_chunk: bool = Form(True, description="解析后是否自动切块"),
    auto_vectorize: bool = Form(False, description="切块后是否自动入库向量库"),
    file_ids: str = Form(default="", description="文件ID列表（JSON 数组字符串）"),
):
    """
    批量上传文件并解析，同步返回结果。
    使用 run_in_executor 在线程池中执行耗时操作，不阻塞其他请求。
    """
    logger.info(f"[parse_batch_api] 接口被调用, 文件数: {len(files)}")

    # 解析 URL 列表
    url_list = []
    if source_urls:
        try:
            url_list = json.loads(source_urls)
        except json.JSONDecodeError:
            url_list = [source_urls]

    # 解析 file_id 列表
    file_id_list = []
    if file_ids:
        try:
            file_id_list = json.loads(file_ids)
        except json.JSONDecodeError:
            file_id_list = [file_ids]

    # 保存所有上传文件
    file_infos = []  # [(tmp_file, filename, source_url), ...]
    for idx, file in enumerate(files):
        filename = file.filename or f"document_{idx}"
        suffix = Path(filename).suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            logger.info(f"[parse_batch_api] 跳过不支持的格式: {suffix}")
            continue

        source_url = url_list[idx] if idx < len(url_list) else ""
        task_id = hashlib.md5(f"{filename}_{time.time()}_{idx}".encode()).hexdigest()[:12]
        upload_dir = TEMP_UPLOAD_DIR / task_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        tmp_file = upload_dir / filename
        with open(tmp_file, "wb") as f:
            f.write(await file.read())

        file_infos.append((str(tmp_file), filename, source_url))

    if not file_infos:
        return {"code": 400, "message": "没有可处理的有效文件"}

    # 在线程池中执行耗时操作，不阻塞事件循环
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        _process_batch_files,
        file_infos,
        auto_chunk,
        auto_vectorize,
        file_id_list,
    )

    return {
        "code": 200,
        "message": f"批量解析完成（{result['success']} 成功, {result['failed']} 失败）",
        "data": result,
    }


# ─── 原有接口（保留） ────────────────────────────────────────────────────────────

@router.get("/health", summary="健康检查")
async def health():
    """健康检查"""
    return {
        "code": 200,
        "data": {
            "status": "ok",
            "service": "api_deepdoc_parse",
            "temp_dir": str(TEMP_DIR),
            "parsed_dir": str(TEMP_PARSED_DIR),
            "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        },
    }


@router.get("/list_parsed", summary="列出已解析文件")
async def list_parsed():
    """列出临时目录中已解析的文件"""
    files = list_parsed_files()
    return {
        "code": 200,
        "data": {
            "files": files,
            "count": len(files),
        },
    }


@router.get("/supported-formats", summary="获取支持的文件格式")
async def get_supported_formats():
    """获取所有支持的文件格式列表"""
    return {
        "code": 200,
        "data": {
            "extensions": sorted(get_supported_extensions()),
        },
    }
