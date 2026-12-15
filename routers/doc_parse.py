"""
知识中台 - 文档解析路由
基于 Unstructured / deepdoc 提供文档解析接口，支持 doc/txt/excel/pdf/ppt 等多种格式
"""
import os
import json
import uuid
import time
import hashlib
import shutil
import tempfile
import logging

from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, Form, Query
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/doc/doc_search", tags=["文档解析"])

# deepdoc 解析路由（独立前缀）
doc_deepdoc_router = APIRouter(prefix="/api/deepdoc/deepdoc_search", tags=["deepdoc文档解析"])

# deepdoc 解析方法模块延迟导入（避免启动时依赖链失败）
_deepdoc_service = None

def _get_deepdoc_service():
    """延迟加载 deepdoc 解析服务模块"""
    global _deepdoc_service
    if _deepdoc_service is None:
        logger.info("[_get_deepdoc_service] 首次调用，开始加载 api_parser_service 模块")
        from rag.parse import api_parser_service as _mod
        _deepdoc_service = _mod
        logger.info("[_get_deepdoc_service] api_parser_service 模块加载完成")
    return _deepdoc_service

# 临时文件目录
TEMP_UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "uploads", "doc_parse_tmp"
)
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx",
    ".xls", ".xlsx", ".csv",
    ".txt", ".md", ".html", ".htm",
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp",
    ".epub", ".rtf", ".odt", ".ods",
}

def _check_extension(filename: str) -> bool:
    """检查文件扩展名是否支持"""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _save_upload_file(upload_file: UploadFile) -> str:
    """将上传文件保存到临时目录，返回文件路径"""
    os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
    file_id = uuid.uuid4().hex[:12]
    ext = os.path.splitext(upload_file.filename)[1].lower()
    save_name = f"{file_id}{ext}"
    save_path = os.path.join(TEMP_UPLOAD_DIR, save_name)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(upload_file.file, f)

    return save_path


def _cleanup_file(file_path: str):
    """清理临时文件"""
    try:
        if file_path and os.path.isfile(file_path):
            os.remove(file_path)
    except Exception as e:
        logger.warning(f"清理临时文件失败: {file_path}, {e}")


# ─── 文档解析接口 ─────────────────────────────────────────────────────────────

@router.post("/parse", summary="解析文档（返回结构化元素）")
async def parse_document(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
    extract_images: bool = Form(False, description="是否提取文档中的图片"),
):
    """
    解析文档，返回结构化元素列表

    支持格式：
    - PDF (.pdf)
    - Word (.doc, .docx)
    - Excel (.xls, .xlsx, .csv)
    - PPT (.ppt, .pptx)
    - 纯文本 (.txt, .md)
    - HTML (.html, .htm)
    - 图片 (.jpg, .png, .tif, .tiff)

    解析策略：
    - auto: 自动选择最佳策略（推荐）
    - fast: 快速模式，仅提取文本
    - hi_res: 高精度模式，支持表格/图片/布局检测
    - ocr_only: 仅 OCR（适合扫描件）
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {
            "code": 400,
            "message": f"不支持的文件类型: {file.filename}",
            "supported": sorted(ALLOWED_EXTENSIONS),
        }

    file_path = None
    try:
        # 保存上传文件
        file_path = _save_upload_file(file)

        # 图片提取目录
        extract_image_folder = None
        if extract_images:
            extract_image_folder = os.path.join(
                TEMP_UPLOAD_DIR, f"images_{os.path.splitext(os.path.basename(file_path))[0]}"
            )

        # 调用解析
        from rag.parse.doc_parser import parse_document as _parse
        result = _parse(
            file_path=file_path,
            strategy=strategy,
            extract_images=extract_images,
            extract_image_folder=extract_image_folder,
        )

        # 如果提取了图片，返回图片路径列表
        extracted_images = []
        if extract_images and extract_image_folder and os.path.isdir(extract_image_folder):
            extracted_images = [
                f for f in os.listdir(extract_image_folder)
                if os.path.isfile(os.path.join(extract_image_folder, f))
            ]

        return {
            "code": 200,
            "message": "解析成功",
            "data": {
                "file_name": result["file_name"],
                "file_type": result["file_type"],
                "total_elements": result["total_elements"],
                "elements": result["elements"],
                "plain_text": result["plain_text"],
                "parse_time_ms": result["parse_time_ms"],
                "extracted_images": extracted_images,
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.post("/parse/text", summary="解析文档（仅返回纯文本）")
async def parse_document_text(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
):
    """
    解析文档，仅返回全文纯文本

    适用场景：只需要文档文本内容，不需要结构化元素信息
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {"code": 400, "message": f"不支持的文件类型: {file.filename}"}

    file_path = None
    try:
        file_path = _save_upload_file(file)

        from rag.parse.doc_parser import parse_to_plain_text
        plain_text = parse_to_plain_text(file_path, strategy=strategy)

        return {
            "code": 200,
            "message": "解析成功",
            "data": {
                "file_name": file.filename,
                "plain_text": plain_text,
                "char_count": len(plain_text),
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.post("/parse/chunks", summary="解析文档并分块")
async def parse_document_chunks(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
    chunk_by: str = Form("title", description="分块方式: title/paragraph/fixed"),
    max_chunk_chars: int = Form(2000, description="固定分块时的最大字符数"),
):
    """
    解析文档并按标题/段落/固定长度分块

    分块方式：
    - title: 按标题拆分，每个标题及其后续内容为一个块（推荐）
    - paragraph: 按段落/表格/列表拆分
    - fixed: 按固定字符长度拆分
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {"code": 400, "message": f"不支持的文件类型: {file.filename}"}

    file_path = None
    try:
        file_path = _save_upload_file(file)

        from rag.parse.doc_parser import parse_to_chunks
        chunks = parse_to_chunks(
            file_path,
            strategy=strategy,
            chunk_by=chunk_by,
            max_chunk_chars=max_chunk_chars,
        )

        return {
            "code": 200,
            "message": "解析分块成功",
            "data": {
                "file_name": file.filename,
                "total_chunks": len(chunks),
                "chunks": chunks,
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.get("/supported-formats", summary="获取支持的文件格式", include_in_schema=False)
async def deepdoc_get_supported_formats():
    """获取所有支持的文件格式列表（已废弃，请使用 deepdoc 版本）"""
    from rag.parse.doc_parser import get_supported_extensions, check_dependencies

    return {
        "code": 200,
        "data": {
            "extensions": get_supported_extensions(),
            "dependencies": check_dependencies(),
        },
    }


# ─── deepdoc 文档解析接口 ─────────────────────────────────────────────────────

@doc_deepdoc_router.post("/parse_file", summary="上传单个文件并解析（deepdoc）")
async def deepdoc_parse_file_api(
    file: UploadFile = File(..., description="上传的文件"),
    source_url: str = Form(default="", description="文件来源 URL"),
):
    """
    上传单个文件并解析（使用 deepdoc 引擎）

    - file: 上传的文件
    - source_url: 文件来源 URL（可选）

    返回：解析结果 JSON，包含 elements 列表
    """
    logger.info(f"[deepdoc_parse_file_api] 接口被调用, 文件名: {file.filename}, source_url: {source_url}")
    svc = _get_deepdoc_service()
    filename = file.filename or "document"
    suffix = Path(filename).suffix.lower()
    logger.info(f"[deepdoc_parse_file_api] 文件后缀: {suffix}")

    if suffix not in svc.SUPPORTED_EXTENSIONS:
        logger.warning(f"[deepdoc_parse_file_api] 不支持的文件格式: {suffix}")
        return {
            "code": 400,
            "message": f"不支持的文件格式 {suffix}",
            "supported": sorted(svc.SUPPORTED_EXTENSIONS),
        }

    task_id = hashlib.md5(f"{filename}_{time.time()}".encode()).hexdigest()[:12]
    upload_dir = svc.TEMP_UPLOAD_DIR / task_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[deepdoc_parse_file_api] task_id: {task_id}, 上传目录: {upload_dir}")

    tmp_file = upload_dir / filename
    try:
        with open(tmp_file, "wb") as f:
            f.write(await file.read())

        logger.info(f"[deepdoc_parse_file_api] 文件已保存: {filename}, 大小: {tmp_file.stat().st_size} bytes")

        logger.info(f"[deepdoc_parse_file_api] 开始调用 parse_single_file: {filename}")
        result = svc.parse_single_file(tmp_file, source_url=source_url)
        logger.info(f"[deepdoc_parse_file_api] parse_single_file 完成, 元素数: {result['total_elements']}")

        logger.info(f"[deepdoc_parse_file_api] 开始调用 save_parsed_result: {filename}")
        output_path = svc.save_parsed_result(result, filename)
        logger.info(f"[deepdoc_parse_file_api] 解析结果已保存: {output_path}")

        result["output_file"] = output_path
        result["task_id"] = task_id

        logger.info(f"[deepdoc_parse_file_api] 接口返回成功: {filename} -> {result['total_elements']} 元素")
        return {"code": 200, "message": "解析成功", "data": result}

    except ValueError as e:
        logger.error(f"[deepdoc_parse_file_api] ValueError: {e}")
        return {"code": 400, "message": str(e)}
    except Exception as e:
        logger.error(f"[deepdoc_parse_file_api] 解析失败: {filename} - {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        try:
            if upload_dir.exists():
                shutil.rmtree(upload_dir)
                logger.info(f"[deepdoc_parse_file_api] 临时目录已清理: {upload_dir}")
        except Exception:
            pass


@doc_deepdoc_router.post("/parse_batch", summary="批量上传文件并解析（deepdoc）")
async def deepdoc_parse_batch_api(
    files: List[UploadFile] = File(..., description="多个上传文件"),
    source_urls: str = Form(default="", description="文件来源 URL 列表（JSON 数组字符串）"),
):
    """
    批量上传文件并解析（使用 deepdoc 引擎）

    - files: 多个上传文件
    - source_urls: 文件来源 URL 列表（JSON 数组字符串，可选）
    """
    logger.info(f"[deepdoc_parse_batch_api] 接口被调用, 文件数: {len(files)}")
    url_list = []
    if source_urls:
        try:
            url_list = json.loads(source_urls)
        except json.JSONDecodeError:
            url_list = [source_urls]

    svc = _get_deepdoc_service()
    results = []
    for idx, file in enumerate(files):
        filename = file.filename or f"document_{idx}"
        suffix = Path(filename).suffix.lower()
        logger.info(f"[deepdoc_parse_batch_api] 处理文件 [{idx+1}/{len(files)}]: {filename}")

        if suffix not in svc.SUPPORTED_EXTENSIONS:
            logger.warning(f"[deepdoc_parse_batch_api] 跳过不支持的格式: {suffix}")
            results.append({
                "file_name": filename,
                "status": "error",
                "error": f"不支持的格式: {suffix}",
            })
            continue

        source_url = url_list[idx] if idx < len(url_list) else ""

        task_id = hashlib.md5(f"{filename}_{time.time()}_{idx}".encode()).hexdigest()[:12]
        upload_dir = svc.TEMP_UPLOAD_DIR / task_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        tmp_file = upload_dir / filename
        try:
            with open(tmp_file, "wb") as f:
                f.write(await file.read())

            logger.info(f"[deepdoc_parse_batch_api] 开始解析: {filename}")
            result = svc.parse_single_file(tmp_file, source_url=source_url)
            logger.info(f"[deepdoc_parse_batch_api] 开始保存解析结果: {filename}")
            output_path = svc.save_parsed_result(result, filename)

            result["output_file"] = output_path
            result["task_id"] = task_id
            result["status"] = "ok"
            results.append(result)

            logger.info(f"[deepdoc_parse_batch_api] [{idx+1}/{len(files)}] 解析完成: {filename} -> {result['total_elements']} 元素")

        except Exception as e:
            logger.error(f"[deepdoc_parse_batch_api] [{idx+1}/{len(files)}] 解析失败: {filename} - {e}", exc_info=True)
            results.append({
                "file_name": filename,
                "status": "error",
                "error": str(e),
            })
        finally:
            try:
                if upload_dir.exists():
                    shutil.rmtree(upload_dir)
            except Exception:
                pass

    success = sum(1 for r in results if r.get("status") == "ok")
    logger.info(f"[deepdoc_parse_batch_api] 批量解析完成: {success}/{len(files)} 成功")

    return {
        "code": 200,
        "message": f"批量解析完成，成功 {success}/{len(files)}",
        "data": {
            "total": len(files),
            "success": success,
            "failed": len(files) - success,
            "results": results,
        },
    }


@doc_deepdoc_router.get("/health", summary="健康检查（deepdoc）")
async def deepdoc_health():
    """deepdoc 解析服务健康检查"""
    svc = _get_deepdoc_service()
    return {
        "code": 200,
        "data": {
            "status": "ok",
            "service": "api_deepdoc_parse",
            "temp_dir": str(svc.TEMP_DIR),
            "parsed_dir": str(svc.TEMP_PARSED_DIR),
            "supported_formats": sorted(svc.SUPPORTED_EXTENSIONS),
        },
    }


@doc_deepdoc_router.get("/list_parsed", summary="列出已解析文件（deepdoc）")
async def list_parsed():
    """列出 deepdoc 临时目录中已解析的文件"""
    svc = _get_deepdoc_service()
    files = svc.list_parsed_files()
    return {
        "code": 200,
        "data": {
            "files": files,
            "count": len(files),
        },
    }


@doc_deepdoc_router.get("/supported-formats", summary="获取支持的文件格式（deepdoc）")
async def get_deepdoc_supported_formats():
    """获取 deepdoc 支持的文件格式列表"""
    svc = _get_deepdoc_service()
    return {
        "code": 200,
        "data": {
            "extensions": sorted(svc.get_supported_extensions()),
        },
    }


# ─── MinerU content_list v2 JSON 输出接口 ─────────────────────────────────────

@router.post("/file/parse", summary="解析文档（输出 MinerU v2 JSON）")
async def parse_file_document(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
    extract_images: bool = Form(False, description="是否提取文档中的图片"),
):
    """
    解析文档，输出 MinerU content_list v2 格式 JSON

    与 /parse 接口的区别：
    - /parse 返回 doc_parser 格式的结构化元素列表
    - /file/parse 返回 MinerU content_list v2 格式（二维数组，按页组织元素）
    - 解析结果自动保存为 JSON 文件到 rag/case/ 目录

    支持格式：
    - PDF (.pdf) / Word (.doc, .docx) / Excel (.xls, .xlsx, .csv)
    - PPT (.ppt, .pptx) / 纯文本 (.txt, .md)
    - HTML (.html, .htm) / 图片 (.jpg, .png, .tif, .tiff)
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {
            "code": 400,
            "message": f"不支持的文件类型: {file.filename}",
            "supported": sorted(ALLOWED_EXTENSIONS),
        }

    file_path = None
    try:
        file_path = _save_upload_file(file)

        # 图片提取目录
        extract_image_folder = None
        if extract_images:
            extract_image_folder = os.path.join(
                TEMP_UPLOAD_DIR, f"images_{os.path.splitext(os.path.basename(file_path))[0]}"
            )

        from rag.parse.file_parser import parse_document as _parse_file
        result = _parse_file(
            file_path=file_path,
            strategy=strategy,
            extract_images=extract_images,
            extract_image_folder=extract_image_folder,
        )

        # 如果提取了图片，返回图片路径列表
        extracted_images = []
        if extract_images and extract_image_folder and os.path.isdir(extract_image_folder):
            extracted_images = [
                f for f in os.listdir(extract_image_folder)
                if os.path.isfile(os.path.join(extract_image_folder, f))
            ]

        return {
            "code": 200,
            "message": "解析成功",
            "data": {
                "file_name": result["file_name"],
                "file_type": result["file_type"],
                "total_elements": result["total_elements"],
                "content_list": result["content_list"],
                "plain_text": result["plain_text"],
                "parse_time_ms": result["parse_time_ms"],
                "saved_file": result.get("saved_file"),
                "extracted_images": extracted_images,
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.post("/file/parse/text", summary="解析文档（仅返回纯文本，MinerU 输出）")
async def parse_file_document_text(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
):
    """
    解析文档，仅返回全文纯文本（使用 file_parser 解析引擎）
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {"code": 400, "message": f"不支持的文件类型: {file.filename}"}

    file_path = None
    try:
        file_path = _save_upload_file(file)

        from rag.parse.file_parser import parse_to_plain_text
        plain_text = parse_to_plain_text(file_path, strategy=strategy)

        return {
            "code": 200,
            "message": "解析成功",
            "data": {
                "file_name": file.filename,
                "plain_text": plain_text,
                "char_count": len(plain_text),
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.post("/file/parse/chunks", summary="解析文档并分块（MinerU 输出）")
async def parse_file_document_chunks(
    file: UploadFile = File(..., description="上传的文档文件"),
    strategy: str = Form("auto", description="解析策略: auto/fast/hi_res/ocr_only"),
    chunk_by: str = Form("title", description="分块方式: title/paragraph/fixed"),
    max_chunk_chars: int = Form(2000, description="固定分块时的最大字符数"),
):
    """
    解析文档并按标题/段落/固定长度分块（使用 file_parser 解析引擎）

    分块方式：
    - title: 按标题拆分，每个标题及其后续内容为一个块（推荐）
    - paragraph: 按段落/表格/列表拆分
    - fixed: 按固定字符长度拆分
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    if not _check_extension(file.filename):
        return {"code": 400, "message": f"不支持的文件类型: {file.filename}"}

    file_path = None
    try:
        file_path = _save_upload_file(file)

        from rag.parse.file_parser import parse_to_chunks
        chunks = parse_to_chunks(
            file_path,
            strategy=strategy,
            chunk_by=chunk_by,
            max_chunk_chars=max_chunk_chars,
        )

        return {
            "code": 200,
            "message": "解析分块成功",
            "data": {
                "file_name": file.filename,
                "total_chunks": len(chunks),
                "chunks": chunks,
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"文档解析失败: {e}", exc_info=True)
        return {"code": 500, "message": f"解析失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.get("/file/supported-formats", summary="获取 file_parser 支持的文件格式")
async def get_file_supported_formats():
    """获取 file_parser 支持的文件格式和依赖状态"""
    from rag.parse.file_parser import get_supported_extensions, check_dependencies

    return {
        "code": 200,
        "data": {
            "extensions": get_supported_extensions(),
            "dependencies": check_dependencies(),
        },
    }
