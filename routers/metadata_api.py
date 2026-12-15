"""
metadata_api.py - AI 元数据自动生成接口

提供文件上传 → VLM 解析 → LLM 分析 → 返回结构化元数据的 API 端点。
"""

import logging
import os
import tempfile
import time
from typing import Optional
from urllib.parse import unquote, urlparse

import httpx
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field

from meta.metadata import analyze_file_metadata, save_metadata_result, SCHEMA_DEFINITIONS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/metadata", tags=["元数据管理"])


# ─── 请求/响应模型 ─────────────────────────────────────────────────────────────

class MetadataAnalyzeResponse(BaseModel):
    """元数据分析响应"""
    file_name: str = Field(..., description="文件名")
    file_ext: str = Field(..., description="文件扩展名")
    file_size: int = Field(0, description="文件大小（字节）")
    vlm_parse: Optional[dict] = Field(None, description="VLM 解析信息")
    common_metadata: dict = Field(default_factory=dict, description="通用元数据")
    schema_info: dict = Field(default_factory=dict, description="Schema 分类信息")
    category_results: list = Field(default_factory=list, description="目录分类候选列表")
    schema_metadata: dict = Field(default_factory=dict, description="Schema 专属元数据")
    candidates: list = Field(default_factory=list, description="未命中字典的原值候选列表")
    schema_definition: Optional[dict] = Field(None, description="匹配 Schema 的字段定义")
    total_time_ms: float = Field(0, description="总耗时（毫秒）")
    success: bool = Field(True, description="是否成功")
    error: Optional[str] = Field(None, description="错误信息")


class SchemaListItem(BaseModel):
    """Schema 列表项"""
    name: str
    description: str
    classification_field: Optional[str] = None
    classification_options: list = []
    fields: dict = {}


class SchemaListResponse(BaseModel):
    """Schema 列表响应"""
    total: int
    schemas: list


# ─── 辅助函数 ─────────────────────────────────────────────────────────────────────

def _extract_filename_from_url(url: str) -> str:
    """
    从 URL 中提取文件名。

    策略：
      1. 取 URL path 的最后一截作为文件名
      2. URL decode 处理中文等特殊字符
      3. 无法提取时回退为 'downloaded_file'
    """
    try:
        parsed = urlparse(url)
        path = unquote(parsed.path)  # URL 解码
        # 取路径最后一截
        name = path.rsplit("/", 1)[-1] if "/" in path else path
        # 去掉 query 参数干扰（极端情况）
        name = name.split("?")[0]
        if name and "." in name:
            return name
    except Exception:
        pass
    return "downloaded_file"


# ─── 接口 ─────────────────────────────────────────────────────────────────────
#（上传文件，VLM 解析 + LLM 分析，返回元数据）
@router.post(
    "/analyze",
    response_model=MetadataAnalyzeResponse,
    summary="AI 元数据分析（VLM 元数据提取）",
)
async def analyze_metadata(
    file: UploadFile = File(None, description="上传的文件（支持 PDF/图片/Office/文本等），与 file_url 二选一"),
    file_url: Optional[str] = Form(None, description="文件下载 URL，与 file 二选一"),
    dpi: int = Form(150, description="VLM 渲染 DPI（越高越清晰，但耗时越大）"),
    max_pages: int = Form(20, description="VLM 最大解析页数"),
    max_content_chars: int = Form(15000, description="送入 LLM 分析的最大字符数"),
):
    """
    **AI 元数据自动生成接口**
    
    支持两种文件输入方式（二选一）：
    - **file**：直接上传文件
    - **file_url**：提供文件下载 URL，服务端自动下载
    
    流程：
    1. 接收文件（上传或 URL 下载），保存到临时目录
    2. 使用多模态 VL 模型（Qwen3.6-27B-FP8）直接“看”文件，解析文件内容
    3. Agent Step 1: LLM 判断文档类型（16 种 Schema 之一）
    4. Agent Step 2: LLM 根据匹配 Schema 提取元数据字段
    5. 返回完整的结构化元数据

    支持的 16 种 Schema 类型：
    - Research（研究分析）、Policy（制度规范）、Meeting（会议知识）
    - PeriodicReport（周期报告）、BusinessAnalysis（经营分析）
    - Report（报告与披露）、TradingStrategy（交易策略/套保）
    - CustomerDocument（客商材料）、CustomerRiskDocument（客商尽调/风险材料）
    - Project（项目知识）、Guide（培训与操作指导）
    - InternalAudit（内审）、HonorReport（荣誉报道）
    - Records（记录/台账/单证）、Risk（风险知识）、Legal（法律合规）
    """
    # 规范化：空字符串或无有效协议的值视为 None，确保二选一逻辑正确
    if file_url is not None:
        file_url = file_url.strip() or None
        if file_url is not None and not file_url.lower().startswith(("http://", "https://")):
            logger.warning(f"[metadata_api] file_url 缺少 http/https 协议，忽略: '{file_url}'")
            file_url = None

    # 校验：file 和 file_url 至少提供一个
    if not file and not file_url:
        raise HTTPException(
            status_code=400,
            detail="必须提供 file（上传文件）或 file_url（文件下载 URL）之一"
        )

    tmp_dir = tempfile.mkdtemp(prefix="metadata_")
    file_path = None

    try:
        # ── 方式 1：通过 URL 下载文件 ──
        if file_url:
            file_name = _extract_filename_from_url(file_url)
            file_path = os.path.join(tmp_dir, file_name)

            logger.info(f"[metadata_api] 开始下载文件: {file_url}")
            t_dl = time.time()

            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                resp = await client.get(file_url)
                resp.raise_for_status()

            content = resp.content
            if not content:
                raise HTTPException(status_code=400, detail=f"URL 下载内容为空: {file_url}")

            with open(file_path, "wb") as f:
                f.write(content)

            dl_time_ms = round((time.time() - t_dl) * 1000, 1)
            logger.info(f"[metadata_api] 文件下载完成: {file_name}, "
                        f"size={len(content)} bytes, download_time={dl_time_ms}ms")

        # ── 方式 2：直接上传文件 ──
        else:
            file_name = file.filename or "unknown_file"
            file_path = os.path.join(tmp_dir, file_name)

            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="上传文件为空")

            with open(file_path, "wb") as f:
                f.write(content)

            logger.info(f"[metadata_api] 收到上传文件: {file_name}, "
                        f"size={len(content)} bytes")

        logger.info(f"[metadata_api] dpi={dpi}, max_pages={max_pages}, "
                    f"max_content_chars={max_content_chars}")

        # 调用元数据分析服务（Agent 架构：分类 + 提取两步分离）
        t0 = time.time()
        logger.info(f"[metadata_api] ====== 开始调用元数据分析服务 ======")
        logger.info(f"[metadata_api] 参数: file={file_name}, dpi={dpi}, "
                    f"max_pages={max_pages}, max_content_chars={max_content_chars}")
        result = await analyze_file_metadata(
            file_path=file_path,
            file_name=file_name,
            dpi=dpi,
            max_pages=max_pages,
            max_content_chars=max_content_chars,
        )
        api_time_ms = round((time.time() - t0) * 1000, 1)

        # 响应摘要日志
        success = result.get("success", False)
        schema_code = result.get("schema_info", {}).get("schema_code", "N/A")
        schema_name = result.get("schema_info", {}).get("schema_name", "N/A")
        common_count = len(result.get("common_metadata", {}))
        schema_count = len(result.get("schema_metadata", {}))
        candidates_count = len(result.get("candidates", []))
        total_ms = result.get("total_time_ms", 0)
        logger.info(f"[metadata_api] ====== 分析完成 ======")
        logger.info(f"[metadata_api] 结果摘要: "
                    f"file={file_name}, success={success}, "
                    f"schema={schema_code}({schema_name}), "
                    f"common_fields={common_count}, "
                    f"schema_fields={schema_count}, "
                    f"candidates={candidates_count}, "
                    f"service_total={total_ms}ms, "
                    f"api_time={api_time_ms}ms")

        # 保存元数据结果到 meta/test/ 目录（时间前缀.json）
        try:
            saved_path = save_metadata_result(result)
            logger.info(f"[metadata_api] 元数据结果已保存: {saved_path}")
        except Exception as e:
            logger.error(f"[metadata_api] 保存元数据结果失败: {e}", exc_info=True)

        return result

    except HTTPException:
        raise
    except httpx.HTTPStatusError as e:
        logger.error(f"[metadata_api] 文件下载失败: HTTP {e.response.status_code} "
                     f"(url={file_url})")
        raise HTTPException(
            status_code=400,
            detail=f"文件下载失败: HTTP {e.response.status_code}"
        )
    except httpx.RequestError as e:
        logger.error(f"[metadata_api] 文件下载请求异常: {type(e).__name__}: {e} (url={file_url})")
        raise HTTPException(
            status_code=400,
            detail=f"文件下载失败: 无法连接目标服务器 (url={file_url}, 原因: {type(e).__name__}: {e})"
        )
    except Exception as e:
        logger.error(f"[metadata_api] 元数据分析失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"元数据分析失败: {str(e)}")
    finally:
        # 清理临时文件
        try:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
            os.rmdir(tmp_dir)
        except OSError:
            pass


@router.get(
    "/schemas",
    response_model=SchemaListResponse,
    summary="获取所有 Schema 定义列表",
)
async def list_schemas():
    """
    返回系统中所有 16 个 Schema 的定义信息，包括：
    - Schema 名称和描述
    - 分类字段和可选值
    - 每个 Schema 的专属字段定义（字段名、类型、描述）
    """
    schemas = []
    for name, info in SCHEMA_DEFINITIONS.items():
        schemas.append(SchemaListItem(
            name=name,
            description=info["description"],
            classification_field=info.get("classification_field"),
            classification_options=info.get("classification_options", []),
            fields={k: {"type": v["type"], "description": v["description"],
                        **({"options": v["options"]} if "options" in v else {})}
                    for k, v in info["fields"].items()},
        ))

    return SchemaListResponse(total=len(schemas), schemas=schemas)


@router.get(
    "/schemas/{schema_name}",
    summary="获取指定 Schema 的详细定义",
)
async def get_schema_detail(schema_name: str):
    """
    获取指定 Schema 的完整字段定义。
    schema_name 可选值（16 种）：
    Research, PeriodicReport, BusinessAnalysis, Policy, Meeting,
    CustomerDocument, CustomerRiskDocument, Report, TradingStrategy,
    Project, Guide, InternalAudit, HonorReport, Records, Risk, Legal
    """
    if schema_name not in SCHEMA_DEFINITIONS:
        raise HTTPException(
            status_code=404,
            detail=f"Schema '{schema_name}' 不存在。"
                   f"可选值: {list(SCHEMA_DEFINITIONS.keys())}"
        )

    info = SCHEMA_DEFINITIONS[schema_name]
    return {
        "name": schema_name,
        "description": info["description"],
        "classification_field": info.get("classification_field"),
        "classification_options": info.get("classification_options", []),
        "fields": {k: v for k, v in info["fields"].items()},
        "field_count": len(info["fields"]),
    }
