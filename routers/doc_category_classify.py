"""
doc_category_classify.py - 文档目录分类智能识别接口

功能：
  1. 使用 VLM 多模态解析或文本提取获取文件内容
  2. 从 category_config 表获取所有目录分类
  3. 调用 LLM 分析文档内容，智能匹配最合适的目录分类
  4. 返回分类结果（含一级/二级目录）

接口：
  POST /api/doc-category/classify       - 上传文件并分类
  POST /api/doc-category/classify-path  - 指定服务器文件路径并分类
  GET  /api/doc-category/categories     - 获取所有目录分类列表
"""

import os
import json
import uuid
import shutil
import logging
import time

from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/doc-category",
    tags=["文档目录分类"],
)

# ===================== 【数据库连接】 =====================

from config.service_config import SCHEMA_DB_URL
from sqlalchemy import create_engine, text

_schema_engine = None


def _get_schema_engine():
    """延迟创建 Schema 数据库引擎"""
    global _schema_engine
    if _schema_engine is None:
        _schema_engine = create_engine(
            SCHEMA_DB_URL,
            pool_pre_ping=True,
            pool_recycle=3600,
        )
        logger.info(f"[doc_category] Schema 数据库引擎已创建: {SCHEMA_DB_URL.split('@')[-1]}")
    return _schema_engine


# ===================== 【临时文件管理】 =====================

_TEMP_UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "uploads", "doc_category_tmp"
)
os.makedirs(_TEMP_UPLOAD_DIR, exist_ok=True)


def _save_upload_file(upload_file: UploadFile) -> str:
    """保存上传文件到临时目录，返回绝对路径"""
    file_id = uuid.uuid4().hex[:12]
    ext = os.path.splitext(upload_file.filename or ".tmp")[1].lower()
    save_name = f"{file_id}{ext}"
    save_path = os.path.join(_TEMP_UPLOAD_DIR, save_name)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(upload_file.file, f)
    return save_path


def _cleanup_file(file_path: str):
    """清理临时文件"""
    try:
        if file_path and os.path.isfile(file_path):
            os.remove(file_path)
    except Exception as e:
        logger.warning(f"[doc_category] 清理临时文件失败: {file_path}, {e}")


# ===================== 【数据模型】 =====================

class CategoryInfo(BaseModel):
    """目录分类信息"""
    id: int = Field(description="分类ID")
    parent_id: Optional[int] = Field(None, description="父分类ID")
    category_code: str = Field(description="分类编码")
    category_name: str = Field(description="分类名称")
    level: int = Field(description="分类级别：1-一级 2-二级 3-三级")


class ClassifyResult(BaseModel):
    """单个分类候选"""
    primary_category: str = Field("", description="一级目录名称")
    primary_category_id: Optional[int] = Field(None, description="一级目录ID")
    secondary_category: str = Field("", description="二级目录名称")
    secondary_category_id: Optional[int] = Field(None, description="二级目录ID")
    confidence: str = Field("", description="置信度：high/medium/low")
    reason: str = Field("", description="分类理由")


class ClassifyResponse(BaseModel):
    """完整响应"""
    file_name: str = Field(description="文件名")
    file_type: str = Field("", description="文件类型")
    plain_text_preview: str = Field("", description="提取文本预览（前500字符）")
    categories: List[CategoryInfo] = Field(default_factory=list, description="所有可用目录列表")
    classify_results: List[ClassifyResult] = Field(default_factory=list, description="分类结果列表（按置信度降序，最多3个候选）")
    parse_time_ms: float = Field(0, description="文件解析耗时(ms)")
    classify_time_ms: float = Field(0, description="LLM分类耗时(ms)")
    total_time_ms: float = Field(0, description="总耗时(ms)")


# ===================== 【核心功能函数】 =====================

def _fetch_categories() -> List[dict]:
    """
    从 category_config 表获取所有启用的目录分类。

    Returns:
        [{"id": 1, "parent_id": None, "category_code": "...",
          "category_name": "...", "level": 1}, ...]
    """
    engine = _get_schema_engine()
    sql = text("""
        SELECT id, parent_id, category_code, category_name, level
        FROM category_config
        WHERE status = 1
        ORDER BY level, sort_order, id
    """)
    with engine.connect() as conn:
        result = conn.execute(sql)
        rows = result.fetchall()

    categories = []
    for row in rows:
        categories.append({
            "id": row[0],
            "parent_id": row[1],
            "category_code": row[2],
            "category_name": row[3],
            "level": row[4],
        })

    logger.info(f"[doc_category] 从数据库获取到 {len(categories)} 个目录分类")
    return categories


def _parse_file_content(file_path: str) -> dict:
    """
    解析文件内容。

    优先使用 VLM 多模态解析，失败时回退到文本提取。

    Args:
        file_path: 文件绝对路径

    Returns:
        {"plain_text": "...", "file_type": "...", "parse_time_ms": ..., "parse_method": "..."}
    """
    from rag.llm_client import parse_file_with_vlm

    t0 = time.time()

    # 1. 尝试 VLM 多模态解析
    try:
        result = parse_file_with_vlm(file_path)
        plain_text = result.get("plain_text", "")
        parse_time_ms = result.get("parse_time_ms", 0)
        file_type = result.get("file_type", "")

        if plain_text and plain_text.strip():
            logger.info(
                f"[doc_category] VLM 解析成功: {os.path.basename(file_path)}, "
                f"text_len={len(plain_text)}, parse_time={parse_time_ms}ms"
            )
            return {
                "plain_text": plain_text,
                "file_type": file_type,
                "parse_time_ms": parse_time_ms,
                "parse_method": "vlm_multimodal",
            }
    except Exception as e:
        logger.warning(f"[doc_category] VLM 解析失败，回退文本提取: {e}")

    # 2. 回退：直接读取文本内容
    plain_text = ""
    ext = os.path.splitext(file_path)[1].lower()
    text_exts = {".txt", ".md", ".csv", ".tsv", ".html", ".htm", ".rst", ".rtf"}

    if ext in text_exts:
        for enc in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    plain_text = f.read()
                break
            except UnicodeDecodeError:
                continue
    elif ext in {".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}:
        try:
            from rag.llm_client import _extract_office_text
            plain_text = _extract_office_text(file_path, ext)
        except Exception as e:
            logger.warning(f"[doc_category] Office 文本提取失败: {e}")

    parse_time_ms = round((time.time() - t0) * 1000, 1)

    if not plain_text or not plain_text.strip():
        raise RuntimeError(f"无法提取文件内容: {os.path.basename(file_path)}")

    logger.info(
        f"[doc_category] 文本提取完成: {os.path.basename(file_path)}, "
        f"text_len={len(plain_text)}, parse_time={parse_time_ms}ms"
    )
    return {
        "plain_text": plain_text,
        "file_type": ext.lstrip("."),
        "parse_time_ms": parse_time_ms,
        "parse_method": "text_extraction",
    }


def _classify_with_llM(
    plain_text: str,
    file_name: str,
    categories: List[dict],
) -> dict:
    """
    调用 LLM 分析文档内容，匹配最合适的目录分类。

    Args:
        plain_text: 提取的文档内容
        file_name: 文件名
        categories: 目录分类列表

    Returns:
        {"primary_category": "...", "primary_category_id": ...,
         "secondary_category": "...", "secondary_category_id": ...,
         "confidence": "...", "reason": "..."}
    """
    from rag.llm_client import call_llm

    # 构建分类目录文本
    cat_by_level = {}
    id_map = {}
    for cat in categories:
        level = cat["level"]
        if level not in cat_by_level:
            cat_by_level[level] = []
        cat_by_level[level].append(cat["category_name"])
        id_map[cat["category_name"]] = cat

    # 构建层级目录描述
    level1_cats = cat_by_level.get(1, [])
    level2_map = {}
    for cat in categories:
        if cat["level"] == 2 and cat.get("parent_id"):
            # 找到父分类名称
            parent = next((c for c in categories if c["id"] == cat["parent_id"]), None)
            if parent:
                parent_name = parent["category_name"]
                if parent_name not in level2_map:
                    level2_map[parent_name] = []
                level2_map[parent_name].append(cat["category_name"])

    dir_text_parts = []
    for l1_name in level1_cats:
        dir_text_parts.append(f"  {l1_name}")
        if l1_name in level2_map:
            for l2_name in level2_map[l1_name]:
                dir_text_parts.append(f"    ├── {l2_name}")

    dir_text = "\n".join(dir_text_parts)

    # 截断文本（避免超出 token 限制）
    max_content_len = 4000
    content_preview = plain_text[:max_content_len]
    if len(plain_text) > max_content_len:
        content_preview += "\n\n... [内容过长，已截断]"

    prompt = f"""请根据以下文档的文件名和内容，分析该文档最应该归属到哪个目录分类下。

## 可用目录结构
{dir_text}

## 文件名
{file_name}

## 文档内容（可能已截断）
{content_preview}

## 要求
1. 分析文档的核心主题、关键词和业务领域
2. 从上述目录结构中选择最匹配的一级分类和二级分类（如果有二级分类的话）
3. 给出置信度评估：
   - high: 文档内容明确属于该分类
   - medium: 文档内容与该分类有较强关联，但可能有其他合适的分类
   - low: 文档内容与该分类关联较弱，或文档内容不足以做出准确判断
4. 简要说明分类理由

请严格按以下 JSON 格式输出，不要添加任何其他内容：
{{"results": [
  {{"primary_category": "一级分类名称", "secondary_category": "二级分类名称（无则留空）", "confidence": "high/medium/low", "reason": "分类理由"}},
  {{"primary_category": "...", "secondary_category": "...", "confidence": "...", "reason": "..."}},
  {{"primary_category": "...", "secondary_category": "...", "confidence": "...", "reason": "..."}}
]}}

要求：
- results 数组最多 3 个元素，按匹配度从高到低排列
- 每个元素的 confidence 必须不同（第一个 high，后续 medium/low）
- 如果文档主题明确，可以只返回 1-2 个候选"""

    t0 = time.time()
    response = call_llm(
        prompt=prompt,
        max_tokens=512,
        temperature=0.1,
        system_prompt="你是一个专业的文档分类助手，负责将文档归类到最合适的目录分类。只输出 JSON 格式。",
    )
    classify_time_ms = round((time.time() - t0) * 1000, 1)

    logger.info(
        f"[doc_category] LLM 分类完成: file={file_name}, "
        f"classify_time={classify_time_ms}ms, response_len={len(response)}"
    )

    # 解析 LLM 返回的 JSON
    results = _parse_classify_response(response, categories)
    for r in results:
        r["classify_time_ms"] = classify_time_ms
    return results


def _parse_classify_response(response: str, categories: List[dict]) -> List[dict]:
    """
    解析 LLM 返回的分类 JSON，并匹配目录 ID。
    支持多分类结果（results 数组）和单分类结果（兼容旧格式）。

    Args:
        response: LLM 返回的原始文本
        categories: 目录分类列表

    Returns:
        分类结果列表 [{"primary_category": ..., "secondary_category": ..., ...}, ...]
    """
    default = [{
        "primary_category": "",
        "primary_category_id": None,
        "secondary_category": "",
        "secondary_category_id": None,
        "confidence": "low",
        "reason": "LLM 返回解析失败",
    }]

    if not response or not response.strip():
        return default

    text = response.strip()

    # 尝试提取 JSON
    data = None
    # 1. 直接解析
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 2. 提取 ```json ... ``` 代码块
        import re
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass
        if data is None:
            # 3. 提取第一个 { ... } 或 [ ... ]
            brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
            if brace_match:
                try:
                    data = json.loads(brace_match.group(0))
                except json.JSONDecodeError:
                    pass

    if data is None:
        logger.warning(f"[doc_category] LLM 返回内容无法解析为 JSON: {text[:200]}")
        return default

    # 兼容两种格式：
    # 新格式：{"results": [{...}, {...}]}
    # 旧格式：{"primary_category": "...", ...}
    if "results" in data and isinstance(data["results"], list):
        raw_items = data["results"]
    else:
        raw_items = [data]

    name_to_cat = {c["category_name"]: c for c in categories}
    id_to_cat = {c["id"]: c for c in categories}
    results = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue

        primary = (item.get("primary_category") or "").strip()
        secondary = (item.get("secondary_category") or "").strip()
        confidence = (item.get("confidence") or "low").strip()
        reason = (item.get("reason") or "").strip()

        # 匹配目录 ID
        primary_id = _match_category_id(primary, name_to_cat)
        if primary_id is not None and primary_id in id_to_cat:
            primary = id_to_cat[primary_id]["category_name"]

        secondary_id = _match_category_id(secondary, name_to_cat)
        if secondary_id is not None and secondary_id in id_to_cat:
            secondary = id_to_cat[secondary_id]["category_name"]

        results.append({
            "primary_category": primary,
            "primary_category_id": primary_id,
            "secondary_category": secondary,
            "secondary_category_id": secondary_id,
            "confidence": confidence if confidence in ("high", "medium", "low") else "low",
            "reason": reason,
        })

    return results if results else default


def _match_category_id(name: str, name_to_cat: dict) -> Optional[int]:
    """精确匹配 + 模糊匹配目录 ID"""
    if not name:
        return None
    if name in name_to_cat:
        return name_to_cat[name]["id"]
    # 模糊匹配
    for cat_name, cat in name_to_cat.items():
        if name and (name in cat_name or cat_name in name):
            return cat["id"]
    return None


# ===================== 【API 接口】 =====================

@router.post("/classify", summary="上传文件并智能分类目录")
async def classify_uploaded_file(
    file: UploadFile = File(..., description="上传的文档文件"),
):
    """
    上传文件，使用 VLM 多模态解析提取内容，然后调用 LLM 分析文档应归属的目录分类。

    流程：
    1. 保存上传文件
    2. VLM 多模态解析提取文件内容（失败时回退文本提取）
    3. 从 category_config 表获取所有目录分类
    4. LLM 分析文档内容，匹配最佳目录分类
    5. 返回分类结果
    """
    if not file.filename:
        return {"code": 400, "message": "未提供文件名"}

    file_path = None
    t_total = time.time()

    try:
        # 1. 保存上传文件
        file_path = _save_upload_file(file)
        file_name = os.path.basename(file_path)
        original_name = file.filename

        # 2. 解析文件内容
        parse_result = _parse_file_content(file_path)
        plain_text = parse_result["plain_text"]

        # 3. 获取目录分类列表
        categories = _fetch_categories()
        if not categories:
            return {"code": 400, "message": "目录分类列表为空，请先在 category_config 表中配置分类数据"}

        # 4. LLM 分类
        classify_result = _classify_with_llM(plain_text, original_name, categories)

        total_time_ms = round((time.time() - t_total) * 1000, 1)

        return {
            "code": 200,
            "message": "分类成功",
            "data": {
                "file_name": original_name,
                "file_type": parse_result["file_type"],
                "parse_method": parse_result["parse_method"],
                "plain_text_preview": plain_text[:500],
                "categories": [
                    {
                        "id": c["id"],
                        "parent_id": c["parent_id"],
                        "category_code": c["category_code"],
                        "category_name": c["category_name"],
                        "level": c["level"],
                    }
                    for c in categories
                ],
                "classify_results": classify_result,
                "parse_time_ms": parse_result["parse_time_ms"],
                "classify_time_ms": classify_result[0].get("classify_time_ms", 0) if classify_result else 0,
                "total_time_ms": total_time_ms,
            },
        }

    except ValueError as e:
        return {"code": 400, "message": str(e)}
    except ImportError as e:
        return {"code": 500, "message": f"依赖缺失: {e}"}
    except Exception as e:
        logger.error(f"[doc_category] 文件分类失败: {e}", exc_info=True)
        return {"code": 500, "message": f"分类失败: {str(e)}"}
    finally:
        _cleanup_file(file_path)


@router.post("/classify-path", summary="指定服务器文件路径并智能分类目录")
async def classify_file_by_path(
    file_path: str = Form(..., description="服务器上的文件绝对路径"),
):
    """
    指定服务器上已有文件的路径，解析内容并智能分类目录。

    适用于文件已在服务器上、无需重复上传的场景。
    """
    if not os.path.isfile(file_path):
        return {"code": 400, "message": f"文件不存在: {file_path}"}

    t_total = time.time()
    file_name = os.path.basename(file_path)

    try:
        # 1. 解析文件内容
        parse_result = _parse_file_content(file_path)
        plain_text = parse_result["plain_text"]

        # 2. 获取目录分类列表
        categories = _fetch_categories()
        if not categories:
            return {"code": 400, "message": "目录分类列表为空"}

        # 3. LLM 分类
        classify_result = _classify_with_llM(plain_text, file_name, categories)

        total_time_ms = round((time.time() - t_total) * 1000, 1)

        return {
            "code": 200,
            "message": "分类成功",
            "data": {
                "file_name": file_name,
                "file_path": file_path,
                "file_type": parse_result["file_type"],
                "parse_method": parse_result["parse_method"],
                "plain_text_preview": plain_text[:500],
                "categories": [
                    {
                        "id": c["id"],
                        "parent_id": c["parent_id"],
                        "category_code": c["category_code"],
                        "category_name": c["category_name"],
                        "level": c["level"],
                    }
                    for c in categories
                ],
                "classify_results": classify_result,
                "parse_time_ms": parse_result["parse_time_ms"],
                "classify_time_ms": classify_result[0].get("classify_time_ms", 0) if classify_result else 0,
                "total_time_ms": total_time_ms,
            },
        }

    except Exception as e:
        logger.error(f"[doc_category] 文件路径分类失败: {e}", exc_info=True)
        return {"code": 500, "message": f"分类失败: {str(e)}"}


@router.get("/categories", summary="获取所有目录分类列表")
async def get_categories():
    """
    从 category_config 表获取所有启用的目录分类，返回层级结构。
    """
    try:
        categories = _fetch_categories()

        # 构建层级结构
        tree = []
        cat_map = {c["id"]: {**c, "children": []} for c in categories}
        for cat in categories:
            node = cat_map[cat["id"]]
            parent_id = cat.get("parent_id")
            if parent_id and parent_id in cat_map:
                cat_map[parent_id]["children"].append(node)
            else:
                tree.append(node)

        return {
            "code": 200,
            "message": "success",
            "data": {
                "total": len(categories),
                "tree": tree,
                "flat": categories,
            },
        }

    except Exception as e:
        logger.error(f"[doc_category] 获取目录分类失败: {e}", exc_info=True)
        return {"code": 500, "message": f"获取目录分类失败: {str(e)}"}
