"""
metadata.py - AI 元数据自动生成服务（Agent 架构版）

使用 VLM 多模态解析文件内容，再通过两步 Agent 流水线生成结构化元数据：
  Step 1: Schema 分类 — LLM 判断文档属于 16 个 Schema 中的哪一个
  Step 2: 元数据提取 — LLM 根据匹配 Schema 提取专属字段

Agent 架构使用 LangGraph 编排：
  START → vlm_parse → classify_schema → extract_metadata → assemble_result → END

支持 16 种 Schema 类型（依据《知识中台-元数据治理设计规范》）：
  Research, Policy, Meeting, PeriodicReport, BusinessAnalysis,
  Report, TradingStrategy, CustomerDocument, CustomerRiskDocument,
  Project, Guide, InternalAudit, HonorReport, Records, Risk, Legal
"""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Dict, Any, List, Optional

from meta.agent.workflow import MetadataAgentGraph
from meta.agent.nodes import SCHEMA_METADATA, SCHEMA_EXTRACTION_FIELDS, SCHEMA_NAMESPACE
from sqlalchemy import (
    create_engine as _sa_create_engine,
    MetaData as _MetaData,
    Table as _Table,
    Column as _Column,
    Integer as _Integer,
    String as _String,
    Text as _Text,
    DateTime as _DateTime,
    text as _text,
)
from sqlalchemy.sql import func as _sa_func
from config.service_config import SCHEMA_DB_URL

# VLM/LLM 调用已移至 meta/agent/nodes.py，此处仅做服务编排

logger = logging.getLogger(__name__)

# 元数据结果输出目录
METADATA_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test")
# 全链路中间结果输出目录（按文件分目录）
METADATA_FULL_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


# ===================== 【元数据结果数据库持久化】 =====================
# 使用 knowledge_stage 数据库（与 Schema 定义同库）
# 表: t_doc_metadata_result

_meta_db_engine = None
_meta_db_table = None
_meta_db_initialized = False


def _get_meta_db_engine():
    """获取元数据结果数据库引擎（懒初始化）"""
    global _meta_db_engine
    if _meta_db_engine is None:
        try:
            _meta_db_engine = _sa_create_engine(SCHEMA_DB_URL, pool_pre_ping=True)
        except Exception as e:
            logger.warning(f"[metadata_service] 元数据数据库引擎创建失败: {e}")
    return _meta_db_engine


def _init_meta_db_table():
    """初始化元数据结果表（自动建表）"""
    global _meta_db_table, _meta_db_initialized
    if _meta_db_initialized:
        return
    _meta_db_initialized = True

    engine = _get_meta_db_engine()
    if engine is None:
        return

    metadata = _MetaData()
    _meta_db_table = _Table(
        "t_doc_metadata_result", metadata,
        _Column("id", _Integer, primary_key=True, autoincrement=True, comment="主键ID"),
        _Column("file_name", _String(500), nullable=False, comment="文件名"),
        _Column("file_ext", _String(50), comment="文件扩展名"),
        _Column("file_size", _Integer, comment="文件大小(字节)"),
        _Column("schema_code", _String(100), comment="Schema 编码"),
        _Column("schema_name", _String(200), comment="Schema 名称"),
        _Column("classification_reasoning", _Text, comment="分类判断理由"),
        _Column("title", _String(500), comment="文档标题(提取)"),
        _Column("summary", _Text, comment="文档摘要"),
        _Column("common_metadata_json", _Text, comment="共享元数据(JSON)"),
        _Column("schema_metadata_json", _Text, comment="Schema 专属元数据(JSON)"),
        _Column("candidates_json", _Text, comment="字典未命中候选值(JSON)"),
        _Column("vlm_model", _String(200), comment="VLM 模型名称"),
        _Column("vlm_page_count", _Integer, comment="VLM 解析页数"),
        _Column("vlm_parse_time_ms", _Integer, comment="VLM 解析耗时(ms)"),
        _Column("classification_time_ms", _Integer, comment="分类耗时(ms)"),
        _Column("extraction_time_ms", _Integer, comment="提取耗时(ms)"),
        _Column("total_time_ms", _Integer, comment="总耗时(ms)"),
        _Column("status", _String(20), nullable=False, default="SUCCESS", comment="状态: SUCCESS/FAILED"),
        _Column("error_message", _Text, comment="错误信息"),
        _Column("created_at", _DateTime, server_default=_sa_func.now(), comment="创建时间"),
    )

    try:
        metadata.create_all(engine)
        logger.info("[metadata_service] t_doc_metadata_result 表已就绪")
    except Exception as e:
        logger.error(f"[metadata_service] 创建 t_doc_metadata_result 表失败: {e}",
                     exc_info=True)


def save_metadata_to_db(result: Dict[str, Any]) -> Optional[int]:
    """
    将元数据分析结果保存到数据库 t_doc_metadata_result。

    成功和失败的分析均会记录，status 字段区分。

    Args:
        result: analyze_file_metadata 返回的完整结果

    Returns:
        插入记录的 ID，失败返回 None
    """
    _init_meta_db_table()
    engine = _get_meta_db_engine()
    if engine is None or _meta_db_table is None:
        logger.warning("[metadata_service] 元数据数据库不可用，跳过数据库保存")
        return None

    try:
        file_name = result.get("file_name", "")
        file_ext = result.get("file_ext", "")
        file_size = result.get("file_size", 0)
        schema_info = result.get("schema_info", {})
        schema_code = schema_info.get("schema_code", "")
        schema_name = schema_info.get("schema_name", "")
        reasoning = schema_info.get("reasoning", "")
        common_meta = result.get("common_metadata", {})
        schema_meta = result.get("schema_metadata", {})
        candidates = result.get("candidates", [])
        vlm_parse = result.get("vlm_parse") or {}
        success = result.get("success", False)
        error = result.get("error")

        title = common_meta.get("title", "") or ""
        summary = common_meta.get("summary", "") or ""

        vlm_model = vlm_parse.get("vlm_model", "") if isinstance(vlm_parse, dict) else ""
        vlm_page_count = vlm_parse.get("page_count", 0) if isinstance(vlm_parse, dict) else 0
        vlm_parse_time_ms = int(vlm_parse.get("parse_time_ms", 0) or 0) if isinstance(vlm_parse, dict) else 0
        classification_time_ms = int(schema_info.get("classification_time_ms", 0) or 0)
        extraction_time_ms = int(result.get("extraction_time_ms", 0) or 0)
        total_time_ms = int(result.get("total_time_ms", 0) or 0)

        common_metadata_json = json.dumps(common_meta, ensure_ascii=False) if common_meta else None
        schema_metadata_json = json.dumps(schema_meta, ensure_ascii=False) if schema_meta else None
        candidates_json = json.dumps(candidates, ensure_ascii=False) if candidates else None

        with engine.connect() as conn:
            insert_stmt = _meta_db_table.insert().values(
                file_name=file_name[:500] if file_name else "",
                file_ext=file_ext[:50] if file_ext else "",
                file_size=file_size,
                schema_code=schema_code[:100] if schema_code else "",
                schema_name=schema_name[:200] if schema_name else "",
                classification_reasoning=reasoning,
                title=title[:500] if title else "",
                summary=summary,
                common_metadata_json=common_metadata_json,
                schema_metadata_json=schema_metadata_json,
                candidates_json=candidates_json,
                vlm_model=vlm_model[:200] if vlm_model else "",
                vlm_page_count=vlm_page_count,
                vlm_parse_time_ms=vlm_parse_time_ms,
                classification_time_ms=classification_time_ms,
                extraction_time_ms=extraction_time_ms,
                total_time_ms=total_time_ms,
                status="SUCCESS" if success else "FAILED",
                error_message=str(error)[:2000] if error else None,
            )
            db_result = conn.execute(insert_stmt)
            conn.commit()
            record_id = db_result.inserted_primary_key[0]

        logger.info(f"[metadata_service] 元数据已保存到数据库: "
                    f"id={record_id}, file={file_name}, "
                    f"schema={schema_code}, status={'SUCCESS' if success else 'FAILED'}")
        return record_id

    except Exception as e:
        logger.error(f"[metadata_service] 保存元数据到数据库失败: {e}",
                     exc_info=True)
        return None


def save_metadata_result(result: Dict[str, Any], output_dir: str = None) -> str:
    """
    将元数据分析结果保存为 JSON 文件。

    文件名格式: YYYYMMDD_HHMMSS.json（时间前缀）

    Args:
        result: analyze_file_metadata 返回的完整结果
        output_dir: 输出目录，默认为 meta/test/

    Returns:
        保存的文件路径
    """
    target_dir = output_dir or METADATA_OUTPUT_DIR
    os.makedirs(target_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{timestamp_str}.json"
    file_path = os.path.join(target_dir, file_name)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"[metadata_service] 元数据结果已保存: {file_path}")
    return file_path


def save_all_metadata_results(
    result: Dict[str, Any],
    file_name: str,
    output_dir: str = None,
) -> List[str]:
    """
    将元数据分析的全链路中间结果保存为独立文件。

    输出目录结构:
        meta/output/{file_stem}_{YYYYMMDD_HHMMSS}/
        ├── 01_vlm_text.txt          # VLM 提取的纯文本
        ├── 02_classification.json   # LLM 分类原始响应 + 解析结果
        ├── 03_extraction.json       # LLM 提取原始响应 + 解析结果
        └── 04_final_result.json     # 最终汇总结果

    Args:
        result: analyze_file_metadata 返回的完整结果（含 intermediate_results）
        file_name: 原始文件名
        output_dir: 输出根目录，默认为 meta/output/

    Returns:
        保存的文件路径列表
    """
    target_root = output_dir or METADATA_FULL_OUTPUT_DIR
    os.makedirs(target_root, exist_ok=True)

    # 生成目录名: {file_stem}_{YYYYMMDD_HHMMSS}
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = os.path.splitext(file_name)[0]
    # 清理文件名中的非法字符
    safe_stem = re.sub(r'[\\/:*?"<>|]', '_', stem)
    # 截断过长文件名
    if len(safe_stem) > 80:
        safe_stem = safe_stem[:80]
    dir_name = f"{safe_stem}_{timestamp_str}"
    case_dir = os.path.join(target_root, dir_name)
    os.makedirs(case_dir, exist_ok=True)

    saved_files: List[str] = []
    intermediate = result.get("intermediate_results", {})

    # ---- 1. VLM 提取的纯文本 ----
    plain_text = intermediate.get("plain_text", "")
    if plain_text:
        txt_path = os.path.join(case_dir, "01_vlm_text.txt")
        vlm_model = (result.get("vlm_parse") or {}).get("vlm_model", "unknown")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"# 源文件: {file_name}\n")
            f.write(f"# 提取模型: {vlm_model}\n")
            f.write(f"# 文本长度: {len(plain_text)} 字符\n")
            f.write(f"# {'=' * 60}\n\n")
            f.write(plain_text)
        saved_files.append(txt_path)
        logger.info(f"[metadata_service] [全链路保存] VLM 文本 → {txt_path}")

    # ---- 2. Schema 分类结果 ----
    classification_raw = intermediate.get("classification_response_raw", "")
    if classification_raw:
        cls_path = os.path.join(case_dir, "02_classification.json")
        schema_info = result.get("schema_info", {})
        cls_data = {
            "_meta": {
                "source_file": file_name,
                "stage": "classify_schema",
                "schema_code": schema_info.get("schema_code", ""),
                "schema_name": schema_info.get("schema_name", ""),
                "classification_time_ms": schema_info.get("classification_time_ms", 0),
            },
            "llm_raw_response": classification_raw,
            "parsed_result": schema_info,
        }
        with open(cls_path, "w", encoding="utf-8") as f:
            json.dump(cls_data, f, ensure_ascii=False, indent=2)
        saved_files.append(cls_path)
        logger.info(f"[metadata_service] [全链路保存] 分类结果 → {cls_path}")

    # ---- 3. 元数据提取结果 ----
    extraction_raw = intermediate.get("extraction_response_raw", "")
    if extraction_raw:
        ext_path = os.path.join(case_dir, "03_extraction.json")
        ext_data = {
            "_meta": {
                "source_file": file_name,
                "stage": "extract_metadata",
                "schema_code": result.get("schema_info", {}).get("schema_code", ""),
                "common_fields_count": len(result.get("common_metadata", {})),
                "schema_fields_count": len(result.get("schema_metadata", {})),
                "candidates_count": len(result.get("candidates", [])),
                "extraction_time_ms": result.get("extraction_time_ms", 0),
            },
            "llm_raw_response": extraction_raw,
            "parsed_result": {
                "common_metadata": result.get("common_metadata", {}),
                "schema_metadata": result.get("schema_metadata", {}),
                "candidates": result.get("candidates", []),
            },
        }
        with open(ext_path, "w", encoding="utf-8") as f:
            json.dump(ext_data, f, ensure_ascii=False, indent=2)
        saved_files.append(ext_path)
        logger.info(f"[metadata_service] [全链路保存] 提取结果 → {ext_path}")

    # ---- 4. 最终汇总结果（去除中间结果避免冗余）----
    final_path = os.path.join(case_dir, "04_final_result.json")
    final_to_save = {k: v for k, v in result.items() if k != "intermediate_results"}
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(final_to_save, f, ensure_ascii=False, indent=2)
    saved_files.append(final_path)
    logger.info(f"[metadata_service] [全链路保存] 最终结果 → {final_path}")

    logger.info(f"[metadata_service] [全链路保存] 完成: "
                f"{len(saved_files)} 个文件 → {case_dir}")
    return saved_files


# ===================== 【16 Schema 定义（兼容 API 接口）】 =====================
# 从 agent/nodes.py 的 SCHEMA_METADATA + SCHEMA_EXTRACTION_FIELDS 构建
# 保持与 metadata_api.py 的 SCHEMA_DEFINITIONS 接口兼容

SCHEMA_DEFINITIONS: Dict[str, Dict[str, Any]] = {}

for _code, _meta in SCHEMA_METADATA.items():
    _fields = {}
    for _f in SCHEMA_EXTRACTION_FIELDS.get(_code, []):
        _fname, _required, _multi, _method = _f[0], _f[1], _f[2], _f[3]
        _hint = _f[5] if len(_f) >= 6 else _f[4]  # 兼容 5/6 元组
        _fields[_fname] = {
            "type": _method,
            "description": _hint,
            "required": _required == "是",
            "multi": _multi == "是",
        }
    SCHEMA_DEFINITIONS[_code] = {
        "description": f"{_meta['name']}（{_meta['typical']}）",
        "classification_field": None,
        "classification_options": [],
        "fields": _fields,
        "namespace": SCHEMA_NAMESPACE.get(_code, _code.lower()),
    }


# ===================== 【核心服务函数】 =====================

async def analyze_file_metadata(
    file_path: str,
    file_name: str,
    dpi: int = 150,
    max_pages: int = 40,
    max_content_chars: int = 15000,
) -> Dict[str, Any]:
    """
    使用 VLM 解析文件，再通过两步 Agent 生成元数据。

    流程：
      1. VLM 多模态解析文件 → 纯文本
      2. LLM Schema 分类 → 匹配 16 个 Schema 之一
      3. LLM 元数据提取 → 按匹配 Schema 提取 core + 专属字段
      4. 汇总返回结构化结果

    Args:
        file_path: 文件路径
        file_name: 文件名
        dpi: VLM 渲染 DPI
        max_pages: VLM 最大页数
        max_content_chars: 送入 LLM 的最大字符数

    Returns:
        {
            "file_name": "文件名",
            "file_ext": ".pdf",
            "file_size": 12345,
            "vlm_parse": {"page_count": 10, "parse_time_ms": 5000, "vlm_model": "..."},
            "schema_info": {"schema_code": "Research", "schema_name": "研究分析", ...},
            "common_metadata": {"title": ..., "summary": ..., ...},
            "schema_metadata": {"research_type": "行业研究", ...},
            "candidates": [...],
            "total_time_ms": 12345.6,
            "success": True,
            "error": None,
        }
    """
    t0 = time.time()
    file_ext = os.path.splitext(file_name)[1].lower()
    file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0

    logger.info(f"[metadata_service] ====== 开始元数据分析 ======")
    logger.info(f"[metadata_service] 输入: {file_name} "
                f"(ext={file_ext}, size={file_size}B, dpi={dpi}, "
                f"max_pages={max_pages}, max_chars={max_content_chars})")
    logger.info(f"[metadata_service] 文件路径: {file_path}")

    # 构建 Agent 工作流
    logger.info(f"[metadata_service] 构建 Agent 工作流 ...")
    graph = MetadataAgentGraph(
        file_path=file_path,
        file_name=file_name,
        dpi=dpi,
        max_pages=max_pages,
        max_content_chars=max_content_chars,
    )

    try:
        t_agent = time.time()
        logger.info(f"[metadata_service] 开始执行 Agent 工作流 ...")
        result = await graph.async_run()
        agent_ms = round((time.time() - t_agent) * 1000, 1)
        logger.info(f"[metadata_service] Agent 工作流执行完成, "
                    f"agent_time={agent_ms}ms")
    except Exception as e:
        logger.error(f"[metadata_service] Agent 执行失败: {e}", exc_info=True)
        total_time_ms = round((time.time() - t0) * 1000, 1)
        return {
            "file_name": file_name,
            "file_ext": file_ext,
            "file_size": file_size,
            "vlm_parse": None,
            "schema_info": {},
            "common_metadata": {},
            "schema_metadata": {},
            "candidates": [],
            "schema_definition": None,
            "total_time_ms": total_time_ms,
            "success": False,
            "error": f"Agent 执行失败: {e}",
        }

    # 从 Agent 结果中提取 final_result
    final_result = result.get("final_result", {})
    logger.info(f"[metadata_service] Agent 结果 state keys: "
                f"{list(result.keys())}, "
                f"final_result keys: {list(final_result.keys()) if final_result else 'empty'}")

    # 补充 schema_definition（匹配 Schema 的字段定义）
    schema_code = final_result.get("schema_info", {}).get("schema_code", "")
    schema_name = final_result.get("schema_info", {}).get("schema_name", "")
    schema_def = SCHEMA_DEFINITIONS.get(schema_code)
    if schema_def:
        final_result["schema_definition"] = {
            "description": schema_def["description"],
            "fields": schema_def["fields"],
        }
        logger.info(f"[metadata_service] 已附加 schema_definition: "
                    f"{schema_code} ({len(schema_def.get('fields', {}))} 个字段)")
    else:
        final_result["schema_definition"] = None
        if schema_code:
            logger.warning(f"[metadata_service] schema_definition 未找到: {schema_code}")

    # 补充文件基础信息（Agent 内部已有，这里确保完整）
    final_result.setdefault("file_name", file_name)
    final_result.setdefault("file_ext", file_ext)
    final_result.setdefault("file_size", file_size)

    total_time_ms = round((time.time() - t0) * 1000, 1)
    final_result["total_time_ms"] = total_time_ms

    # 详细结果日志
    common_meta = final_result.get("common_metadata", {})
    schema_meta = final_result.get("schema_metadata", {})
    candidates = final_result.get("candidates", [])
    vlm_info = final_result.get("vlm_parse") or {}

    logger.info(f"[metadata_service] ------ 分析结果摘要 ------")
    logger.info(f"[metadata_service] Schema: {schema_code} ({schema_name})")
    logger.info(f"[metadata_service] VLM: pages={vlm_info.get('page_count', 'N/A')}, "
                f"parse_time={vlm_info.get('parse_time_ms', 'N/A')}ms, "
                f"model={vlm_info.get('vlm_model', 'N/A')}")
    logger.info(f"[metadata_service] 共享字段: {len(common_meta)} 个 "
                f"(title={common_meta.get('title', 'N/A')[:30]}, "
                f"tags={common_meta.get('tags', [])}, "
                f"business_domain={common_meta.get('business_domain', 'N/A')})")
    logger.info(f"[metadata_service] 专属字段: {len(schema_meta)} 个 "
                f"({dict((k, v) for k, v in list(schema_meta.items())[:5])})")
    if candidates:
        logger.info(f"[metadata_service] 候选值: {len(candidates)} 个 "
                    f"({[(c.get('field'), c.get('value')) for c in candidates[:3]]})")
    logger.info(f"[metadata_service] ====== 分析完成 ====== "
                f"success={final_result.get('success')}, "
                f"total_time={total_time_ms}ms")

    # 自动保存全链路中间结果
    try:
        saved_files = save_all_metadata_results(final_result, file_name)
        logger.info(f"[metadata_service] 全链路结果已保存: {len(saved_files)} 个文件")
    except Exception as e:
        logger.error(f"[metadata_service] 保存全链路结果失败 (不影响主流程): {e}",
                     exc_info=True)

    # 保存元数据结果到数据库
    try:
        record_id = save_metadata_to_db(final_result)
        if record_id:
            logger.info(f"[metadata_service] 元数据已持久化到数据库: id={record_id}")
    except Exception as e:
        logger.error(f"[metadata_service] 保存元数据到数据库失败 (不影响主流程): {e}",
                     exc_info=True)

    return final_result


def analyze_file_metadata_sync(
    file_path: str,
    file_name: str,
    dpi: int = 150,
    max_pages: int = 40,
    max_content_chars: int = 15000,
) -> Dict[str, Any]:
    """
    analyze_file_metadata 的同步包装器。

    适用于非异步上下文（如脚本调用、测试等）。
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # 已在事件循环中，创建新线程运行
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(
                asyncio.run,
                analyze_file_metadata(
                    file_path, file_name, dpi, max_pages, max_content_chars,
                ),
            )
            return future.result()
    else:
        return asyncio.run(
            analyze_file_metadata(
                file_path, file_name, dpi, max_pages, max_content_chars,
            )
        )
