"""
meta/agent/state.py
===================
定义元数据生成 Agent 的全局状态结构。

状态流转：
  vlm_parse → classify_schema → extract_metadata → assemble_result
"""

from typing import Dict, Any, Optional, TypedDict


class MetadataAgentState(TypedDict, total=False):
    """
    元数据生成 Agent 全局状态

    Pipeline 各阶段:
      vlm_parse         → VLM 多模态解析文件
      classify_schema   → LLM 匹配 16 个 Schema 之一
      extract_metadata  → LLM 按 Schema 提取元数据字段
      assemble_result   → 汇总最终结果
    """

    # ── 输入 ──
    file_path: str
    file_name: str
    file_ext: str
    file_size: int
    dpi: int
    max_pages: int
    max_content_chars: int

    # ── vlm_parse 输出 ──
    vlm_result: Dict[str, Any]        # VLM 完整解析结果
    plain_text: str                    # VLM 提取的纯文本
    vlm_info: Dict[str, Any]          # VLM 解析元信息 (page_count, parse_time_ms, model)

    # ── classify_schema 输出 ──
    schema_code: str                   # 匹配的 Schema 英文编码 (如 Research)
    schema_name: str                   # Schema 中文名称 (如 研究分析)
    schema_reasoning: str              # 分类判断理由
    classification_time_ms: float      # 分类耗时
    classification_response_raw: str   # LLM 分类原始响应
    category_results: list             # 目录分类候选列表 [{primary_category, secondary_category, confidence, reason}, ...]

    # ── extract_metadata 输出 ──
    core_metadata: Dict[str, Any]      # 共享字段 (title, summary, tags, ...)
    schema_metadata: Dict[str, Any]    # Schema 专属字段
    candidates: list                   # 字典未命中的候选值
    extraction_time_ms: float          # 提取耗时
    extraction_response_raw: str       # LLM 提取原始响应

    # ── assemble_result 输出 ──
    final_result: Dict[str, Any]       # 最终汇总结果

    # ── 异常 ──
    error: Optional[str]
