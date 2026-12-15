"""
meta/agent - 元数据生成 Agent

基于 LangGraph 的两步 Agent 架构：
  1. Schema 分类（匹配文档到 16 个 Schema 之一）
  2. 元数据提取（根据匹配 Schema 提取专属字段）

Pipeline:
  START → vlm_parse → classify_schema → extract_metadata → assemble_result → END
"""
