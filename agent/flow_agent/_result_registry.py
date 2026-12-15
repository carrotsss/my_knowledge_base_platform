"""
flow_agent/_result_registry.py
==============================
模块级结果注册表 —— 解决 LangGraph astream_events 状态副本问题。

LangGraph 的 astream_events 在将状态传递给节点时创建新的 dict 副本，
导致通过 graph.state["key"] 注入的 mutable 对象无法被节点访问。

通过 session_id 注册表，SSE 层（api.py）与 aggregator 节点（nodes.py）
共享同一个 mutable dict，避免循环导入（api → workflow → nodes）。
"""

from typing import Dict, Any

# session_id → {citations: [...], all_sources: [...]}
result_sinks: Dict[str, Dict[str, Any]] = {}
