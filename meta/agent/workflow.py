"""
meta/agent/workflow.py
======================
构建元数据生成 Agent 的 LangGraph 工作流图。

图结构（线性流水线）：
  START → vlm_parse → classify_schema → extract_metadata → assemble_result → END

架构模式：
  - StateGraph + TypedDict 状态管理
  - 每个节点为独立异步函数
  - 通过 compile() / async_run() 暴露执行接口
"""

import sys
import os
import time
import logging
from langgraph.graph import StateGraph, START, END

# 确保项目根目录在 sys.path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from .state import MetadataAgentState
from .nodes import (
    vlm_parse_node,
    classify_schema_node,
    extract_metadata_node,
    assemble_result_node,
)

logger = logging.getLogger(__name__)


class MetadataAgentGraph:
    """
    元数据生成 Agent 工作流封装。

    Pipeline:
      vlm_parse → classify_schema → extract_metadata → assemble_result

    使用方式：
        graph = MetadataAgentGraph(
            file_path="/path/to/file.pdf",
            file_name="report.pdf",
        )
        result = await graph.async_run()
    """

    def __init__(
        self,
        file_path: str,
        file_name: str,
        dpi: int = 150,
        max_pages: int = 20,
        max_content_chars: int = 15000,
    ):
        file_ext = os.path.splitext(file_name)[1].lower()
        file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0

        logger.info(f"[metadata_workflow] 初始化 Agent: {file_name} "
                    f"(ext={file_ext}, size={file_size}, dpi={dpi}, "
                    f"max_pages={max_pages}, max_chars={max_content_chars})")

        self.state: MetadataAgentState = MetadataAgentState(
            file_path=file_path,
            file_name=file_name,
            file_ext=file_ext,
            file_size=file_size,
            dpi=dpi,
            max_pages=max_pages,
            max_content_chars=max_content_chars,
        )
        self.graph = StateGraph(MetadataAgentState)
        self._build_graph()

    def _build_graph(self):
        """注册节点并连线，每个节点包装为带状态流转日志的版本"""
        # 注册 4 个节点（包装为带状态流转日志的版本）
        self.graph.add_node("vlm_parse", self._wrap_node(
            vlm_parse_node, "vlm_parse",
            ["file_path", "file_name", "file_ext", "file_size", "dpi", "max_pages", "max_content_chars"],
            ["vlm_result", "plain_text", "vlm_info", "error"],
        ))
        self.graph.add_node("classify_schema", self._wrap_node(
            classify_schema_node, "classify_schema",
            ["file_name", "plain_text"],
            ["schema_code", "schema_name", "schema_reasoning", "classification_time_ms",
             "classification_response_raw", "error"],
        ))
        self.graph.add_node("extract_metadata", self._wrap_node(
            extract_metadata_node, "extract_metadata",
            ["file_name", "plain_text", "schema_code", "schema_name"],
            ["core_metadata", "schema_metadata", "candidates", "extraction_time_ms",
             "extraction_response_raw", "error"],
        ))
        self.graph.add_node("assemble_result", self._wrap_node(
            assemble_result_node, "assemble_result",
            ["file_name", "file_ext", "file_size", "vlm_info", "schema_code", "schema_name",
             "schema_reasoning", "classification_time_ms", "core_metadata", "schema_metadata",
             "candidates", "extraction_time_ms", "plain_text",
             "classification_response_raw", "extraction_response_raw"],
            ["final_result"],
        ))

        # 线性流水线
        self.graph.add_edge(START, "vlm_parse")
        self.graph.add_edge("vlm_parse", "classify_schema")
        self.graph.add_edge("classify_schema", "extract_metadata")
        self.graph.add_edge("extract_metadata", "assemble_result")
        self.graph.add_edge("assemble_result", END)

        logger.info("[metadata_workflow] 图构建完成: "
                    "START → vlm_parse → classify_schema → extract_metadata "
                    "→ assemble_result → END")

    @staticmethod
    def _wrap_node(func, node_name: str, input_keys: list, output_keys: list):
        """
        包装节点函数，在进入/退出时记录状态快照日志。

        Args:
            func: 原始节点函数
            node_name: 节点名称
            input_keys: 该节点读取的 state key 列表
            output_keys: 该节点写入的 state key 列表
        """
        import asyncio

        async def _wrapper(state: dict):
            # 进入日志：打印该节点关心的输入字段
            input_snapshot = {}
            for k in input_keys:
                v = state.get(k)
                if v is None:
                    continue
                # 截断过长值
                if isinstance(v, str) and len(v) > 100:
                    input_snapshot[k] = v[:100] + f"...({len(v)}chars)"
                elif isinstance(v, dict):
                    input_snapshot[k] = f"dict({len(v)}keys)"
                elif isinstance(v, list):
                    input_snapshot[k] = f"list({len(v)}items)"
                else:
                    input_snapshot[k] = v
            logger.info(f"[metadata_workflow] ▶ 进入节点 '{node_name}', "
                        f"输入: {input_snapshot}")

            t0 = time.time()
            result = func(state)
            elapsed = round((time.time() - t0) * 1000, 1)

            # 退出日志：打印该节点写入的输出字段
            if isinstance(result, dict):
                output_snapshot = {}
                for k in output_keys:
                    v = result.get(k)
                    if v is None:
                        continue
                    if isinstance(v, str) and len(v) > 100:
                        output_snapshot[k] = v[:100] + f"...({len(v)}chars)"
                    elif isinstance(v, dict):
                        output_snapshot[k] = f"dict({len(v)}keys)"
                    elif isinstance(v, list):
                        output_snapshot[k] = f"list({len(v)}items)"
                    else:
                        output_snapshot[k] = v
                logger.info(f"[metadata_workflow] ◀ 离开节点 '{node_name}', "
                            f"耗时={elapsed}ms, 输出: {output_snapshot}")
            else:
                logger.info(f"[metadata_workflow] ◀ 离开节点 '{node_name}', "
                            f"耗时={elapsed}ms, 返回类型={type(result).__name__}")

            return result

        return _wrapper

    def compile(self):
        return self.graph.compile()

    async def async_run(self):
        """异步调用：编译图 → 执行流水线 → 返回最终状态"""
        t0 = time.time()

        logger.info("[metadata_workflow] ====== 流水线启动 ======")
        logger.info(f"[metadata_workflow] 文件: {self.state.get('file_name')}, "
                    f"ext={self.state.get('file_ext')}, "
                    f"size={self.state.get('file_size')}B, "
                    f"dpi={self.state.get('dpi')}, "
                    f"max_pages={self.state.get('max_pages')}, "
                    f"max_chars={self.state.get('max_content_chars')}")

        logger.info("[metadata_workflow] 开始编译 LangGraph ...")
        app = self.compile()
        compile_ms = round((time.time() - t0) * 1000, 1)
        logger.info(f"[metadata_workflow] 编译完成, 耗时={compile_ms}ms")

        t_exec = time.time()
        logger.info(f"[metadata_workflow] 开始执行流水线 ...")
        result = await app.ainvoke(self.state)
        exec_ms = round((time.time() - t_exec) * 1000, 1)

        # 补充总耗时
        total_ms = round((time.time() - t0) * 1000, 1)
        if result.get("final_result"):
            result["final_result"]["total_time_ms"] = total_ms

        # 汇总日志
        fr = result.get("final_result", {})
        has_error = not fr.get("success", False)
        vlm_info = fr.get("vlm_parse", {}) or {}
        schema_info = fr.get("schema_info", {}) or {}

        logger.info(f"[metadata_workflow] ====== 流水线执行完成 ======")
        logger.info(f"[metadata_workflow] 结果摘要: "
                    f"file={self.state.get('file_name')}, "
                    f"success={not has_error}, "
                    f"schema={schema_info.get('schema_code', 'N/A')}"
                    f"({schema_info.get('schema_name', 'N/A')})")
        logger.info(f"[metadata_workflow] 耗时明细: "
                    f"compile={compile_ms}ms, "
                    f"execute={exec_ms}ms, "
                    f"total={total_ms}ms")
        if not has_error:
            logger.info(f"[metadata_workflow] 各阶段耗时: "
                        f"vlm_parse={vlm_info.get('parse_time_ms', 'N/A')}ms, "
                        f"classify={schema_info.get('classification_time_ms', 'N/A')}ms, "
                        f"extract={fr.get('extraction_time_ms', 'N/A')}ms")
        if has_error:
            logger.error(f"[metadata_workflow] 流水线失败: "
                         f"error={fr.get('error', '未知错误')}")

        return result
