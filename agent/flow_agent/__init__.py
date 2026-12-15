# flow_agent - 基于 LangGraph 的智能问答工作流
#
# 包结构：
#   agent/flow_agent/
#     ├── __init__.py   ← 重新导出 router，供 main.py 注册
#     ├── api.py        ← SSE 流式接口（FastAPI Router）
#     ├── state.py      ← LangGraph 状态定义
#     ├── nodes.py      ← 工作流节点逻辑
#     └── workflow.py   ← LangGraph 图构建与运行

from .api import router

__all__ = ["router"]
