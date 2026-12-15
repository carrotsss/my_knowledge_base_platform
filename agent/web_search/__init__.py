# web_search - 网络搜索（博查 Web Search）
#
# 包结构：
#   agent/web_search/
#     ├── __init__.py   ← 重新导出 router，供 main.py 注册
#     └── api.py        ← 接口定义
#
# 当前只注册裸搜索（POST /api/web-search/raw-search）。
# 流式问答接口（POST /api/web-search/chat/stream）挂在 api.chat_router，
# 暂不注册；启用时在下方导出 chat_router 并在 main.py 注册：
#   from .api import chat_router as web_search_chat_router
#   app.include_router(web_search_chat_router)

from .api import router

__all__ = ["router"]
