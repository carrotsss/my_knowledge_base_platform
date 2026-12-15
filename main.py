"""
知识中台 - 后端服务主入口
基于 FastAPI + SQLAlchemy + APScheduler
"""
# ★ 在所有其他导入之前，设置 UTF-8 环境变量
# 确保 Windows 上 Python 使用 UTF-8 编码（解决 GBK 乱码/日志不打印问题）
import os
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"

import sys
import io
import json
import logging
from datetime import datetime

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy.orm import Session

from config.settings import settings
from database import init_db, seed_data, get_db
from auth import get_current_user, create_access_token
from schemas import LoginRequest, LoginResponse, UserInfo, SwitchRoleRequest, RoleType
from routers import users, knowledge, coins, apps, dashboard
from routers.doc_parse import router as doc_parse_router
from routers.doc_parse import doc_deepdoc_router as api_deepdoc_router
from routers.api_parse import router as api_parse_router
from routers.rag_search import router as rag_search_router
from routers.vector_search_api import router as vector_search_service_router
from routers.es_search_api import router as es_search_router
from routers.mineru_es import router as mineru_es_router
from routers.unified_search_api import router as unified_search_router
from routers.graph_rag_api import router as graph_rag_router
from routers.doc_upload import router as doc_upload_router
from routers.title_summary_api import router as title_summary_router
from agent.agent_chat import router as agent_chat_router
from agent.flow_agent import router as flow_agent_router
from agent.web_search import router as web_search_router
from agent.file_chat import router as file_chat_router
from eval.eval_api import router as eval_router
from routers.metadata_api import router as metadata_router
from routers.doc_category_classify import router as doc_category_classify_router
from rag.category_chunk.vlm.vlm_api import router as vlm_index_router
from sso import router as sso_router
from db.models import Employee, CoinAccount

# 日志配置（模块级 - 供 reloader 进程使用）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ★ 全局文件日志 handler 引用（供中间件检查使用）
_app_file_handler: logging.FileHandler | None = None
_current_log_date: str = ""  # 当前日志文件对应的日期
_APP_LOG_FMT = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_LOG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_RETENTION_DAYS = 30


def _ensure_file_handler():
    """
    确保 root logger 上始终挂载文件 handler。
    新版 uvicorn (≥0.34) 在 lifespan 之后会重新配置 root logger，
    导致 lifespan 中添加的 handler 被清除。
    通过中间件 + 此函数实现"懒挂载"，保证请求期间日志不丢失。
    日志文件按天命名：kb_YYYY-MM-DD.log，跨天自动切换。
    """
    global _app_file_handler, _current_log_date
    root = logging.getLogger()

    today_str = datetime.now().strftime("%Y-%m-%d")

    # 如果 handler 已挂载且日期未变，直接返回
    if _app_file_handler is not None and _app_file_handler in root.handlers and _current_log_date == today_str:
        return

    # 日期变了或首次创建 → 切换/创建 handler
    if _app_file_handler is not None and _app_file_handler in root.handlers:
        root.removeHandler(_app_file_handler)
        _app_file_handler.close()

    os.makedirs(_LOG_DIR, exist_ok=True)
    log_path = os.path.join(_LOG_DIR, f"kb_{today_str}.log")

    _app_file_handler = logging.FileHandler(log_path, encoding="utf-8")
    _app_file_handler.setFormatter(_APP_LOG_FMT)
    _current_log_date = today_str

    root.addHandler(_app_file_handler)
    root.setLevel(logging.INFO)

    # 清理超过保留天数的旧日志
    try:
        cutoff = datetime.now().timestamp() - _LOG_RETENTION_DAYS * 86400
        for fname in os.listdir(_LOG_DIR):
            if fname.startswith("kb_") and fname.endswith(".log"):
                fpath = os.path.join(_LOG_DIR, fname)
                if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                    os.remove(fpath)
    except Exception:
        pass


def _setup_app_logging():
    """
    配置应用日志 —— 必须在 worker 进程内调用（lifespan 中）。
    uvicorn reload 模式会在子进程中运行 app，子进程的 root logger
    被 uvicorn 重新配置，导致模块级 basicConfig 失效。

    ★ 不再清除所有 handler，只追加文件 handler。
    ★ 真正的"防丢失"逻辑在 _ensure_file_handler() + 中间件中。
    """
    # ★ Windows: 重新配置 stdout/stderr 为 UTF-8，避免 GBK 编码导致中文乱码
    if sys.platform == "win32":
        for stream_name in ("stdout", "stderr"):
            stream = getattr(sys, stream_name)
            if stream is not None and hasattr(stream, "buffer"):
                try:
                    wrapped = io.TextIOWrapper(
                        stream.buffer,
                        encoding="utf-8",
                        errors="replace",
                        line_buffering=True,
                    )
                    setattr(sys, stream_name, wrapped)
                except Exception:
                    pass

    # 确保文件 handler 已挂载
    _ensure_file_handler()

    # ★ 确保 root logger 有控制台 handler（解决 uvicorn reload 后控制台不输出问题）
    root = logging.getLogger()
    _console_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    has_stream_handler = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers)
    if not has_stream_handler:
        _console_handler = logging.StreamHandler()
        _console_handler.setFormatter(_console_fmt)
        root.addHandler(_console_handler)
        root.setLevel(logging.INFO)

    # 显式确保关键模块 logger 级别正确
    for mod_name in [
        "routers.api_parse",
        "routers.doc_parse",
        "rag.parse.api_parser_service",
        "meta.metadata",
        "meta.agent.nodes",
        "meta.agent.workflow",
    ]:
        mod_logger = logging.getLogger(mod_name)
        mod_logger.setLevel(logging.INFO)
        mod_logger.propagate = True

    today_log = os.path.join(_LOG_DIR, f"kb_{datetime.now().strftime('%Y-%m-%d')}.log")
    root.info(f"[日志] 日志文件路径: {today_log}")
    root.info(f"[日志] root handlers: {[type(h).__name__ for h in root.handlers]}")


# ─── 生命周期管理 ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化数据库和定时任务"""
    # ★ 在 worker 进程内重新配置日志（解决 uvicorn reload 模式下日志不输出问题）
    _setup_app_logging()
    logger.info("[日志] 应用日志已重新配置（lifespan）")

    # 启动：初始化数据库
    logger.info("=" * 60)
    logger.info(f"  {settings.APP_NAME} v{settings.APP_VERSION} 启动中...")
    logger.info(f"  数据库: {settings.DATABASE_URL}")
    logger.info("=" * 60)

    init_db()
    logger.info("[数据库] 表结构已创建")

    seed_data()
    logger.info("[数据库] 种子数据已初始化")

    # 启动定时任务
    from scheduler.tasks import init_scheduler
    init_scheduler()
    logger.info("[定时任务] 调度器已启动")

    yield

    # 关闭：停止定时任务
    from scheduler.tasks import shutdown_scheduler
    shutdown_scheduler()
    logger.info("应用已关闭")


# ─── 创建 FastAPI 应用 ─────────────────────────────────────────────────────────

app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description="浙商中拓知识中台后端服务接口\n\n"
                "功能模块：\n"
                "- 人员信息管理（工号、姓名、职级）\n"
                "- 部门信息管理（部门编码、名称）\n"
                "- 拓拓币积分管理（余额、交易流水、发放、消耗）\n"
                "- 知识分类配置（一二级类别 + 积分规则）\n"
                "- 知识文档管理（上传、审核、检索）\n"
                "- 定时任务（月度发放 + 月底清零）\n"
                "- SSO 单点登录",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── CORS 配置 ──────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── 日志防丢失中间件 ─────────────────────────────────────────────────────────────
# 新版 uvicorn 在 lifespan 后会重新配置 root logger，导致文件 handler 被清除。
# 此中间件在每个请求进来时检查并重新挂载文件 handler，确保日志不丢失。

@app.middleware("http")
async def ensure_logging_middleware(request: Request, call_next):
    _ensure_file_handler()
    response = await call_next(request)
    return response

# ─── 自定义 OpenAPI Schema：修复 Swagger UI 多文件上传控件 ────────────────────
# Swagger UI 对 List[UploadFile] 的渲染有缺陷，会显示为 array<any> 文本框。
# 通过修改 OpenAPI schema，将 files 参数改为 array + binary 格式，
# Swagger UI 会正确渲染为多文件上传按钮。

_original_openapi = app.openapi

def _custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = _original_openapi()
    # 修复 /api/doc-upload/upload_batch 的 files 参数
    # FastAPI 用 $ref 引用组件 schema，需要修改 components 中的定义
    components = schema.get("components", {}).get("schemas", {})
    for name, comp_schema in components.items():
        if "upload_batch" in name and "properties" in comp_schema:
            props = comp_schema.get("properties", {})
            if "files" in props:
                props["files"] = {
                    "items": {"format": "binary", "type": "string"},
                    "type": "array",
                    "description": "多个上传文件",
                }
    return schema

app.openapi = _custom_openapi

# ─── 注册路由 ───────────────────────────────────────────────────────────────────

app.include_router(users.router)
app.include_router(knowledge.router)
app.include_router(coins.router)
app.include_router(apps.router)
app.include_router(dashboard.router)
app.include_router(sso_router)  # SSO 单点登录
app.include_router(doc_parse_router)  # 文档解析
app.include_router(rag_search_router)  # RAG 向量检索
app.include_router(vector_search_service_router)  # 向量检索服务
app.include_router(es_search_router)  # ES 检索服务
app.include_router(api_deepdoc_router)  # deepdoc API 文档解析
app.include_router(api_parse_router)  # api_parse 文档解析
app.include_router(mineru_es_router)  # MinerU 解析 + ES 导入
app.include_router(unified_search_router)  # 统一检索服务（向量 + ES + 重排）
app.include_router(graph_rag_router)  # LightRAG 知识图谱服务
app.include_router(doc_upload_router)  # 统一文档上传（deepdoc + MinerU）
app.include_router(title_summary_router)  # 标题与摘要提取（LLM）
app.include_router(agent_chat_router)  # 智能问答（SSE 流式 + 引用标注）
app.include_router(flow_agent_router)  # FlowAgent 智能问答（LangGraph 工作流 + SSE）
app.include_router(web_search_router)  # 网络搜索问答（博查搜索 + SSE）
app.include_router(file_chat_router)  # 文件内容问答（直接基于文件文本 + LLM）
app.include_router(eval_router)  # RAG 评估（RAGAS + TruLens）
app.include_router(metadata_router)  # AI 元数据自动生成（VLM 解析 + LLM 分析）
app.include_router(doc_category_classify_router)  # 文档目录分类智能识别（VLM 解析 + LLM 分类）
app.include_router(vlm_index_router)  # VLM 文档索引与检索（VLM 解析 + bge-m3 向量化 + Qdrant + RAG）


# ─── 认证路由 ───────────────────────────────────────────────────────────────────

@app.post("/api/auth/login", summary="用户登录")
async def api_login(login_req: LoginRequest, db: Session = Depends(get_db)):
    """
    用户登录
    - 根据工号(emp_no)登录
    - 返回 JWT Token
    - SSO 启用时走 SSO 流程
    """
    emp = db.query(Employee).filter(
        Employee.emp_no == login_req.username
    ).first()

    if not emp:
        return JSONResponse(status_code=401, content={"detail": "用户不存在"})

    account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
    dept_name = emp.department.dept_name if emp.department else ""

    # 从员工表读取角色
    role = emp.role or "user"

    token = create_access_token(data={"sub": emp.emp_no, "emp_id": emp.id, "role": role})
    #如果tocken有值，code 200，无值 code:401
    if token:
        return {
            "code": 200,
            "message": "登录成功",
            "data": {
                "code": 200,
                "token": token,
                "user": {
                    "id": emp.id,
                    "emp_no": emp.emp_no,
                    "emp_name": emp.emp_name,
                    "level": emp.level.value if emp.level else "normal",
                    "title": emp.title,
                    "dept_name": dept_name,
                    "balance": account.balance if account else 0,
                    "monthly_quota": account.monthly_quota if account else 0,
                    "role": role,
                }
            }
        }
    else:
        return JSONResponse(status_code=401, content={"detail": "登录失败"})

@app.post("/api/auth/switch-role", summary="切换角色（演示用）")
async def api_switch_role(
    req: SwitchRoleRequest,
    current_user: dict = Depends(get_current_user),
):
    """切换角色（演示用）"""
    emp_no_map = {"admin": "EMP001", "knowledge_admin": "EMP002", "user": "EMP003"}
    target_emp_no = emp_no_map.get(req.role.value, "EMP003")
    token = create_access_token(data={"sub": target_emp_no, "role": req.role.value})
    return {"token": token, "role": req.role.value}


# ─── 根路径 ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["系统"])
async def root():
    """API 根路径"""
    return {
        "message": f"{settings.APP_NAME} API 服务运行中",
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "modules": {
            "人员管理": {
                "人员列表": "GET /api/employees",
                "人员详情": "GET /api/employees/{emp_no}",
                "当前用户": "GET /api/employees/me",
            },
            "部门管理": {
                "部门列表": "GET /api/departments",
                "部门详情": "GET /api/departments/{dept_code}",
                "部门人员": "GET /api/departments/{dept_code}/employees",
            },
            "拓拓币": {
                "余额": "GET /api/coins/balance",
                "明细": "GET /api/coins/transactions",
                "规则": "GET /api/coins/rules",
                "发放": "POST /api/coins/admin/grant",
                "发放历史": "GET /api/coins/admin/grant-history",
                "特殊申请": "GET /api/coins/requests",
            },
            "知识库": {
                "分类": "GET /api/knowledge/categories",
                "文档列表": "GET /api/knowledge/documents",
                "上传": "POST /api/knowledge/documents/upload",
                "审核": "POST /api/knowledge/documents/review",
            },
            "认证": {
                "登录": "POST /api/auth/login",
                "切换角色": "POST /api/auth/switch-role",
                "SSO单点登录": "GET /api/sso/login?ticket=xxx",
            },
            "定时任务": {
                "执行日志": "GET /api/scheduler/logs",
                "手动触发月度发放": "POST /api/scheduler/trigger/monthly_grant",
                "手动触发月底清零": "POST /api/scheduler/trigger/month_end_clear",
            },
        }
    }


# ─── 定时任务管理接口 ───────────────────────────────────────────────────────────

@app.get("/api/scheduler/logs", tags=["定时任务"], summary="获取定时任务执行日志")
async def get_scheduler_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: dict = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取定时任务执行日志"""
    from db.models import SchedulerLog
    query = db.query(SchedulerLog)
    total = query.count()
    items = query.order_by(SchedulerLog.created_at.desc()) \
        .offset((page - 1) * page_size).limit(page_size).all()
    return {
        "logs": [
            {
                "id": l.id,
                "task_type": l.task_type.value if l.task_type else "",
                "task_name": l.task_name,
                "status": l.status,
                "total_count": l.total_count,
                "success_count": l.success_count,
                "fail_count": l.fail_count,
                "detail": l.detail,
                "started_at": l.started_at.isoformat() if l.started_at else "",
                "finished_at": l.finished_at.isoformat() if l.finished_at else "",
            }
            for l in items
        ],
        "total": total,
    }


@app.post("/api/scheduler/trigger/{task_type}", tags=["定时任务"], summary="手动触发定时任务")
async def trigger_scheduler_task(
    task_type: str,
    current_user: dict = Depends(get_current_user),
):
    """手动触发定时任务（用于测试）"""
    from scheduler.tasks import monthly_coin_grant, month_end_coin_clear

    if task_type == "monthly_grant":
        monthly_coin_grant()
        return {"message": "月度发放任务已执行"}
    elif task_type == "month_end_clear":
        month_end_coin_clear()
        return {"message": "月底清零任务已执行"}
    else:
        return JSONResponse(status_code=400, content={"detail": f"未知任务类型：{task_type}"})


# ─── 健康检查 ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["系统"])
async def health_check():
    return {"status": "healthy", "version": settings.APP_VERSION}

# ─── 统一响应状态码中间件 ──────────────────────────────────────────────────────────

# @app.middleware("http")
# async def add_response_code(request: Request, call_next):
#     """统一给所有接口响应增加 code 状态码字段"""
#     try:
#         response = await call_next(request)
#     except StarletteHTTPException as exc:
#         return JSONResponse(
#             status_code=200,
#             content={"code": exc.status_code, "detail": exc.detail}
#         )
#     except Exception as exc:
#         logger.error(f"服务器错误: {str(exc)}", exc_info=True)
#         return JSONResponse(
#             status_code=200,
#             content={"code": 500, "detail": f"服务器内部错误: {str(exc)}"}
#         )
#
#     # 只处理 JSON 响应
#     if isinstance(response, JSONResponse):
#         try:
#             body = await response.body()
#             data = json.loads(body)
#             if isinstance(data, dict) and "code" not in data:
#                 data["code"] = response.status_code
#                 new_body = json.dumps(data, ensure_ascii=False).encode("utf-8")
#                 new_response = JSONResponse(
#                     status_code=response.status_code,
#                     content=json.loads(new_body)
#                 )
#                 # 保留原有 headers
#                 for key, value in response.headers.items():
#                     if key.lower() not in ("content-length", "content-type"):
#                         new_response.headers[key] = value
#                 return new_response
#         except Exception:
#             pass
#     return response
#

# ─── 全局异常处理 ───────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"服务器错误: {str(exc)}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": f"服务器内部错误: {str(exc)}"})


# ─── 启动入口 ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=["routers", "agent", "config", "db", "rag", "services", "tools", "scheduler", "meta", "prompt", "eval"],
        reload_excludes=["*.log", "__pycache__/*", "temp/*", "uploads/*", "downloads/*", "logs/*", "*.pyc", "meta/output/*", "meta/test/*"],
        log_config=None,  # ★ 禁用 uvicorn 默认日志配置，避免与自定义配置冲突
    )
