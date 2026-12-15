"""
知识中台 - SSO 单点登录模块
基于 OA 统一认证平台实现单点登录，复用智能情报系统的 SSO 流程：
1. 前端传入 ticket
2. 后端用 ticket 换取 access_token
3. 用 access_token 获取 OA 用户信息
4. 查询/创建本地用户
5. 生成系统 JWT Token 并返回

对应 Java 代码：SsoController.java
"""
import logging
import httpx
from typing import Optional
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from config.settings import settings
from database import SessionLocal
from db.models import Employee, CoinAccount, Department
from auth import create_access_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sso", tags=["SSO单点登录"])


# ─── SSO 登录接口 ───────────────────────────────────────────────────────────────

@router.get("/login", summary="SSO 单点登录")
async def sso_login(ticket: str = Query(..., description="OA 认证平台签发的临时票据")):
    """
    SSO 单点登录接口
    流程：ticket → access_token → 用户信息 → 查询/创建本地用户 → 生成 JWT
    """
    try:
        # 步骤 1：校验 ticket
        if not ticket or not ticket.strip():
            return _error("ticket is null")

        async with httpx.AsyncClient(
            timeout=10.0,
            verify=False,  # 忽略 SSL 证书验证（与 Java HttpClientUtil 一致）
        ) as client:

            # 步骤 2：用 ticket 换取 access_token
            token_response = await _get_sso_token(client, ticket)
            logger.info("获取SSO Token响应: %s", token_response)

            if not token_response or token_response.get("status") != 200:
                return _error("获取token失败")

            access_token = token_response.get("access_token")
            if not access_token:
                return _error("access_token为空")

            # 步骤 3：用 access_token 获取用户信息
            user_info_response = await _get_user_info(client, access_token)
            logger.info("获取用户信息响应: %s", user_info_response)

            if not user_info_response or user_info_response.get("status") != 200:
                return _error("获取用户信息失败")

            attributes = user_info_response.get("attributes")
            if not attributes:
                return _error("用户信息attributes为空")

            # 解析 OA 用户信息
            workcode = attributes.get("workcode")  # 工号
            sex = attributes.get("sex", "")
            mobile = attributes.get("mobile", "")

            if not workcode:
                return _error("工号workcode为空")

            # 步骤 4：查询/创建本地用户
            db = SessionLocal()
            try:
                # 查询本地员工（用 emp_no 匹配工号）
                employee = db.query(Employee).filter(Employee.emp_no == workcode).first()

                # 用户不存在则创建
                if not employee:
                    employee = _create_employee(db, workcode, sex, mobile)
                    logger.info("SSO 自动创建新员工: workcode=%s, name=%s", workcode, employee.emp_name)

                # 步骤 5：生成 JWT Token
                # 从员工表读取角色
                role = employee.role or "user"

                token = create_access_token(
                    data={"sub": employee.emp_no, "emp_id": employee.id, "role": role}
                )

                # 拼接跳转地址
                redirect_uri = f"{settings.OA_REDIRECT_URL}?ticket={ticket}"

                # 获取部门名称
                dept_name = employee.department.dept_name if employee.department else ""

                # 获取拓拓币余额
                account = db.query(CoinAccount).filter(CoinAccount.emp_id == employee.id).first()
                balance = account.balance if account else 0
                monthly_quota = account.monthly_quota if account else 0

                logger.info("SSO 登录成功, workcode=%s, emp_name=%s", workcode, employee.emp_name)

                return {
                    "code": 200,
                    "message": "登录成功",
                    "data": {
                        "code": 200,
                        "sex": sex,
                        "workCode": workcode,
                        "mobile": mobile,
                        "name": employee.emp_name,
                        "token": token,
                        "redirectUri": redirect_uri,
                        "user": {
                            "emp_no": employee.emp_no,
                            "emp_name": employee.emp_name,
                            "level": employee.level.value if employee.level else "normal",
                            "title": employee.title,
                            "dept_name": dept_name,
                            "balance": balance,
                            "monthly_quota": monthly_quota,
                            "role": role,
                        }
                    }
                }
            finally:
                db.close()

    except Exception as e:
        logger.error("SSO 登录失败, ticket: %s", ticket, exc_info=True)
        return _error("登录失败")


# ─── 内部工具方法 ───────────────────────────────────────────────────────────────

def _get_full_url(path: str) -> str:
    """
    拼接完整接口地址：OA_BASE_URL + path
    文档示例：baseUrl + /getToken → http://192.168.0.156:8089/api/sys/load/getToken
    """
    base = settings.OA_BASE_URL.rstrip("/")
    endpoint = path if path.startswith("/") else f"/{path}"
    return f"{base}{endpoint}"


async def _get_sso_token(client: httpx.AsyncClient, ticket: str) -> Optional[dict]:
    """
    步骤 2：用 ticket(code) 换取 access_token
    对应文档接口：getToken
    接口地址：baseUrl + /getToken
    请求参数：client_id, client_secret, grant_type=authorization_code, code=<ticket>
    响应格式：{status:200, msg:"...", code:0, expires:120, access_token:"..."}
    """
    url = _get_full_url(settings.OA_TOKEN_URL)
    params = {
        "client_id": settings.OA_CLIENT_ID,
        "client_secret": settings.OA_CLIENT_SECRET,
        "grant_type": settings.OA_GRANT_TYPE,
        "code": ticket,
    }
    logger.info("获取SSO Token, URL: %s, params: client_id=%s, grant_type=%s",
                url, settings.OA_CLIENT_ID, settings.OA_GRANT_TYPE)
    try:
        response = await client.get(url, params=params)
        data = response.json()
        logger.info("getToken 原始响应: %s", data)

        # 兼容文档格式：可能包装在 data 字段中
        # 格式1: {"status":200, "access_token":"..."}
        # 格式2: {"data": {"status":200, "access_token":"..."}}
        result = data.get("data", data) if isinstance(data.get("data"), dict) else data

        # 校验 status 字段（文档要求 status 必须为 200）
        status = result.get("status")
        if status != 200:
            logger.warning("getToken 返回 status=%s, msg=%s", status, result.get("msg"))
            return None

        # 校验 access_token 非空
        access_token = result.get("access_token")
        if not access_token:
            logger.warning("getToken 返回 access_token 为空")
            return None

        return {
            "status": status,
            "access_token": access_token,
            "expires": result.get("expires"),
            "msg": result.get("msg"),
        }
    except Exception as e:
        logger.error("请求 getToken 接口失败: %s", str(e))
        return None


async def _get_user_info(client: httpx.AsyncClient, access_token: str) -> Optional[dict]:
    """
    步骤 3：用 access_token 获取用户信息
    对应文档接口：getUserInfo
    接口地址：baseUrl + /getUserInfo
    请求参数：access_token（拼在 URL query string 中，而非 Header）
    响应格式：{status:200, msg:"...", code:"0", id:"admin", attributes:{"sex":"M","workcode":"001","mobile":"..."}}
    """
    url = _get_full_url(settings.OA_USER_INFO_URL)
    params = {"access_token": access_token}
    logger.info("获取用户信息, URL: %s", url)
    try:
        response = await client.get(url, params=params)
        data = response.json()
        logger.info("getUserInfo 原始响应: %s", data)

        # 兼容文档格式：可能包装在 data 字段中
        result = data.get("data", data) if isinstance(data.get("data"), dict) else data

        # 校验 status 字段（文档要求 status 必须为 200）
        status = result.get("status")
        if status != 200:
            logger.warning("getUserInfo 返回 status=%s, msg=%s", status, result.get("msg"))
            return None

        # 校验 attributes 非空
        attributes = result.get("attributes")
        if not attributes:
            logger.warning("getUserInfo 返回 attributes 为空")
            return None

        return {
            "status": status,
            "id": result.get("id"),  # OA 用户ID
            "attributes": attributes,  # {"sex":"M","workcode":"001","mobile":"..."}
            "msg": result.get("msg"),
        }
    except Exception as e:
        logger.error("请求 getUserInfo 接口失败: %s", str(e))
        return None


def _create_employee(db: Session, workcode: str, sex: str, mobile: str) -> Employee:
    """
    创建本地员工记录
    对应 Java：createUser(userDataDTO)
    默认密码：Zszt@123456
    """
    # 查找默认部门（如果存在）
    default_dept = db.query(Department).filter(Department.status == 1).first()
    dept_id = default_dept.id if default_dept else 1

    employee = Employee(
        emp_no=workcode,
        emp_name=workcode,  # 默认用工作为名称（后续可同步中文名）
        phone=mobile,
        gender=sex,
        sso_id=workcode,
        dept_id=dept_id,
        status=1,
    )
    db.add(employee)
    db.flush()  # 获取 ID

    # 创建拓拓币账户
    account = CoinAccount(
        emp_id=employee.id,
        balance=settings.QUOTA_NORMAL,
        monthly_quota=settings.QUOTA_NORMAL,
        total_income=settings.QUOTA_NORMAL,
        total_expense=0,
        status=1,
    )
    db.add(account)
    db.commit()
    db.refresh(employee)
    return employee


def _error(message: str) -> dict:
    """
    统一错误响应格式（与 Java ApiResponse.error 一致）
    HTTP 状态码始终为 200
    """
    logger.warning("SSO 错误: %s", message)
    return {"code": 400, "message": message, "data": None}
