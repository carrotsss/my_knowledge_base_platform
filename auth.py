"""
知识中台 - 认证模块
支持：本地JWT认证 + SSO单点登录
"""
from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from config.settings import settings
from database import SessionLocal
from db.models import Employee, CoinAccount

security = HTTPBearer(auto_error=False)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """创建 JWT Token"""
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> dict:
    """
    获取当前用户
    严格校验 Token，无 Token 或无效 Token 返回 401
    """
    if credentials is None:
        raise HTTPException(status_code=401, detail="未提供认证凭据")

    token = credentials.credentials
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        emp_no = payload.get("sub")
        role = payload.get("role", "user")
        if emp_no is None:
            raise HTTPException(status_code=401, detail="无效的认证凭据")
        return {"emp_no": emp_no, "role": role}
    except JWTError:
        raise HTTPException(status_code=401, detail="认证凭据已过期或无效")


def get_current_user_from_db(current_user: dict = Depends(get_current_user)) -> dict:
    """从数据库获取完整用户信息"""
    db = SessionLocal()
    try:
        emp = db.query(Employee).filter(Employee.emp_no == current_user["emp_no"]).first()
        if not emp:
            return current_user

        account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
        dept_name = emp.department.dept_name if emp.department else ""

        return {
            "emp_no": emp.emp_no,
            "emp_name": emp.emp_name,
            "emp_id": emp.id,
            "level": emp.level.value if emp.level else "normal",
            "title": emp.title,
            "dept_id": emp.dept_id,
            "dept_name": dept_name,
            "balance": account.balance if account else 0,
            "monthly_quota": account.monthly_quota if account else 0,
            "role": emp.role or current_user.get("role", "user"),
        }
    finally:
        db.close()


def require_admin(current_user: dict = Depends(get_current_user_from_db)) -> dict:
    # """要求管理员权限"""
    if current_user.get("role") != "admin":
        # 演示模式：EMP001 为管理员
        if current_user.get("emp_no") != "EMP001":
            raise HTTPException(status_code=403, detail="需要管理员权限")
    return current_user


def require_admin_or_knowledge_admin(current_user: dict = Depends(get_current_user_from_db)) -> dict:
    # """要求管理员或知识管理员权限"""
    role = current_user.get("role", "user")
    emp_no = current_user.get("emp_no", "")
    if role not in ["admin", "knowledge_admin"] and emp_no not in ["EMP001", "EMP002"]:
        raise HTTPException(status_code=403, detail="需要管理员或知识管理员权限")
    return current_user
