"""
知识中台 - Pydantic 请求/响应模型
"""
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List
from datetime import datetime, date
from enum import Enum


# ─── 枚举 ───────────────────────────────────────────────────────────────────────

class RoleType(str, Enum):
    USER = "user"
    KNOWLEDGE_ADMIN = "knowledge_admin"
    ADMIN = "admin"


class DocStatusEnum(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class EmployeeLevelEnum(str, Enum):
    NORMAL = "normal"
    MIDDLE = "middle"
    HIGH = "high"


# ─── 认证 ───────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    user: "UserInfo"


class SwitchRoleRequest(BaseModel):
    role: RoleType


# ─── 部门 ───────────────────────────────────────────────────────────────────────

class DepartmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dept_code: str
    dept_name: str
    parent_id: Optional[int] = None
    sort_order: int
    status: int


# ─── 员工/人员 ──────────────────────────────────────────────────────────────────

class EmployeeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    emp_no: str
    emp_name: str
    level: str
    title: Optional[str] = None
    dept_id: int
    phone: Optional[str] = None
    email: Optional[str] = None
    avatar: Optional[str] = None
    status: int
    department: Optional[DepartmentOut] = None


class EmployeeListOut(BaseModel):
    employees: List[EmployeeOut]
    total: int
    page: int
    page_size: int


class UserInfo(BaseModel):
    """当前登录用户信息（含拓拓币余额）"""
    emp_id: Optional[int] = None
    emp_no: str
    emp_name: str
    level: str
    title: Optional[str] = None
    dept_name: str
    balance: int = 0
    monthly_quota: int = 0
    role: str = "user"


# ─── 拓拓币 ─────────────────────────────────────────────────────────────────────

class CoinBalanceOut(BaseModel):
    balance: int
    monthly_quota: int
    total_income: int
    total_expense: int
    last_grant_date: Optional[date] = None
    next_grant_date: str


class CoinTransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    source: str
    amount: int
    balance_after: int
    description: Optional[str] = None
    created_at: datetime


class GrantRequestIn(BaseModel):
    emp_id: int
    amount: int = Field(gt=0)
    reason: Optional[str] = None


class GrantRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    grantee_id: int
    grantee_name: Optional[str] = None
    granter_id: int
    amount: int
    reason: Optional[str] = None
    grant_type: str
    created_at: datetime


class CoinRulesOut(BaseModel):
    grant_rules: list
    contribution_rewards: list
    consumption_rules: list


# ─── 知识分类 ───────────────────────────────────────────────────────────────────

class CategoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    parent_id: Optional[int] = None
    category_code: str
    category_name: str
    level: int
    icon: Optional[str] = None
    color: Optional[str] = None
    sort_order: int
    coins_reward: Optional[int] = None
    children: Optional[List["CategoryOut"]] = None


# ─── 知识文档 ───────────────────────────────────────────────────────────────────

class DocumentUploadIn(BaseModel):
    title: str
    category_id: int
    doc_type: Optional[str] = None
    file_name: Optional[str] = None
    file_size: Optional[str] = None
    description: Optional[str] = None


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    category_id: Optional[int] = None
    category_name: Optional[str] = None
    doc_type: Optional[str] = None
    file_name: Optional[str] = None
    file_size: Optional[str] = None
    author_name: Optional[str] = None
    author_avatar: Optional[str] = None
    description: Optional[str] = None
    status: str
    coins_earned: int
    view_count: int
    download_count: int
    created_at: datetime
    updated_at: datetime


class DocumentListOut(BaseModel):
    documents: List[DocumentOut]
    total: int
    page: int
    page_size: int


class DocumentReviewIn(BaseModel):
    doc_id: int
    action: DocStatusEnum
    note: Optional[str] = None


# ─── 特殊配额申请 ───────────────────────────────────────────────────────────────

class SpecialRequestIn(BaseModel):
    dept_id: int
    amount: int = Field(gt=0)
    reason: str


class SpecialRequestOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dept_id: int
    dept_name: Optional[str] = None
    applicant_name: Optional[str] = None
    amount: int
    reason: str
    status: str
    approve_note: Optional[str] = None
    created_at: datetime


class SpecialRequestActionIn(BaseModel):
    request_id: int
    action: DocStatusEnum
    note: Optional[str] = None


# ─── 首页/统计 ──────────────────────────────────────────────────────────────────

class DashboardOut(BaseModel):
    categories: List[CategoryOut]
    pending_doc_count: int
    total_doc_count: int
    total_employee_count: int


class KnowledgeStatsOut(BaseModel):
    total_docs: int
    pending_count: int
    approved_count: int
    rejected_count: int
    contributors: int
    category_stats: list
    top_contributors: list


# ─── MDM主数据同步 ──────────────────────────────────────────────────────────────

class MDMEmployeeDataInfo(BaseModel):
    """MDM人员数据项 - 对应DATAINFO中的一个元素"""
    CODE: str = Field(..., description="主编码（工号）")
    DESC1: Optional[str] = Field(None, description="姓名")
    DESC2: Optional[str] = Field(None, description="手机号")
    DESC3: Optional[str] = Field(None, description="邮箱")
    DESC4: Optional[str] = Field(None, description="所属部门编码")
    DESC5: Optional[str] = Field(None, description="所属部门名称")
    DESC7: Optional[str] = Field(None, description="状态(1-在职,0-离职)")
    DESC8: Optional[str] = Field(None, description="岗位编码")
    DESC9: Optional[str] = Field(None, description="图片编码")
    DESC10: Optional[str] = Field(None, description="集团人员ID")
    DESC11: Optional[str] = Field(None, description="职级编码")
    DESC12: Optional[str] = Field(None, description="性别")
    DESC13: Optional[str] = Field(None, description="成本中心编码")
    DESC14: Optional[str] = Field(None, description="常驻地地址编码")
    DESC15: Optional[str] = Field(None, description="银行户名")
    DESC16: Optional[str] = Field(None, description="银行账号")
    DESC17: Optional[str] = Field(None, description="开户银行")
    DESC18: Optional[str] = Field(None, description="常驻地地址")
    DESC19: Optional[str] = Field(None, description="职级名称")
    UUID: Optional[str] = Field(None, description="MDM数据唯一标识")


class MDMEmployeeRequest(BaseModel):
    """MDM人员同步请求报文"""
    ESB: dict = Field(..., description="ESB报文头")
    
    class Config:
        json_schema_extra = {
            "example": {
                "ESB": {
                    "DATA": {
                        "DATAINFOS": {
                            "PUUID": "批次数据UUID",
                            "DATAINFO": [
                                {
                                    "CODE": "EMP001",
                                    "DESC1": "张三",
                                    "DESC2": "13800138000",
                                    "DESC3": "zhangsan@example.com",
                                    "DESC4": "DEPT001",
                                    "DESC5": "数字科技部",
                                    "DESC7": "1",
                                    "DESC11": "normal",
                                    "UUID": "uuid-xxx"
                                }
                            ]
                        }
                    }
                }
            }
        }


class MDMEmployeeSyncResult(BaseModel):
    """MDM人员同步单条结果"""
    CODE: str = Field(..., description="主编码")
    UUID: str = Field(..., description="数据唯一标识")
    SYNSTATUS: str = Field(..., description="同步状态(0-成功,1-失败)")
    SYNRESULT: str = Field(..., description="同步结果描述")
    VERSION: Optional[str] = Field(None, description="版本")


class MDMEmployeeResponse(BaseModel):
    """MDM人员同步响应报文"""
    RESULT: str = Field(..., description="数据处理状态(S成功/E失败)")
    DESC: str = Field(..., description="数据处理情况的描述")
    DATA: dict = Field(default_factory=dict, description="返回数据")


class MDMDepartmentDataInfo(BaseModel):
    """MDM部门数据项 - 对应DATAINFO中的一个元素"""
    CODE: str = Field(..., description="主编码（部门编码）")
    DESC1: Optional[str] = Field(None, description="部门名称")
    DESC2: Optional[str] = Field(None, description="上级部门编码")
    DESC3: Optional[str] = Field(None, description="状态(1-启用,0-禁用)")
    UUID: Optional[str] = Field(None, description="MDM数据唯一标识")


class MDMDepartmentRequest(BaseModel):
    """MDM部门同步请求报文"""
    ESB: dict = Field(..., description="ESB报文头")


class MDMDepartmentSyncResult(BaseModel):
    """MDM部门同步单条结果"""
    CODE: str = Field(..., description="主编码")
    UUID: str = Field(..., description="数据唯一标识")
    SYNSTATUS: str = Field(..., description="同步状态(0-成功,1-失败)")
    SYNRESULT: str = Field(..., description="同步结果描述")
    VERSION: Optional[str] = Field(None, description="版本")


class MDMDepartmentResponse(BaseModel):
    """MDM部门同步响应报文"""
    RESULT: str = Field(..., description="数据处理状态(S成功/E失败)")
    DESC: str = Field(..., description="数据处理情况描述")
    DATA: dict = Field(default_factory=dict, description="返回数据")


class MDMSyncBatchResponse(BaseModel):
    """MDM批量同步响应"""
    total: int = Field(..., description="总数")
    success_count: int = Field(..., description="成功数")
    fail_count: int = Field(..., description="失败数")
    results: List[dict] = Field(default_factory=list, description="详细结果")


class EmployeeMDMOut(BaseModel):
    """员工MDM格式输出"""
    model_config = ConfigDict(from_attributes=True)
    
    emp_no: str
    emp_name: str
    level: str
    level_code: Optional[str] = None
    level_name: Optional[str] = None
    title: Optional[str] = None
    position_code: Optional[str] = None
    dept_code: Optional[str] = None
    dept_name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    gender: Optional[str] = None
    avatar: Optional[str] = None
    status: int
    sso_id: Optional[str] = None
    bank_account_name: Optional[str] = None
    bank_account: Optional[str] = None
    bank_branch: Optional[str] = None
    cost_center_code: Optional[str] = None
    location_code: Optional[str] = None
    location: Optional[str] = None
    mdm_uuid: Optional[str] = None
    mdm_sync_status: Optional[int] = None
    mdm_sync_time: Optional[datetime] = None


class DepartmentMDMOut(BaseModel):
    """部门MDM格式输出"""
    model_config = ConfigDict(from_attributes=True)
    
    dept_code: str
    dept_name: str
    parent_dept_code: Optional[str] = None
    status: int
    mdm_uuid: Optional[str] = None
    mdm_sync_status: Optional[int] = None
    mdm_sync_time: Optional[datetime] = None
