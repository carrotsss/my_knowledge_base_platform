"""
知识中台 - 数据模型定义
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
from datetime import datetime


# ─── 枚举类型 ───────────────────────────────────────────────────────────────────

class RoleType(str, Enum):
    USER = "user"                    # 普通用户
    KNOWLEDGE_ADMIN = "knowledge_admin"  # 知识管理员
    ADMIN = "admin"                  # 管理员


class DocStatus(str, Enum):
    APPROVED = "approved"   # 已通过
    PENDING = "pending"     # 待审核
    REJECTED = "rejected"   # 已驳回


class TransactionType(str, Enum):
    INCOME = "income"
    EXPENSE = "expense"


class UserLevel(str, Enum):
    NORMAL = "普通"
    MIDDLE = "中层"
    HIGH = "高层"


# ─── 用户相关 ───────────────────────────────────────────────────────────────────

class UserProfile(BaseModel):
    """用户基本信息"""
    name: str
    dept: str
    level: str
    title: str
    monthly_quota: int = Field(alias="monthlyQuota")
    balance: int
    role: RoleType

    class Config:
        populate_by_name = True


class AdminUser(BaseModel):
    """管理员视图中的用户信息"""
    name: str
    dept: str
    level: str
    quota: int
    balance: int
    used: int
    uploads: int


class UserListResponse(BaseModel):
    """用户列表响应"""
    users: List[AdminUser]
    total: int
    page: int
    page_size: int


# ─── 文档相关 ───────────────────────────────────────────────────────────────────

class SubFolder(BaseModel):
    """三级文件夹"""
    name: str
    count: int
    subs: Optional[List[str]] = None


class Folder(BaseModel):
    """一级知识库"""
    id: str
    name: str
    count: int
    icon: Optional[str] = None
    color: Optional[str] = None
    children: Optional[List[SubFolder]] = None


class Document(BaseModel):
    """知识文档"""
    id: str
    folder: str
    title: str
    type: str
    author: str
    avatar: str
    date: str
    size: str
    status: DocStatus
    coins: int
    desc: Optional[str] = None
    file_url: Optional[str] = None


class DocumentUpload(BaseModel):
    """文档上传请求"""
    title: str
    folder: str
    doc_type: str = Field(alias="docType")
    file_name: str = Field(alias="fileName")
    file_size: str = Field(alias="fileSize")

    class Config:
        populate_by_name = True


class DocumentReview(BaseModel):
    """文档审核请求"""
    doc_id: str = Field(alias="docId")
    action: DocStatus  # approved or rejected
    note: Optional[str] = None

    class Config:
        populate_by_name = True


class ReviewedDocument(Document):
    """已审核文档（含审核信息）"""
    reviewed_by: str = Field(alias="reviewedBy")
    reviewed_at: str = Field(alias="reviewedAt")
    review_note: str = Field(alias="reviewNote")

    class Config:
        populate_by_name = True


# ─── 积分相关 ───────────────────────────────────────────────────────────────────

class Transaction(BaseModel):
    """积分交易记录"""
    id: str
    type: TransactionType
    desc: str
    amount: int
    date: str
    balance: int


class GrantRecord(BaseModel):
    """积分发放记录"""
    id: str
    name: str
    dept: str
    amount: int
    reason: str
    operator: str
    date: str


class GrantRequest(BaseModel):
    """积分发放请求"""
    user_name: str = Field(alias="userName")
    amount: int
    reason: Optional[str] = None

    class Config:
        populate_by_name = True


class SpecialRequest(BaseModel):
    """特殊配额申请"""
    id: str
    name: str  # 部门名称
    reason: str
    amount: int
    status: DocStatus
    date: str


class SpecialRequestAction(BaseModel):
    """特殊申请审批请求"""
    request_id: str = Field(alias="requestId")
    action: DocStatus  # approved or rejected

    class Config:
        populate_by_name = True


class CoinBalance(BaseModel):
    """积分余额概览"""
    balance: int
    monthly_quota: int = Field(alias="monthlyQuota")
    next_grant_date: str = Field(alias="nextGrantDate")
    month_income: int = Field(alias="monthIncome")
    month_expense: int = Field(alias="monthExpense")
    knowledge_income: int = Field(alias="knowledgeIncome")

    class Config:
        populate_by_name = True


# ─── 智能应用 ───────────────────────────────────────────────────────────────────

class AppFeature(BaseModel):
    """应用功能"""
    label: str
    cost: Optional[str] = None


class SmartApp(BaseModel):
    """智能应用"""
    id: str
    name: str
    tag: str
    desc: str
    icon: str
    color: str
    free_features: List[str] = Field(alias="freeFeatures")
    paid_features: List[AppFeature] = Field(alias="paidFeatures")

    class Config:
        populate_by_name = True


# ─── 首页/统计 ──────────────────────────────────────────────────────────────────

class KnowledgeStats(BaseModel):
    """知识统计"""
    total_docs: int = Field(alias="totalDocs")
    pending_count: int = Field(alias="pendingCount")
    approved_this_month: int = Field(alias="approvedThisMonth")
    rejected_this_month: int = Field(alias="rejectedThisMonth")
    contributors: int


class CategoryStat(BaseModel):
    """分类统计"""
    name: str
    count: int
    percentage: int = Field(alias="pct")

    class Config:
        populate_by_name = True


class ContributorRank(BaseModel):
    """贡献排行"""
    rank: int
    name: str
    dept: str
    uploads: int
    coins: int


class DashboardData(BaseModel):
    """首页数据"""
    folders: List[Folder]
    pending_count: int = Field(alias="pendingCount")

    class Config:
        populate_by_name = True


# ─── 认证 ───────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    """登录请求"""
    username: str
    password: str


class LoginResponse(BaseModel):
    """登录响应"""
    token: str
    user: UserProfile


class TokenData(BaseModel):
    """Token数据"""
    username: Optional[str] = None
    role: Optional[str] = None
