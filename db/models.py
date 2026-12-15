"""
知识中台 - 数据库表模型
包含：部门表、员工表、拓拓币账户表、交易流水表、发放记录表、
      知识分类配置表、知识文档表、审核记录表、特殊配额申请表、定时任务日志表
"""
from sqlalchemy import (
    Column, Integer, BigInteger, String, Float, Text, Boolean, DateTime, Date,
    ForeignKey, Index, UniqueConstraint, Enum as SQLEnum
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database import Base
import enum


# ─── 枚举定义 ───────────────────────────────────────────────────────────────────

class EmployeeLevel(str, enum.Enum):
    """员工职级"""
    NORMAL = "normal"        # 普通员工
    MIDDLE = "middle"        # 中层管理
    HIGH = "high"            # 高层管理


class TransactionType(str, enum.Enum):
    """交易类型"""
    INCOME = "income"        # 收入
    EXPENSE = "expense"      # 支出


class TransactionSource(str, enum.Enum):
    """交易来源"""
    MONTHLY_QUOTA = "monthly_quota"          # 月度配额发放
    UPLOAD_REWARD = "upload_reward"          # 上传奖励
    MANUAL_GRANT = "manual_grant"            # 手动发放
    SPECIAL_GRANT = "special_grant"          # 特殊配额发放
    APP_CONSUME = "app_consume"              # 应用消耗
    MONTH_END_CLEAR = "month_end_clear"      # 月底清零
    TRANSFER = "transfer"                    # 转账
    INTEL_REPORT = "intel_report"            # 智能情报报告生成


class DocStatus(str, enum.Enum):
    """文档状态"""
    DRAFT = "draft"            # 草稿
    PENDING = "pending"        # 待审核
    APPROVED = "approved"      # 已通过
    REJECTED = "rejected"      # 已驳回


class RequestStatus(str, enum.Enum):
    """申请状态"""
    PENDING = "pending"        # 待审批
    APPROVED = "approved"      # 已批准
    REJECTED = "rejected"      # 已驳回


class SchedulerTaskType(str, enum.Enum):
    """定时任务类型"""
    MONTHLY_GRANT = "monthly_grant"      # 月度发放
    MONTH_END_CLEAR = "month_end_clear"  # 月底清零
    MONTHLY_RESET = "monthly_reset"      # 月度复位（清零+发放）


# ─── 部门表 ─────────────────────────────────────────────────────────────────────

class Department(Base):
    """
    部门信息表
    存储部门编码、名称、上级部门等信息
    支持MDM主数据同步接口规范
    """
    __tablename__ = "sys_department"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    dept_code = Column(String(50), unique=True, nullable=False, index=True, comment="部门编码(MDM主编码CODE)")
    dept_name = Column(String(100), nullable=False, comment="部门名称(MDM DESC1)")
    parent_id = Column(Integer, ForeignKey("sys_department.id"), nullable=True, comment="上级部门ID")
    parent_dept_code = Column(String(50), nullable=True, comment="上级部门编码(MDM DESC2)")
    sort_order = Column(Integer, default=0, comment="排序号")
    status = Column(Integer, default=1, comment="状态：1-启用 0-禁用(MDM DESC3)")
    
    # MDM扩展字段
    mdm_uuid = Column(String(100), nullable=True, unique=True, comment="MDM数据唯一标识UUID")
    mdm_sync_status = Column(Integer, default=0, comment="MDM同步状态：0-未同步 1-已同步 2-同步失败")
    mdm_sync_time = Column(DateTime, nullable=True, comment="最后同步时间")
    mdm_version = Column(String(50), nullable=True, comment="MDM数据版本")
    
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关联
    parent = relationship("Department", remote_side=[id], backref="children")
    employees = relationship("Employee", back_populates="department")

    def __repr__(self):
        return f"<Department(code={self.dept_code}, name={self.dept_name})>"


# ─── 员工表 ─────────────────────────────────────────────────────────────────────

class Employee(Base):
    """
    员工信息表
    存储工号、姓名、职级、所属部门等信息
    支持MDM主数据同步接口规范
    """
    __tablename__ = "sys_employee"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    emp_no = Column(String(50), unique=True, nullable=False, index=True, comment="工号(MDM主编码CODE)")
    emp_name = Column(String(50), nullable=False, comment="姓名(MDM DESC1)")
    level = Column(SQLEnum(EmployeeLevel), nullable=False, default=EmployeeLevel.NORMAL, comment="职级")
    level_code = Column(String(50), nullable=True, comment="职级编码(MDM DESC11)")
    level_name = Column(String(100), nullable=True, comment="职级名称(MDM DESC19)")
    title = Column(String(100), nullable=True, comment="职称/岗位")
    position_code = Column(String(50), nullable=True, comment="岗位编码(MDM DESC8)")
    dept_id = Column(Integer, ForeignKey("sys_department.id"), nullable=False, comment="所属部门ID")
    dept_code = Column(String(50), nullable=True, comment="所属部门编码(MDM DESC4)")
    dept_name = Column(String(100), nullable=True, comment="所属部门名称(MDM DESC5)")
    phone = Column(String(20), nullable=True, comment="手机号(MDM DESC2)")
    email = Column(String(100), nullable=True, comment="邮箱(MDM DESC3)")
    gender = Column(String(10), nullable=True, comment="性别(MDM DESC12)")
    avatar = Column(String(200), nullable=True, comment="头像URL/图片编码(MDM DESC9)")
    status = Column(Integer, default=1, comment="状态：1-在职 0-离职(MDM DESC7)")
    sso_id = Column(String(100), nullable=True, unique=True, comment="SSO系统用户ID/集团人员ID(MDM DESC10)")
    role = Column(String(50), nullable=False, default="user", comment="角色：admin/knowledge_admin/user")
    
    # MDM扩展字段 - 银行信息
    bank_account_name = Column(String(100), nullable=True, comment="银行户名(MDM DESC15)")
    bank_account = Column(String(50), nullable=True, comment="银行账号(MDM DESC16)")
    bank_branch = Column(String(200), nullable=True, comment="开户银行(MDM DESC17)")
    
    # MDM扩展字段 - 成本中心与常驻地
    cost_center_code = Column(String(50), nullable=True, comment="成本中心编码(MDM DESC13)")
    location_code = Column(String(50), nullable=True, comment="常驻地地址编码(MDM DESC14)")
    location = Column(String(200), nullable=True, comment="常驻地地址(MDM DESC18)")
    
    # MDM同步管理字段
    mdm_uuid = Column(String(100), nullable=True, unique=True, comment="MDM数据唯一标识UUID")
    mdm_sync_status = Column(Integer, default=0, comment="MDM同步状态：0-未同步 1-已同步 2-同步失败")
    mdm_sync_time = Column(DateTime, nullable=True, comment="最后同步时间")
    mdm_version = Column(String(50), nullable=True, comment="MDM数据版本")
    
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关联
    department = relationship("Department", back_populates="employees")
    coin_account = relationship("CoinAccount", back_populates="employee", uselist=False)
    documents = relationship("KnowledgeDocument", back_populates="author_employee")

    # 索引
    __table_args__ = (
        Index("idx_emp_dept", "dept_id"),
        Index("idx_emp_name", "emp_name"),
        Index("idx_emp_dept_code", "dept_code"),
        Index("idx_emp_mdm_uuid", "mdm_uuid"),
    )

    def __repr__(self):
        return f"<Employee(no={self.emp_no}, name={self.emp_name})>"


# ─── 拓拓币账户表 ───────────────────────────────────────────────────────────────

class CoinAccount(Base):
    """
    拓拓币账户表
    每个员工一个账户，记录余额、月配额等
    """
    __tablename__ = "coin_account"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    emp_id = Column(Integer, ForeignKey("sys_employee.id"), unique=True, nullable=False, comment="员工ID")
    balance = Column(Integer, default=0, comment="当前余额")
    monthly_quota = Column(Integer, default=500, comment="每月配额")
    total_income = Column(Integer, default=0, comment="累计收入")
    total_expense = Column(Integer, default=0, comment="累计支出")
    last_grant_date = Column(Date, nullable=True, comment="上次发放日期")
    last_clear_date = Column(Date, nullable=True, comment="上次清零日期")
    status = Column(Integer, default=1, comment="状态：1-正常 0-冻结")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关联
    employee = relationship("Employee", back_populates="coin_account")
    transactions = relationship("CoinTransaction", back_populates="account")

    def __repr__(self):
        return f"<CoinAccount(emp_id={self.emp_id}, balance={self.balance})>"


# ─── 拓拓币交易流水表 ───────────────────────────────────────────────────────────

class CoinTransaction(Base):
    """
    拓拓币交易流水表
    记录每一笔积分的收支明细
    """
    __tablename__ = "coin_transaction"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    account_id = Column(Integer, ForeignKey("coin_account.id"), nullable=False, comment="账户ID")
    emp_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=True, index=True, comment="员工ID（冗余，便于查询）")
    type = Column(SQLEnum(TransactionType, values_callable=lambda x: [e.value for e in x]), nullable=False, comment="交易类型：income/expense")
    source = Column(SQLEnum(TransactionSource, values_callable=lambda x: [e.value for e in x]), nullable=False, comment="交易来源")
    amount = Column(Integer, nullable=False, comment="交易金额（正数）")
    balance_after = Column(Integer, nullable=False, comment="交易后余额")
    description = Column(String(500), nullable=True, comment="交易描述")
    ref_type = Column(String(50), nullable=True, comment="关联对象类型（document/grant等）")
    ref_id = Column(Integer, nullable=True, comment="关联对象ID")
    operator_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=True, comment="操作人ID（管理员发放时）")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")

    # 关联
    account = relationship("CoinAccount", back_populates="transactions")
    operator = relationship("Employee", foreign_keys=[operator_id])
    employee = relationship("Employee", foreign_keys=[emp_id])

    # 索引
    __table_args__ = (
        Index("idx_tx_account", "account_id"),
        Index("idx_tx_emp_id", "emp_id"),
        Index("idx_tx_type", "type"),
        Index("idx_tx_created", "created_at"),
        Index("idx_tx_ref", "ref_type", "ref_id"),
    )

    def __repr__(self):
        return f"<CoinTransaction(id={self.id}, type={self.type}, amount={self.amount})>"


# ─── 拓拓币发放记录表 ───────────────────────────────────────────────────────────

class CoinGrantRecord(Base):
    """
    拓拓币手动发放记录表
    管理员手动发放或特殊配额发放的记录
    """
    __tablename__ = "coin_grant_record"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    grantee_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=False, comment="接收人ID")
    granter_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=False, comment="发放人ID（管理员）")
    amount = Column(Integer, nullable=False, comment="发放数量")
    reason = Column(String(500), nullable=True, comment="发放原因")
    grant_type = Column(String(50), default="manual", comment="发放类型：manual/special")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")

    # 关联
    grantee = relationship("Employee", foreign_keys=[grantee_id])
    granter = relationship("Employee", foreign_keys=[granter_id])

    def __repr__(self):
        return f"<CoinGrantRecord(grantee={self.grantee_id}, amount={self.amount})>"


# ─── 知识分类配置表 ─────────────────────────────────────────────────────────────

class CategoryConfig(Base):
    """
    知识分类配置表
    配置一二级分类及对应的积分获取规则
    """
    __tablename__ = "category_config"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    parent_id = Column(Integer, ForeignKey("category_config.id"), nullable=True, comment="父分类ID（一级分类为null）")
    category_code = Column(String(50), unique=True, nullable=False, index=True, comment="分类编码")
    category_name = Column(String(100), nullable=False, comment="分类名称")
    level = Column(Integer, nullable=False, default=1, comment="分类级别：1-一级 2-二级 3-三级")
    icon = Column(String(50), nullable=True, comment="图标名称")
    color = Column(String(100), nullable=True, comment="颜色样式")
    sort_order = Column(Integer, default=0, comment="排序号")

    # 积分规则配置
    coins_reward = Column(Integer, nullable=True, comment="该分类的积分奖励（覆盖默认规则）")
    doc_type = Column(String(50), nullable=True, comment="文档类型（影响积分）")

    # 权限配置：存储可查看的部门ID，多个用逗号分隔
    permission = Column(Text, nullable=True, comment="可查看的部门ID列表，逗号分隔，空表示全员可见")

    status = Column(Integer, default=1, comment="状态：1-启用 0-禁用")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关联
    parent = relationship("CategoryConfig", remote_side=[id], backref="children")

    def __repr__(self):
        return f"<CategoryConfig(code={self.category_code}, name={self.category_name}, level={self.level})>"


# ─── 知识文档表 ─────────────────────────────────────────────────────────────────

class KnowledgeDocument(Base):
    """
    知识文档表
    存储上传的知识文档信息
    """
    __tablename__ = "knowledge_document"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    title = Column(String(300), nullable=False, comment="文档标题")
    category_id = Column(Integer, ForeignKey("category_config.id"), nullable=True, comment="所属分类ID")
    doc_type = Column(String(50), nullable=True, comment="文档类型")
    file_name = Column(String(300), nullable=True, comment="文件名")
    file_path = Column(String(500), nullable=True, comment="文件存储路径")
    file_unique_key = Column(String(800), unique=True, nullable=True, comment="文件唯一标识(file_path+file_name)")
    file_url = Column(Text, nullable=True, comment="文件URL地址")
    file_size = Column(String(50), nullable=True, comment="文件大小")
    author_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=False, comment="上传人ID")
    description = Column(Text, nullable=True, comment="文档描述")
    status = Column(SQLEnum(DocStatus), default=DocStatus.PENDING, comment="文档状态")
    coins_earned = Column(Integer, default=0, comment="获得积分")
    view_count = Column(Integer, default=0, comment="浏览次数")
    download_count = Column(Integer, default=0, comment="下载次数")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关联
    author_employee = relationship("Employee", back_populates="documents")
    category = relationship("CategoryConfig")
    review_records = relationship("DocumentReviewRecord", back_populates="document")

    # 索引
    __table_args__ = (
        Index("idx_doc_category", "category_id"),
        Index("idx_doc_author", "author_id"),
        Index("idx_doc_status", "status"),
        Index("idx_doc_created", "created_at"),
    )

    def __repr__(self):
        return f"<KnowledgeDocument(id={self.id}, title={self.title})>"


# ─── 文档审核记录表 ─────────────────────────────────────────────────────────────

class DocumentReviewRecord(Base):
    """
    文档审核记录表
    记录每次审核操作
    """
    __tablename__ = "document_review_record"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    doc_id = Column(Integer, ForeignKey("knowledge_document.id"), nullable=False, comment="文档ID")
    reviewer_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=False, comment="审核人ID")
    action = Column(SQLEnum(DocStatus), nullable=False, comment="审核动作：approved/rejected")
    note = Column(Text, nullable=True, comment="审核意见")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")

    # 关联
    document = relationship("KnowledgeDocument", back_populates="review_records")
    reviewer = relationship("Employee")

    def __repr__(self):
        return f"<DocumentReviewRecord(doc_id={self.doc_id}, action={self.action})>"


# ─── 特殊配额申请表 ─────────────────────────────────────────────────────────────

class SpecialQuotaRequest(Base):
    """
    特殊配额申请表
    部门申请额外积分配额
    """
    __tablename__ = "special_quota_request"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    dept_id = Column(Integer, ForeignKey("sys_department.id"), nullable=False, comment="申请部门ID")
    applicant_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=False, comment="申请人ID")
    approver_id = Column(Integer, ForeignKey("sys_employee.id"), nullable=True, comment="审批人ID")
    amount = Column(Integer, nullable=False, comment="申请额度")
    reason = Column(Text, nullable=False, comment="申请原因")
    status = Column(SQLEnum(RequestStatus), default=RequestStatus.PENDING, comment="审批状态")
    approve_note = Column(Text, nullable=True, comment="审批意见")
    approve_at = Column(DateTime, nullable=True, comment="审批时间")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")

    # 关联
    department = relationship("Department")
    applicant = relationship("Employee", foreign_keys=[applicant_id])
    approver = relationship("Employee", foreign_keys=[approver_id])

    def __repr__(self):
        return f"<SpecialQuotaRequest(dept={self.dept_id}, amount={self.amount})>"


# ─── 定时任务日志表 ─────────────────────────────────────────────────────────────

class SchedulerLog(Base):
    """
    定时任务执行日志表
    记录每次定时任务的执行情况
    """
    __tablename__ = "scheduler_log"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    task_type = Column(SQLEnum(SchedulerTaskType), nullable=False, comment="任务类型")
    task_name = Column(String(100), nullable=False, comment="任务名称")
    status = Column(String(20), nullable=False, comment="执行状态：success/failed/running")
    total_count = Column(Integer, default=0, comment="处理总数")
    success_count = Column(Integer, default=0, comment="成功数")
    fail_count = Column(Integer, default=0, comment="失败数")
    detail = Column(Text, nullable=True, comment="执行详情/错误信息")
    started_at = Column(DateTime, nullable=False, comment="开始时间")
    finished_at = Column(DateTime, nullable=True, comment="结束时间")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")

    def __repr__(self):
        return f"<SchedulerLog(task={self.task_type}, status={self.status})>"


# ─── 会话历史表（OCR / 问答上下文记录） ───────────────────────────────────────

class ChatHistory(Base):
    """
    会话历史表
    按 session_id 记录每次 OCR / 问答的文本内容，
    后续同 session_id 请求时可读取历史上下文。
    """
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    session_id = Column(String(100), nullable=False, index=True, comment="会话ID")
    ocr = Column(Text, nullable=True, comment="OCR 提取的文本内容")
    file_name = Column(String(300), nullable=True, comment="文件名")
    file_url = Column(Text, nullable=True, comment="文件URL")
    created_at = Column(DateTime, server_default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), comment="更新时间")

    __table_args__ = (
        Index("idx_chat_history_session", "session_id"),
    )

    def __repr__(self):
        return f"<ChatHistory(session_id={self.session_id}, file={self.file_name})>"


# ─── QA 聊天附件表（OCR 文本存储） ────────────────────────────────────────────

class QaChatAttachment(Base):
    """
    QA 聊天附件表
    存储会话中 OCR 提取的文本内容，供后续问答引用。
    """
    __tablename__ = "t_qa_chat_attachment"

    id = Column(BigInteger, primary_key=True, autoincrement=True, comment="主键ID")
    session_id = Column(BigInteger, nullable=False, index=True, comment="会话ID")
    message_id = Column(BigInteger, nullable=True, index=True, comment="消息ID")
    attach_id = Column(BigInteger, nullable=True, comment="附件ID")
    file_name = Column(String(500), nullable=True, comment="文件名")
    file_url = Column(String(1000), nullable=False, comment="文件URL")
    ocr_text = Column(Text, nullable=True, comment="OCR 提取的文本内容")
    ocr_status = Column(Integer, nullable=False, default=0, comment="OCR 状态：0-未处理 1-处理中 2-已完成")
    total_tokens = Column(BigInteger, nullable=True, comment="总 token 数")
    create_time = Column(DateTime, nullable=True, comment="创建时间")
    update_time = Column(DateTime, nullable=True, comment="更新时间")
    status = Column(Integer, nullable=True, index=True, comment="状态")
    is_deleted = Column(Integer, nullable=False, default=0, comment="是否删除：0-未删除 1-已删除")

    __table_args__ = (
        Index("idx_qa_chat_attachment_session", "session_id"),
    )

    def __repr__(self):
        return f"<QaChatAttachment(session_id={self.session_id}, file={self.file_name})>"
