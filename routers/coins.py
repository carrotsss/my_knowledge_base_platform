"""
知识中台 - 拓拓币路由
数据落表，所有操作基于数据库
"""
from fastapi import APIRouter, Depends, Query, Path, HTTPException
from sqlalchemy.orm import Session
from typing import Optional, List
from database import get_db
from db.models import Employee, CoinAccount, CoinGrantRecord, SpecialQuotaRequest, RequestStatus, Department, KnowledgeDocument, CategoryConfig, DocStatus
from schemas import (
    CoinBalanceOut, CoinTransactionOut, GrantRequestIn, GrantRecordOut,
    CoinRulesOut, SpecialRequestIn, SpecialRequestOut, SpecialRequestActionIn
)
from pydantic import BaseModel


# ─── 请求/响应模型 ──────────────────────────────────────────────────────────────

class FileRewardItem(BaseModel):
    """单个文件项 - 知识中心推送格式"""
    fileApprovalId: str       # 文件审批ID（UUID）
    fileName: str             # 原始文件名
    filePath: str             # 知识库中的文件完整路径
    uploadDir: str            # 上传目录路径
    uploadType: str           # 知识分类
    createUserCode: str       # 创建人工号
    createUserName: str       # 创建人姓名
    createUserGroup: str = "" # 创建人部门
    fileUrl: Optional[str] = ""  # 文件URL地址
    fileUniqueKey: Optional[str] = ""  # 文件唯一标识(file_path+file_name)


class UploadRewardRequest(BaseModel):
    """上传文件奖励拓拓币请求 - 知识中心推送报文格式"""
    fileList: List[FileRewardItem]


class IntelReportConsumeRequest(BaseModel):
    """生成智能情报扣除拓拓币请求 - 额度扣除推送报文格式"""
    userId: str          # 用户ID（工号）
    amount: int          # 本次扣除额度（正数）
    reportName: str      # 关联报告名称
    timestamp: int       # 操作时间戳（毫秒）
from services.coin_service import CoinService
from auth import get_current_user, get_current_user_from_db, require_admin

router = APIRouter(prefix="/api/coins", tags=["拓拓币"])


# ─── 余额与明细 ─────────────────────────────────────────────────────────────────

@router.get("/balance", summary="获取当前用户积分余额")
async def get_balance(
    current_user: dict = Depends(get_current_user_from_db),
    db: Session = Depends(get_db),
):
    """获取当前用户的拓拓币余额概览"""
    emp_id = current_user.get("emp_id")
    if not emp_id:
        return {"balance": 0, "monthly_quota": 0}
    return CoinService.get_balance(db, emp_id)


@router.get("/transactions", summary="获取积分交易明细")
async def get_transactions(
    type: Optional[str] = Query(None, description="income/expense"),
    current_user: dict = Depends(get_current_user_from_db),
    db: Session = Depends(get_db),
):
    """获取当前用户的积分交易流水（不分页，返回全部）"""
    emp_id = current_user.get("emp_id")
    if not emp_id:
        return {"transactions": [], "total": 0}
    items = CoinService.get_transactions(db, emp_id, type)
    return {
        "transactions": [
            {
                "id": t.id,
                "type": t.type.value if t.type else "",
                "source": t.source.value if t.source else "",
                "amount": t.amount,
                "balance_after": t.balance_after,
                "description": t.description,
                "created_at": t.created_at.isoformat() if t.created_at else "",
            }
            for t in items
        ],
        "total": len(items),
    }


@router.get("/admin/transactions/{emp_no}", summary="根据员工工号获取积分交易明细")
async def get_transactions_by_emp_id(
    emp_no: str,
    type: Optional[str] = Query(None, description="income/expense"),
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """管理员根据员工工号获取拓拓币交易明细（不分页，返回全部）"""
    emp = db.query(Employee).filter(Employee.emp_no == emp_no, Employee.status == 1).first()
    if not emp:
        raise HTTPException(status_code=404, detail=f"员工工号 {emp_no} 不存在")
    items = CoinService.get_transactions(db, emp.id, type)
    return {
        "transactions": [
            {
                "id": t.id,
                "type": t.type.value if t.type else "",
                "source": t.source.value if t.source else "",
                "amount": t.amount,
                "balance_after": t.balance_after,
                "description": t.description,
                "created_at": t.created_at.isoformat() if t.created_at else "",
            }
            for t in items
        ],
        "total": len(items),
    }


@router.get("/admin/balance/{emp_no}", summary="根据员工工号获取积分余额")
async def get_balance_by_emp_id(
    emp_no: str,
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """
    管理员根据员工工号获取拓拓币余额概览
    返回：余额、月度配额、总收入/支出、本月收入/支出、上次/下次发放日期
    """
    emp = db.query(Employee).filter(Employee.emp_no == emp_no, Employee.status == 1).first()
    if not emp:
        raise HTTPException(status_code=404, detail=f"员工工号 {emp_no} 不存在")
    return CoinService.get_balance_by_emp_id(db, emp.id)


# ─── 积分规则 ───────────────────────────────────────────────────────────────────

@router.get("/rules", summary="获取积分规则")
async def get_rules(current_user: dict = Depends(get_current_user)):
    """获取拓拓币积分规则说明"""
    return CoinService.get_coin_rules()


# ─── 管理员：手动发放 ───────────────────────────────────────────────────────────

@router.post("/admin/grant", summary="手动发放拓拓币")
async def grant_coins(
    grant: GrantRequestIn,
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """
    管理员手动发放拓拓币给用户
    - 数据落 coin_grant_record 表
    - 同时写入交易流水
    """
    admin_emp_id = current_user.get("emp_id")
    if not admin_emp_id:
        raise HTTPException(status_code=400, detail="管理员信息异常")

    try:
        result = CoinService.grant_coins(db, grant.emp_id, admin_emp_id, grant.amount, grant.reason or "管理员手动补发")
        return {
            "message": f"成功发放 {grant.amount} 拓拓币",
            "balance": result["account"].balance,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/admin/grant-history", summary="获取发放历史")
async def get_grant_history(
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """获取拓拓币发放历史记录（不分页，返回全部）"""
    items = db.query(CoinGrantRecord).order_by(CoinGrantRecord.created_at.desc()).all()
    records = []
    for r in items:
        records.append({
            "id": r.id,
            "grantee_name": r.grantee.emp_name if r.grantee else "",
            "grantee_dept": r.grantee.department.dept_name if r.grantee and r.grantee.department else "",
            "granter_name": r.granter.emp_name if r.granter else "",
            "amount": r.amount,
            "reason": r.reason,
            "grant_type": r.grant_type,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        })
    return {"records": records, "total": len(records)}


# ─── 特殊配额申请 ───────────────────────────────────────────────────────────────

@router.get("/requests", summary="获取特殊配额申请列表")
async def get_special_requests(
    status: Optional[str] = Query(None),
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """获取特殊配额申请列表"""
    query = db.query(SpecialQuotaRequest)
    if status:
        query = query.filter(SpecialQuotaRequest.status == status)
    requests = query.order_by(SpecialQuotaRequest.created_at.desc()).all()

    return {
        "requests": [
            {
                "id": r.id,
                "dept_name": r.department.dept_name if r.department else "",
                "applicant_name": r.applicant.emp_name if r.applicant else "",
                "amount": r.amount,
                "reason": r.reason,
                "status": r.status.value if r.status else "",
                "approve_note": r.approve_note,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in requests
        ],
        "total": len(requests),
    }


@router.post("/requests/action", summary="审批特殊配额申请")
async def handle_special_request(
    action: SpecialRequestActionIn,
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """审批特殊配额申请"""
    from datetime import datetime
    request = db.query(SpecialQuotaRequest).filter(SpecialQuotaRequest.id == action.request_id).first()
    if not request:
        raise HTTPException(status_code=404, detail="申请不存在")
    if request.status != RequestStatus.PENDING:
        raise HTTPException(status_code=400, detail="该申请已处理")

    request.status = action.action
    request.approver_id = current_user.get("emp_id")
    request.approve_note = action.note
    request.approve_at = datetime.now()
    db.commit()

    action_text = "批准" if action.action == RequestStatus.APPROVED else "驳回"
    return {"message": f"申请已{action_text}"}


# ─── 管理员：员工配额列表 ─────────────────────────────────────────────────────────

@router.get("/admin/employees", summary="获取员工配额管理列表")
async def get_admin_employee_list(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=500),
    search: Optional[str] = Query(None, description="搜索姓名或部门"),
    dept_id: Optional[str] = Query(None, description="部门ID筛选"),
    level: Optional[str] = Query(None, description="级别筛选：普通/中层/高层"),
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """
    获取员工配额管理列表（管理员专用）
    包含每个员工的拓拓币账户信息：余额、配额、已消耗、上传数
    """
    # 规范化参数：处理空字符串、"null"、"undefined" 等无效值
    def normalize_str(val):
        if val is None:
            return None
        val = val.strip()
        if val == "" or val.lower() in ("null", "undefined", "none"):
            return None
        return val
    
    def normalize_int(val):
        """字符串转int，无效值返回None"""
        val = normalize_str(val)
        if val is None:
            return None
        try:
            return int(val)
        except (ValueError, TypeError):
            return None
    
    search = normalize_str(search)
    dept_id = normalize_int(dept_id)
    level = normalize_str(level)
    
    items, total = CoinService.get_employee_quota_list(db, page, page_size, search, dept_id, level)
    return {
        "employees": items,
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/admin/stats", summary="获取拓拓币管理统计")
async def get_admin_stats(
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """
    获取拓拓币管理统计数据（管理员专用）
    包含：用户总数、月配额总计、本月已发放、待审特殊申请数
    """
    return CoinService.get_coin_mgmt_stats(db)


@router.get("/admin/departments", summary="获取部门列表（筛选用）")
async def get_admin_departments(
    current_user: dict = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """获取部门列表，用于员工配额管理页面的部门筛选下拉框"""
    departments = db.query(Department).filter(Department.status == 1).order_by(Department.dept_code).all()
    return {
        "departments": [
            {"id": d.id, "dept_code": d.dept_code, "dept_name": d.dept_name}
            for d in departments
        ]
    }


# ─── 上传奖励 & 情报扣除 ───────────────────────────────────────────────────────

@router.post("/upload-reward", summary="上传文件奖励拓拓币（知识中心推送）")
async def upload_reward_coins(
    request: UploadRewardRequest,
    db: Session = Depends(get_db),
):
    """
    知识中心文件推送接口：文件审批上传至知识库成功后，自动给予拓拓币奖励
    同时同步文件信息到 knowledge_document 表
    
    请求格式遵循：
    - 输入：fileList 数组，每个元素包含文件信息（含 fileUrl）
    - 输出：{code: 0, message: "success"} 或 {code: -1, message: "错误描述"}
    
    仅对以下分类给予奖励：
    - 研究资料（品种研究发掘）：10分/份
    - 行业信息（市场情报/产区动态/港口库存/船期货盘/价格行情）：8分/份
    - 市场和客户资料（客商管理/客户资质档案/供应商评估/合作记录）：8分/份
    """
    try:
        # 1. 执行积分奖励
        reward_result = CoinService.reward_for_file_list(db, request.fileList)
        
        # 2. 同步文件信息到 knowledge_document 表
        from routers.knowledge import sync_files_to_knowledge
        sync_result = sync_files_to_knowledge(db, request.fileList)
        
        return {
            "code": 0,
            "message": "success",
            "data": {
                "reward": reward_result,
                "sync": sync_result
            }
        }
    except Exception as e:
        return {"code": -1, "message": str(e)}


@router.post("/consume-intel", summary="生成智能情报扣除拓拓币")
async def consume_intel_report_coins(
    request: IntelReportConsumeRequest,
    db: Session = Depends(get_db),
):
    """
    智能情报额度扣除接口：每次扣除额度后，记录扣除信息
    
    请求格式遵循：
    - 输入：userId(工号), amount(扣除额度), reportName(报告名称), timestamp(毫秒时间戳)
    - 输出：{code: 0, message: "success"} 或 {code: -1, message: "错误描述"}
    """
    try:
        result = CoinService.consume_for_intel_report(
            db=db,
            user_id=request.userId,
            report_name=request.reportName,
            cost=request.amount
        )
        return {"code": 0, "message": "success", "data": result}
    except ValueError as e:
        return {"code": -1, "message": str(e)}
