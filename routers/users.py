"""
知识中台 - 人员与部门路由
提供：获取人员信息、部门信息接口
支持MDM主数据同步接口规范
"""
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, Query, HTTPException, Body
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, joinedload
from typing import Optional, List, Dict, Any

from database import get_db
from db.models import Department, Employee, CoinAccount
from schemas import (
    DepartmentOut, EmployeeOut, EmployeeListOut, UserInfo,
    MDMEmployeeRequest, MDMEmployeeResponse, MDMDepartmentRequest, MDMDepartmentResponse,
    EmployeeMDMOut, DepartmentMDMOut
)
from auth import get_current_user, get_current_user_from_db, require_admin
from services.mdm_sync_service import MDMSyncService

router = APIRouter(prefix="/api", tags=["人员与部门"])


# ─── 人员信息接口 ───────────────────────────────────────────────────────────────

@router.get("/employees/me", response_model=UserInfo, summary="获取当前登录用户信息")
async def get_me(
    current_user: dict = Depends(get_current_user_from_db),
):
    """
    获取当前登录用户的完整信息
    - 包含工号、姓名、职级、部门、拓拓币余额等
    """
    return UserInfo(
        emp_id=current_user.get("emp_id"),
        emp_no=current_user.get("emp_no", ""),
        emp_name=current_user.get("emp_name", ""),
        level=current_user.get("level", "normal"),
        title=current_user.get("title"),
        dept_name=current_user.get("dept_name", ""),
        balance=current_user.get("balance", 0),
        monthly_quota=current_user.get("monthly_quota", 0),
        role=current_user.get("role", "user"),
    )


@router.get("/employees", response_model=EmployeeListOut, summary="获取人员信息列表")
async def get_employees(
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    search: Optional[str] = Query(None, description="搜索（工号/姓名）"),
    dept_id: Optional[int] = Query(None, description="部门ID筛选"),
    dept_code: Optional[str] = Query(None, description="部门编码筛选"),
    level: Optional[str] = Query(None, description="职级筛选：normal/middle/high"),
    status: Optional[int] = Query(1, description="状态：1-在职 0-离职"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取人员信息列表
    - 支持分页、搜索、部门筛选、职级筛选
    - 返回工号、姓名、职级、部门等信息
    """
    query = db.query(Employee).options(joinedload(Employee.department))

    if search:
        query = query.filter(
            (Employee.emp_no.contains(search)) | (Employee.emp_name.contains(search))
        )
    if dept_id:
        query = query.filter(Employee.dept_id == dept_id)
    if dept_code:
        query = query.filter(Employee.dept_code == dept_code)
    if level:
        query = query.filter(Employee.level == level)
    if status is not None:
        query = query.filter(Employee.status == status)

    total = query.count()
    employees = query.order_by(Employee.emp_no) \
        .offset((page - 1) * page_size).limit(page_size).all()

    return EmployeeListOut(
        employees=employees,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/employees/{emp_no}", response_model=EmployeeOut, summary="获取指定人员信息")
async def get_employee_by_no(
    emp_no: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    根据工号获取人员详细信息
    - 包含工号、姓名、职级、部门、联系方式等
    """
    employee = db.query(Employee) \
        .options(joinedload(Employee.department)) \
        .filter(Employee.emp_no == emp_no) \
        .first()

    if not employee:
        raise HTTPException(status_code=404, detail=f"员工 {emp_no} 不存在")

    return employee


# ─── 部门信息接口 ───────────────────────────────────────────────────────────────

@router.get("/departments", response_model=list[DepartmentOut], summary="获取部门信息列表")
async def get_departments(
    status: Optional[int] = Query(1, description="状态：1-启用 0-禁用"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取部门信息列表
    - 返回部门编码、部门名称等信息
    - 用于前端下拉选择框等场景
    """
    query = db.query(Department)
    if status is not None:
        query = query.filter(Department.status == status)

    departments = query.order_by(Department.sort_order).all()
    return departments


@router.get("/departments/{dept_code}", response_model=DepartmentOut, summary="获取指定部门信息")
async def get_department_by_code(
    dept_code: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    根据部门编码获取部门详细信息
    """
    dept = db.query(Department).filter(Department.dept_code == dept_code).first()
    if not dept:
        raise HTTPException(status_code=404, detail=f"部门 {dept_code} 不存在")
    return dept


@router.get("/departments/{dept_code}/employees", summary="获取部门下的人员列表")
async def get_department_employees(
    dept_code: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """获取指定部门下的所有在职员工"""
    dept = db.query(Department).filter(Department.dept_code == dept_code).first()
    if not dept:
        raise HTTPException(status_code=404, detail=f"部门 {dept_code} 不存在")

    employees = db.query(Employee) \
        .filter(Employee.dept_id == dept.id, Employee.status == 1) \
        .all()

    return {
        "department": {"dept_code": dept.dept_code, "dept_name": dept.dept_name},
        "employees": [
            {
                "emp_no": e.emp_no,
                "emp_name": e.emp_name,
                "level": e.level.value if e.level else "normal",
                "title": e.title,
            }
            for e in employees
        ],
        "total": len(employees),
    }


# ─── MDM主数据同步接口 ──────────────────────────────────────────────────────────
# 接口规范：浙商中拓集团股份有限公司-人员/行政组织主数据系统接口技术规范v1.4/v1.3
# 接口编码：hr_to_mdm_ryzsj (人员), hr_to_mdm_xzzz (行政组织)

@router.post("/mdm/employee/sync", summary="MDM人员数据同步接收接口", tags=["人员与部门"])
async def sync_employee_from_mdm(
    request: MDMEmployeeRequest = Body(...),
    usercode: Optional[str] = Query(None, description="业务系统用户代码"),
    password: Optional[str] = Query(None, description="业务系统密码"),
    db: Session = Depends(get_db),
):
    """
    MDM人员数据同步接收接口
    - 接口编码: hr_to_mdm_ryzsj
    - 接收MDM系统推送的人员主数据
    - 根据CODE判断数据是否已存在，不存在则新增，存在则更新
    - 返回MDM标准格式的同步结果
    
    请求报文格式:
    {
        "ESB": {
            "DATA": {
                "DATAINFOS": {
                    "PUUID": "批次数据UUID",
                    "DATAINFO": [
                        {
                            "CODE": "主编码(工号)",
                            "DESC1": "姓名",
                            "DESC2": "手机号",
                            "DESC3": "邮箱",
                            "DESC4": "所属部门编码",
                            "DESC5": "所属部门名称",
                            "DESC7": "状态",
                            "DESC8": "岗位编码",
                            "DESC9": "图片编码",
                            "DESC10": "集团人员ID",
                            "DESC11": "职级编码",
                            "DESC12": "性别",
                            "DESC13": "成本中心编码",
                            "DESC14": "常驻地地址编码",
                            "DESC15": "银行户名",
                            "DESC16": "银行账号",
                            "DESC17": "开户银行",
                            "DESC18": "常驻地地址",
                            "DESC19": "职级名称",
                            "UUID": "UUID"
                        }
                    ]
                }
            }
        }
    }
    """
    try:
        # 解析ESB报文
        esb_data = request.ESB
        data = esb_data.get("DATA", {})
        datainfos = data.get("DATAINFOS", {})
        puuid = datainfos.get("PUUID", str(uuid.uuid4()))
        datainfo_list = datainfos.get("DATAINFO", [])
        
        if not datainfo_list:
            return JSONResponse(content={
                "RESULT": "E",
                "DESC": "未提供人员数据",
                "DATA": {
                    "DATAINFOS": {
                        "PUUID": puuid,
                        "DATAINFO": []
                    }
                }
            })
        
        # 批量同步人员数据
        sync_results = []
        for emp_data in datainfo_list:
            result = MDMSyncService.sync_employee_from_mdm(db, emp_data)
            sync_results.append(result)
        
        # 统计结果
        success_count = sum(1 for r in sync_results if r["SYNSTATUS"] == "0")
        fail_count = len(sync_results) - success_count
        
        # 构建响应
        return JSONResponse(content={
            "RESULT": "S" if fail_count == 0 else "E",
            "DESC": f"处理完成，成功{success_count}条，失败{fail_count}条",
            "DATA": {
                "DATAINFOS": {
                    "PUUID": puuid,
                    "DATAINFO": sync_results
                }
            }
        })
        
    except Exception as e:
        return JSONResponse(content={
            "RESULT": "E",
            "DESC": f"处理异常: {str(e)}",
            "DATA": {}
        })


@router.post("/mdm/department/sync", summary="MDM部门数据同步接收接口", tags=["人员与部门"])
async def sync_department_from_mdm(
    request: MDMDepartmentRequest = Body(...),
    usercode: Optional[str] = Query(None, description="业务系统用户代码"),
    password: Optional[str] = Query(None, description="业务系统密码"),
    db: Session = Depends(get_db),
):
    """
    MDM部门数据同步接收接口
    - 接口编码: hr_to_mdm_xzzz
    - 接收MDM系统推送的行政组织主数据
    - 根据CODE判断数据是否已存在，不存在则新增，存在则更新
    - 返回MDM标准格式的同步结果
    
    请求报文格式:
    {
        "ESB": {
            "DATA": {
                "DATAINFOS": {
                    "PUUID": "批次数据UUID",
                    "DATAINFO": [
                        {
                            "CODE": "主编码(部门编码)",
                            "DESC1": "部门名称",
                            "DESC2": "上级部门编码",
                            "DESC3": "状态",
                            "UUID": "UUID"
                        }
                    ]
                }
            }
        }
    }
    """
    try:
        # 解析ESB报文
        esb_data = request.ESB
        data = esb_data.get("DATA", {})
        datainfos = data.get("DATAINFOS", {})
        puuid = datainfos.get("PUUID", str(uuid.uuid4()))
        datainfo_list = datainfos.get("DATAINFO", [])
        
        if not datainfo_list:
            return JSONResponse(content={
                "RESULT": "E",
                "DESC": "未提供部门数据",
                "DATA": {
                    "DATAINFOS": {
                        "PUUID": puuid,
                        "DATAINFO": []
                    }
                }
            })
        
        # 批量同步部门数据
        sync_results = []
        for dept_data in datainfo_list:
            result = MDMSyncService.sync_department_from_mdm(db, dept_data)
            sync_results.append(result)
        
        # 统计结果
        success_count = sum(1 for r in sync_results if r["SYNSTATUS"] == "0")
        fail_count = len(sync_results) - success_count
        
        # 构建响应
        return JSONResponse(content={
            "RESULT": "S" if fail_count == 0 else "E",
            "DESC": f"处理完成，成功{success_count}条，失败{fail_count}条",
            "DATA": {
                "DATAINFOS": {
                    "PUUID": puuid,
                    "DATAINFO": sync_results
                }
            }
        })
        
    except Exception as e:
        return JSONResponse(content={
            "RESULT": "E",
            "DESC": f"处理异常: {str(e)}",
            "DATA": {}
        })


@router.post("/mdm/employee/insert", summary="人员数据新增/更新接口", tags=["人员与部门"])
async def insert_employee_data(
    request: MDMEmployeeRequest = Body(...),
    db: Session = Depends(get_db),
):
    """
    人员数据新增/更新接口
    - 根据工号 (CODE) 判断是新增还是更新操作
    - 若工号不存在则创建新记录，若已存在则更新该员工信息
    - 支持批量处理多个员工数据
    - 返回标准的新增响应格式（包含 CODE、UUID、SYNSTATUS、SYNRESULT）
    
    状态字段（DESC7）枚举值：
    - 正式在岗、试用期 → 正常状态（status=1）
    - 退休、离职、辞退、死亡 → 冻结状态（status=0）
    
    请求报文格式:
    {
        "ESB": {
            "DATA": {
                "DATAINFOS": {
                    "PUUID": "批次数据 UUID",
                    "DATAINFO": [
                        {
                            "CODE": "主编码 (工号)",
                            "DESC1": "姓名",
                            "DESC2": "手机号",
                            "DESC3": "邮箱",
                            "DESC4": "所属部门编码",
                            "DESC5": "所属部门名称",
                            "DESC7": "状态（正式在岗/试用期/退休/离职/辞退/死亡）",
                            "DESC8": "岗位编码",
                            "DESC9": "图片编码",
                            "DESC10": "集团人员 ID",
                            "DESC11": "职级编码",
                            "DESC12": "性别",
                            "DESC13": "成本中心编码",
                            "DESC14": "常驻地地址编码",
                            "DESC15": "银行户名",
                            "DESC16": "银行账号",
                            "DESC17": "开户银行",
                            "DESC18": "常驻地地址",
                            "DESC19": "职级名称",
                            "UUID": "UUID"
                        }
                    ]
                }
            }
        }
    }
    """
    try:
        # 解析 ESB 报文
        esb_data = request.ESB
        data = esb_data.get("DATA", {})
        datainfos = data.get("DATAINFOS", {})
        puuid = datainfos.get("PUUID", str(uuid.uuid4()))
        datainfo_list = datainfos.get("DATAINFO", [])
        
        if not datainfo_list:
            return JSONResponse(content={
                "RESULT": "E",
                "DESC": "未提供人员数据",
                "DATA": {
                    "DATAINFOS": {
                        "PUUID": puuid,
                        "DATAINFO": []
                    }
                }
            })
        
        # 批量处理人员数据
        results = []
        success_count = 0
        fail_count = 0
        
        for emp_data in datainfo_list:
            result = MDMSyncService.sync_employee_from_mdm(db, emp_data)
            results.append(result)
            if result["SYNSTATUS"] == "0":
                success_count += 1
            else:
                fail_count += 1
        
        # 构建响应
        return JSONResponse(content={
            "RESULT": "S" if fail_count == 0 else "E",
            "DESC": f"处理完成，成功{success_count}条，失败{fail_count}条",
            "DATA": {
                "DATAINFOS": {
                    "PUUID": puuid,
                    "DATAINFO": results
                }
            }
        })
        
    except Exception as e:
        db.rollback()
        return JSONResponse(content={
            "RESULT": "E",
            "DESC": f"处理异常：{str(e)}",
            "DATA": {}
        })


@router.post("/mdm/department/insert", summary="部门数据新增/更新接口", tags=["人员与部门"])
async def insert_department_data(
    request: MDMDepartmentRequest = Body(...),
    db: Session = Depends(get_db),
):
    """
    部门数据新增/更新接口
    - 根据部门编码 (CODE) 判断是新增还是更新操作
    - 若编码不存在则创建新部门，若已存在则更新该部门信息
    - 支持批量处理多个部门数据
    - 返回标准的新增响应格式（包含 CODE、UUID、SYNSTATUS、SYNRESULT）
    
    注意：部门字段全部为大写不带下划线格式
    - 上级部门编码字段名：PARENTCODE
    - 部门状态字段名：DESC15
    
    请求报文格式:
    {
        "ESB": {
            "DATA": {
                "DATAINFOS": {
                    "PUUID": "批次数据 UUID",
                    "DATAINFO": [
                        {
                            "CODE": "主编码 (部门编码)",
                            "DESC1": "部门名称",
                            "PARENTCODE": "上级部门编码",
                            "DESC15": "状态（1-启用, 0-禁用）",
                            "UUID": "UUID"
                        }
                    ]
                }
            }
        }
    }
    """
    try:
        # 解析 ESB 报文
        esb_data = request.ESB
        data = esb_data.get("DATA", {})
        datainfos = data.get("DATAINFOS", {})
        puuid = datainfos.get("PUUID", str(uuid.uuid4()))
        datainfo_list = datainfos.get("DATAINFO", [])
        
        if not datainfo_list:
            return JSONResponse(content={
                "RESULT": "E",
                "DESC": "未提供部门数据",
                "DATA": {
                    "DATAINFOS": {
                        "PUUID": puuid,
                        "DATAINFO": []
                    }
                }
            })
        
        # 批量处理部门数据
        results = []
        success_count = 0
        fail_count = 0
        
        for dept_data in datainfo_list:
            result = MDMSyncService.sync_department_from_mdm(db, dept_data)
            results.append(result)
            if result["SYNSTATUS"] == "0":
                success_count += 1
            else:
                fail_count += 1
        
        # 构建响应
        return JSONResponse(content={
            "RESULT": "S" if fail_count == 0 else "E",
            "DESC": f"处理完成，成功{success_count}条，失败{fail_count}条",
            "DATA": {
                "DATAINFOS": {
                    "PUUID": puuid,
                    "DATAINFO": results
                }
            }
        })
        
    except Exception as e:
        db.rollback()
        return JSONResponse(content={
            "RESULT": "E",
            "DESC": f"处理异常：{str(e)}",
            "DATA": {}
        })


# ─── MDM 数据查询接口（供 MDM 系统拉取数据） ────────────────────────────────────────

@router.get("/mdm/employee/list", summary="获取人员数据(MDM格式)", tags=["人员与部门"])
async def get_employees_mdm_format(
    sync_status: Optional[int] = Query(None, description="同步状态筛选(0-未同步,1-已同步,2-失败)"),
    limit: int = Query(100, ge=1, le=1000, description="返回数量限制"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取人员数据（MDM格式）
    - 用于MDM系统主动拉取数据
    - 返回符合MDM接口规范的数据格式
    """
    employees_data = MDMSyncService.get_employees_for_mdm_sync(db, sync_status, limit)
    
    return {
        "RESULT": "S",
        "DESC": "获取成功",
        "DATA": {
            "DATAINFOS": {
                "PUUID": str(uuid.uuid4()),
                "DATAINFO": employees_data
            }
        }
    }


@router.get("/mdm/department/list", summary="获取部门数据(MDM格式)", tags=["人员与部门"])
async def get_departments_mdm_format(
    sync_status: Optional[int] = Query(None, description="同步状态筛选"),
    limit: int = Query(100, ge=1, le=1000, description="返回数量限制"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取部门数据（MDM格式）
    - 用于MDM系统主动拉取数据
    - 返回符合MDM接口规范的数据格式
    """
    departments_data = MDMSyncService.get_departments_for_mdm_sync(db, sync_status, limit)
    
    return {
        "RESULT": "S",
        "DESC": "获取成功",
        "DATA": {
            "DATAINFOS": {
                "PUUID": str(uuid.uuid4()),
                "DATAINFO": departments_data
            }
        }
    }


@router.get("/employees/{emp_no}/mdm", summary="获取单个人员数据(MDM格式)", tags=["人员与部门"])
async def get_employee_mdm_format(
    emp_no: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取单个人员数据（MDM格式）
    - 返回符合MDM接口规范的数据格式
    """
    employee = db.query(Employee).filter(Employee.emp_no == emp_no).first()
    if not employee:
        raise HTTPException(status_code=404, detail=f"员工 {emp_no} 不存在")
    
    mdm_data = MDMSyncService.employee_to_mdm_format(employee)
    
    return {
        "RESULT": "S",
        "DESC": "获取成功",
        "DATA": {
            "DATAINFOS": {
                "PUUID": str(uuid.uuid4()),
                "DATAINFO": [mdm_data]
            }
        }
    }


@router.get("/departments/{dept_code}/mdm", summary="获取单个部门数据(MDM格式)", tags=["人员与部门"])
async def get_department_mdm_format(
    dept_code: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取单个部门数据（MDM格式）
    - 返回符合MDM接口规范的数据格式
    """
    dept = db.query(Department).filter(Department.dept_code == dept_code).first()
    if not dept:
        raise HTTPException(status_code=404, detail=f"部门 {dept_code} 不存在")
    
    mdm_data = MDMSyncService.department_to_mdm_format(dept)
    
    return {
        "RESULT": "S",
        "DESC": "获取成功",
        "DATA": {
            "DATAINFOS": {
                "PUUID": str(uuid.uuid4()),
                "DATAINFO": [mdm_data]
            }
        }
    }


# ─── MDM同步状态管理接口 ─────────────────────────────────────────────────────────

# @router.get("/mdm/sync/status", summary="获取MDM同步状态统计", tags=["人员与部门"])
@router.get("/mdm/sync/status", summary="获取MDM同步状态统计", include_in_schema=False)
async def get_mdm_sync_status(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_admin),
):
    """
    获取MDM同步状态统计
    - 人员同步状态统计
    - 部门同步状态统计
    """
    # 人员统计
    emp_total = db.query(Employee).count()
    emp_synced = db.query(Employee).filter(Employee.mdm_sync_status == 1).count()
    emp_failed = db.query(Employee).filter(Employee.mdm_sync_status == 2).count()
    emp_unsynced = emp_total - emp_synced - emp_failed
    
    # 部门统计
    dept_total = db.query(Department).count()
    dept_synced = db.query(Department).filter(Department.mdm_sync_status == 1).count()
    dept_failed = db.query(Department).filter(Department.mdm_sync_status == 2).count()
    dept_unsynced = dept_total - dept_synced - dept_failed
    
    return {
        "employee": {
            "total": emp_total,
            "synced": emp_synced,
            "failed": emp_failed,
            "unsynced": emp_unsynced
        },
        "department": {
            "total": dept_total,
            "synced": dept_synced,
            "failed": dept_failed,
            "unsynced": dept_unsynced
        }
    }
