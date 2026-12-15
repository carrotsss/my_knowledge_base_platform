"""
MDM主数据同步服务
支持人员主数据和行政组织主数据的同步
接口规范：浙商中拓集团股份有限公司-人员/行政组织主数据系统接口技术规范
"""
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import and_

from db.models import Employee, Department, EmployeeLevel


class MDMSyncService:
    """MDM主数据同步服务"""

    # ─── 人员主数据字段映射 ─────────────────────────────────────────────────────
    # MDM DESC字段 → 本地Employee字段
    EMPLOYEE_FIELD_MAPPING = {
        "CODE": "emp_no",           # 主编码 → 工号
        "DESC1": "emp_name",        # 姓名
        "DESC2": "phone",           # 手机号
        "DESC3": "email",           # 邮箱
        "DESC4": "dept_code",       # 所属部门编码
        "DESC5": "dept_name",       # 所属部门名称
        "DESC7": "status",          # 状态 (1-在职, 0-离职)
        "DESC8": "position_code",   # 岗位编码
        "DESC9": "avatar",          # 图片编码/头像
        "DESC10": "sso_id",         # 集团人员ID
        "DESC11": "level_code",     # 职级编码
        "DESC12": "gender",         # 性别
        "DESC13": "cost_center_code",  # 成本中心编码
        "DESC14": "location_code",    # 常驻地地址编码
        "DESC15": "bank_account_name", # 银行户名
        "DESC16": "bank_account",     # 银行账号
        "DESC17": "bank_branch",      # 开户银行
        "DESC18": "location",         # 常驻地地址
        "DESC19": "level_name",       # 职级名称
        "UUID": "mdm_uuid",           # MDM数据唯一标识
    }

    # ─── 人员状态枚举映射 ─────────────────────────────────────────────────────
    # MDM DESC7 状态值 → 本地 status 值（1=正常, 0=冻结）
    EMPLOYEE_STATUS_MAPPING = {
        "正式在岗": 1,   # 正常状态
        "试用期": 1,     # 正常状态
        "退休": 0,       # 冻结状态
        "离职": 0,       # 冻结状态
        "辞退": 0,       # 冻结状态
        "死亡": 0,       # 冻结状态
    }

    # 反向映射：本地 status → MDM 状态文本
    EMPLOYEE_STATUS_REVERSE_MAPPING = {
        1: "正式在岗",
        0: "离职",
    }

    # ─── 行政组织主数据字段映射 ─────────────────────────────────────────────────
    # MDM 字段 → 本地Department字段
    # 注意：部门字段全部为大写不带下划线格式，上级部门编码为 PARENTCODE，状态为 DESC15
    DEPARTMENT_FIELD_MAPPING = {
        "CODE": "dept_code",           # 主编码 → 部门编码
        "DESC1": "dept_name",          # 部门名称
        "PARENTCODE": "parent_dept_code", # 上级部门编码
        "DESC15": "status",            # 状态 (1-启用, 0-禁用)
        "UUID": "mdm_uuid",            # MDM数据唯一标识
    }

    # ─── 职级编码映射 ─────────────────────────────────────────────────────────
    LEVEL_CODE_MAPPING = {
        "normal": EmployeeLevel.NORMAL,
        "middle": EmployeeLevel.MIDDLE,
        "high": EmployeeLevel.HIGH,
        # 浙商中拓职级编码映射（根据实际情况扩展）
        "01": EmployeeLevel.HIGH,    # 高层
        "02": EmployeeLevel.MIDDLE,  # 中层
        "03": EmployeeLevel.NORMAL,  # 普通
    }

    @classmethod
    def sync_employee_from_mdm(cls, db: Session, mdm_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从MDM同步人员数据
        根据CODE判断数据是否已存在，不存在则新增，存在则更新

        Args:
            db: 数据库会话
            mdm_data: MDM格式的人员数据，包含CODE, DESC1~19, UUID等字段

        Returns:
            同步结果，包含CODE, UUID, SYNSTATUS, SYNRESULT
        """
        code = mdm_data.get("CODE", "")
        mdm_uuid = mdm_data.get("UUID", str(uuid.uuid4()))

        if not code:
            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "1",
                "SYNRESULT": "主编码(CODE)不能为空"
            }

        try:
            # 查找是否已存在
            employee = db.query(Employee).filter(Employee.emp_no == code).first()

            # 解析部门编码，获取部门ID
            dept_code = mdm_data.get("DESC4", "")
            dept_id = None
            if dept_code:
                dept = db.query(Department).filter(Department.dept_code == dept_code).first()
                if dept:
                    dept_id = dept.id
                else:
                    # 部门不存在，使用默认部门或创建
                    default_dept = db.query(Department).first()
                    if default_dept:
                        dept_id = default_dept.id
                    else:
                        return {
                            "CODE": code,
                            "UUID": mdm_uuid,
                            "SYNSTATUS": "1",
                            "SYNRESULT": f"部门编码 {dept_code} 不存在"
                        }

            # 解析职级
            level_code = mdm_data.get("DESC11", "normal")
            level = cls.LEVEL_CODE_MAPPING.get(level_code, EmployeeLevel.NORMAL)
            if isinstance(level, str):
                level = EmployeeLevel(level)

            # 解析状态（DESC7 为中文枚举值：正式在岗、试用期、退休、离职、辞退、死亡）
            status_str = mdm_data.get("DESC7", "正式在岗")
            status = cls.EMPLOYEE_STATUS_MAPPING.get(status_str, 1)  # 默认正常状态

            # 构建员工数据
            employee_data = {
                "emp_no": code,
                "emp_name": mdm_data.get("DESC1", ""),
                "level": level,
                "level_code": level_code,
                "level_name": mdm_data.get("DESC19", ""),
                "title": mdm_data.get("DESC8", ""),
                "position_code": mdm_data.get("DESC8", ""),
                "dept_id": dept_id or 1,  # 默认部门 ID 为 1
                "dept_code": dept_code,
                "dept_name": mdm_data.get("DESC5", ""),
                "phone": mdm_data.get("DESC2", ""),
                "email": mdm_data.get("DESC3", ""),
                "gender": mdm_data.get("DESC12", ""),
                "avatar": mdm_data.get("DESC9", ""),
                "status": status,
                "bank_account_name": mdm_data.get("DESC15", ""),
                "bank_account": mdm_data.get("DESC16", ""),
                "bank_branch": mdm_data.get("DESC17", ""),
                "cost_center_code": mdm_data.get("DESC13", ""),
                "location_code": mdm_data.get("DESC14", ""),
                "location": mdm_data.get("DESC18", ""),
                "mdm_sync_status": 1,
                "mdm_sync_time": datetime.now(),
            }

            # 仅在有值时才设置 UUID 相关字段（避免唯一索引冲突）
            if mdm_uuid:
                employee_data["mdm_uuid"] = mdm_uuid
            if mdm_data.get("DESC10"):  # DESC10 = sso_id
                employee_data["sso_id"] = mdm_data.get("DESC10")

            if employee:
                # 更新现有员工
                for key, value in employee_data.items():
                    if hasattr(employee, key):
                        setattr(employee, key, value)
                employee.updated_at = datetime.now()
                action = "更新"
            else:
                # 新增员工
                employee = Employee(**employee_data)
                db.add(employee)
                action = "新增"

            db.commit()

            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "0",
                "SYNRESULT": f"{action}成功"
            }

        except Exception as e:
            db.rollback()
            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "1",
                "SYNRESULT": f"同步失败: {str(e)}"
            }

    @classmethod
    def sync_department_from_mdm(cls, db: Session, mdm_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从MDM同步行政组织数据
        根据CODE判断数据是否已存在，不存在则新增，存在则更新

        Args:
            db: 数据库会话
            mdm_data: MDM格式的部门数据，包含CODE, DESC1~3, UUID等字段

        Returns:
            同步结果，包含CODE, UUID, SYNSTATUS, SYNRESULT
        """
        code = mdm_data.get("CODE", "")
        mdm_uuid = mdm_data.get("UUID", str(uuid.uuid4()))

        if not code:
            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "1",
                "SYNRESULT": "主编码(CODE)不能为空"
            }

        try:
            # 查找是否已存在
            department = db.query(Department).filter(Department.dept_code == code).first()

            # 解析上级部门编码（字段名为 PARENTCODE），获取上级部门ID
            parent_dept_code = mdm_data.get("PARENTCODE", "")
            parent_id = None
            if parent_dept_code:
                parent_dept = db.query(Department).filter(Department.dept_code == parent_dept_code).first()
                if parent_dept:
                    parent_id = parent_dept.id

            # 解析状态（DESC15）
            status_str = mdm_data.get("DESC15", "1")
            status = int(status_str) if status_str else 1

            # 构建部门数据
            dept_data = {
                "dept_code": code,
                "dept_name": mdm_data.get("DESC1", ""),
                "parent_dept_code": parent_dept_code,
                "parent_id": parent_id,
                "status": status,
                "mdm_uuid": mdm_uuid,
                "mdm_sync_status": 1,
                "mdm_sync_time": datetime.now(),
            }

            if department:
                # 更新现有部门
                for key, value in dept_data.items():
                    if hasattr(department, key):
                        setattr(department, key, value)
                department.updated_at = datetime.now()
                action = "更新"
            else:
                # 新增部门
                department = Department(**dept_data)
                db.add(department)
                action = "新增"

            db.commit()

            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "0",
                "SYNRESULT": f"{action}成功"
            }

        except Exception as e:
            db.rollback()
            return {
                "CODE": code,
                "UUID": mdm_uuid,
                "SYNSTATUS": "1",
                "SYNRESULT": f"同步失败: {str(e)}"
            }

    @classmethod
    def batch_sync_employees(cls, db: Session, employees_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        批量同步人员数据

        Args:
            db: 数据库会话
            employees_data: MDM格式的人员数据列表

        Returns:
            批量同步结果
        """
        results = []
        success_count = 0
        fail_count = 0

        for emp_data in employees_data:
            result = cls.sync_employee_from_mdm(db, emp_data)
            results.append(result)
            if result["SYNSTATUS"] == "0":
                success_count += 1
            else:
                fail_count += 1

        return {
            "total": len(employees_data),
            "success_count": success_count,
            "fail_count": fail_count,
            "results": results
        }

    @classmethod
    def batch_sync_departments(cls, db: Session, departments_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        批量同步部门数据

        Args:
            db: 数据库会话
            departments_data: MDM格式的部门数据列表

        Returns:
            批量同步结果
        """
        results = []
        success_count = 0
        fail_count = 0

        for dept_data in departments_data:
            result = cls.sync_department_from_mdm(db, dept_data)
            results.append(result)
            if result["SYNSTATUS"] == "0":
                success_count += 1
            else:
                fail_count += 1

        return {
            "total": len(departments_data),
            "success_count": success_count,
            "fail_count": fail_count,
            "results": results
        }

    @classmethod
    def employee_to_mdm_format(cls, employee: Employee) -> Dict[str, Any]:
        """
        将Employee对象转换为MDM格式

        Args:
            employee: Employee对象

        Returns:
            MDM格式的人员数据
        """
        return {
            "CODE": employee.emp_no,
            "UUID": employee.mdm_uuid or "",
            "DESC1": employee.emp_name or "",
            "DESC2": employee.phone or "",
            "DESC3": employee.email or "",
            "DESC4": employee.dept_code or "",
            "DESC5": employee.dept_name or "",
            "DESC7": cls.EMPLOYEE_STATUS_REVERSE_MAPPING.get(employee.status, "正式在岗"),
            "DESC8": employee.position_code or "",
            "DESC9": employee.avatar or "",
            "DESC10": employee.sso_id or "",
            "DESC11": employee.level_code or (employee.level.value if employee.level else "normal"),
            "DESC12": employee.gender or "",
            "DESC13": employee.cost_center_code or "",
            "DESC14": employee.location_code or "",
            "DESC15": employee.bank_account_name or "",
            "DESC16": employee.bank_account or "",
            "DESC17": employee.bank_branch or "",
            "DESC18": employee.location or "",
            "DESC19": employee.level_name or "",
        }

    @classmethod
    def department_to_mdm_format(cls, department: Department) -> Dict[str, Any]:
        """
        将Department对象转换为MDM格式

        Args:
            department: Department对象

        Returns:
            MDM格式的部门数据
        """
        return {
            "CODE": department.dept_code,
            "UUID": department.mdm_uuid or "",
            "DESC1": department.dept_name or "",
            "PARENTCODE": department.parent_dept_code or "",
            "DESC15": str(department.status) if department.status else "1",
        }

    @classmethod
    def get_employees_for_mdm_sync(cls, db: Session, sync_status: Optional[int] = None,
                                   limit: int = 100) -> List[Dict[str, Any]]:
        """
        获取需要同步到MDM的人员列表

        Args:
            db: 数据库会话
            sync_status: 同步状态筛选（0-未同步, 1-已同步, 2-同步失败）
            limit: 返回数量限制

        Returns:
            MDM格式的人员数据列表
        """
        query = db.query(Employee)
        if sync_status is not None:
            query = query.filter(Employee.mdm_sync_status == sync_status)

        employees = query.limit(limit).all()
        return [cls.employee_to_mdm_format(emp) for emp in employees]

    @classmethod
    def get_departments_for_mdm_sync(cls, db: Session, sync_status: Optional[int] = None,
                                     limit: int = 100) -> List[Dict[str, Any]]:
        """
        获取需要同步到MDM的部门列表

        Args:
            db: 数据库会话
            sync_status: 同步状态筛选
            limit: 返回数量限制

        Returns:
            MDM格式的部门数据列表
        """
        query = db.query(Department)
        if sync_status is not None:
            query = query.filter(Department.mdm_sync_status == sync_status)

        departments = query.limit(limit).all()
        return [cls.department_to_mdm_format(dept) for dept in departments]
