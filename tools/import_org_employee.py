"""
从 Excel 导入组织和人员数据到 sys_department 和 sys_employee 表。
- 组织(2).xlsx  → sys_department（按 dept_code 去重）
- 人员信息(3).xlsx → sys_employee（按 emp_no 去重）

用法：
  cd backend
  python tools/import_org_employee.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from openpyxl import load_workbook
from database import SessionLocal
from db.models import Department, Employee
from sqlalchemy import text

BASE_DIR = os.path.join(os.path.dirname(__file__), '..', '..')
ORG_FILE = os.path.join(BASE_DIR, '组织 (2).xlsx')
EMP_FILE = os.path.join(BASE_DIR, '人员信息 (3).xlsx')


def str_val(v):
    """将单元格值转为字符串，None 或空返回 None"""
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def import_departments(db):
    """导入组织数据到 sys_department"""
    if not os.path.exists(ORG_FILE):
        print(f"❌ 文件不存在: {ORG_FILE}")
        return 0, 0

    wb = load_workbook(ORG_FILE, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    print(f"\n📂 组织文件列头: {headers}")

    # 列映射
    col_map = {
        '组织编码': 0,
        '部门名称': 1,
        '部门层级': 2,
        '上级编码': 3,
        '部门状态': 4,
    }
    # 动态查找列索引
    for i, h in enumerate(headers):
        if h in col_map:
            col_map[h] = i

    rows = list(ws.iter_rows(min_row=2, values_only=True))
    wb.close()
    print(f"📖 读取到 {len(rows)} 条组织记录")

    # 加载已有部门编码
    existing = {}
    for dept in db.query(Department).all():
        existing[dept.dept_code] = dept

    created = 0
    skipped = 0

    for row in rows:
        dept_code = str_val(row[col_map['组织编码']])
        dept_name = str_val(row[col_map['部门名称']])
        parent_code = str_val(row[col_map['上级编码']])
        status_raw = str_val(row[col_map['部门状态']])

        if not dept_code or not dept_name:
            skipped += 1
            continue

        # 去重：dept_code 已存在则跳过
        if dept_code in existing:
            skipped += 1
            continue

        # 状态转换
        status = 1 if status_raw == '1' else 0

        # 查找父部门 ID
        parent_id = None
        if parent_code and parent_code in existing:
            parent_id = existing[parent_code].id

        dept = Department(
            dept_code=dept_code,
            dept_name=dept_name,
            parent_dept_code=parent_code,
            parent_id=parent_id,
            sort_order=0,
            status=status,
        )
        db.add(dept)
        db.flush()
        existing[dept_code] = dept
        created += 1

    db.commit()
    print(f"✅ 部门导入完成: 新建 {created} 个, 跳过(已存在/无效) {skipped} 个")
    return created, skipped


def import_employees(db):
    """导入人员数据到 sys_employee"""
    if not os.path.exists(EMP_FILE):
        print(f"❌ 文件不存在: {EMP_FILE}")
        return 0, 0

    wb = load_workbook(EMP_FILE, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    print(f"\n📂 人员文件列头: {headers}")

    col_map = {
        '人员编码': 0,
        '姓名': 1,
        '所属部门编码': 2,
        '所属部门名称': 3,
        '职级名称': 4,
        '状态': 5,
    }
    for i, h in enumerate(headers):
        if h in col_map:
            col_map[h] = i

    rows = list(ws.iter_rows(min_row=2, values_only=True))
    wb.close()
    print(f"📖 读取到 {len(rows)} 条人员记录")

    # 加载已有员工工号
    existing = {}
    for emp in db.query(Employee).all():
        existing[emp.emp_no] = emp

    # 加载部门编码→ID映射
    dept_map = {}
    for dept in db.query(Department).all():
        dept_map[dept.dept_code] = dept

    created = 0
    skipped = 0

    for row in rows:
        emp_no = str_val(row[col_map['人员编码']])
        emp_name = str_val(row[col_map['姓名']])
        dept_code = str_val(row[col_map['所属部门编码']])
        dept_name = str_val(row[col_map['所属部门名称']])
        level_name = str_val(row[col_map['职级名称']])
        status_raw = str_val(row[col_map['状态']])

        if not emp_no or not emp_name:
            skipped += 1
            continue

        # 去重：emp_no 已存在则跳过
        if emp_no in existing:
            skipped += 1
            continue

        # 状态转换：正式在岗 → 1，其他 → 0
        status = 1 if status_raw and '在岗' in status_raw else 0

        # 职级判断
        level = 'normal'
        if level_name:
            if '高层' in level_name:
                level = 'high'
            elif '中层' in level_name:
                level = 'middle'

        # 查找部门 ID
        dept_id = None
        if dept_code and dept_code in dept_map:
            dept_id = dept_map[dept_code].id

        emp = Employee(
            emp_no=emp_no,
            emp_name=emp_name,
            dept_id=dept_id or 1,  # 默认部门 ID=1
            dept_code=dept_code,
            dept_name=dept_name,
            level=level,
            level_name=level_name,
            status=status,
            role='user',
        )
        db.add(emp)
        db.flush()
        existing[emp_no] = emp
        created += 1

    db.commit()
    print(f"✅ 员工导入完成: 新建 {created} 个, 跳过(已存在/无效) {skipped} 个")
    return created, skipped


def main():
    db = SessionLocal()
    try:
        print("=" * 60)
        print("  导入组织和人员数据")
        print("=" * 60)

        # 先导入部门（员工依赖部门）
        dept_created, dept_skipped = import_departments(db)

        # 部门导入后，重新加载 parent_id（处理二级依赖）
        # 先 flush 所有部门，再更新 parent_id
        all_depts = db.query(Department).all()
        dept_code_map = {d.dept_code: d for d in all_depts}
        updated_parents = 0
        for dept in all_depts:
            if dept.parent_dept_code and dept.parent_dept_code in dept_code_map:
                parent = dept_code_map[dept.parent_dept_code]
                if dept.parent_id != parent.id:
                    dept.parent_id = parent.id
                    updated_parents += 1
        if updated_parents:
            db.commit()
            print(f"🔄 更新 {updated_parents} 个部门的 parent_id")

        # 再导入员工
        emp_created, emp_skipped = import_employees(db)

        # 统计
        print("\n" + "=" * 60)
        print("📊 导入汇总:")
        print(f"   部门: 新建 {dept_created}, 跳过 {dept_skipped}")
        print(f"   员工: 新建 {emp_created}, 跳过 {emp_skipped}")
        print(f"   数据库部门总数: {db.query(Department).count()}")
        print(f"   数据库员工总数: {db.query(Employee).count()}")
        print("=" * 60)

    except Exception as e:
        db.rollback()
        print(f"❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


if __name__ == "__main__":
    main()
