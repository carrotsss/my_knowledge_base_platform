"""诊断 children 接口权限判断逻辑"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from database import SessionLocal
from db.models import Employee, CategoryConfig

db = SessionLocal()

# === 测试参数 ===
TEST_EMP_NO = "10001"
TEST_PARENT_ID = 171

print(f"=== 测试参数 ===")
print(f"emp_no: {TEST_EMP_NO}")
print(f"parent_id: {TEST_PARENT_ID}")

# Step 1: 查找员工
emp = db.query(Employee).filter(Employee.emp_no == TEST_EMP_NO).first()
if not emp:
    print(f"\n[ERROR] 找不到员工 emp_no={TEST_EMP_NO}")
    # 列出所有员工
    emps = db.query(Employee).limit(5).all()
    print("可用的员工:")
    for e in emps:
        print(f"  emp_no={e.emp_no}, dept_id={e.dept_id}, dept_name={e.dept_name}, level_name={e.level_name}")
    db.close()
    sys.exit(1)

print(f"\n=== 员工信息 ===")
print(f"  id: {emp.id}")
print(f"  emp_no: {emp.emp_no}")
print(f"  dept_id: {emp.dept_id}")
print(f"  dept_name: {emp.dept_name}")
print(f"  level_name: {emp.level_name}")

user_dept_id = emp.dept_id
user_level_name = emp.level_name or ""

# Step 2: 查看父目录
parent_cat = db.query(CategoryConfig).filter(
    CategoryConfig.id == TEST_PARENT_ID,
    CategoryConfig.status == 1
).first()
if not parent_cat:
    print(f"\n[ERROR] 找不到目录 id={TEST_PARENT_ID}")
    db.close()
    sys.exit(1)

print(f"\n=== 父目录 ===")
print(f"  id: {parent_cat.id}")
print(f"  name: {parent_cat.category_name}")
print(f"  permission: {repr(parent_cat.permission)}")

# Step 3: check_can_view 逻辑
def check_can_view(cat) -> bool:
    if user_dept_id is None:
        return cat.permission is None
    perm = cat.permission
    if perm is None:
        return True
    if perm == '0':
        return user_level_name.startswith("高层") or user_level_name.startswith("中层")
    allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
    return user_dept_id in allowed_ids

parent_can_view = check_can_view(parent_cat)
print(f"\n=== 父目录权限 ===")
print(f"  can_view: {parent_can_view}")

# Step 4: 查看子目录
children = db.query(CategoryConfig).filter(
    CategoryConfig.parent_id == TEST_PARENT_ID,
    CategoryConfig.status == 1
).order_by(CategoryConfig.sort_order, CategoryConfig.id).all()

print(f"\n=== 子目录 (共 {len(children)} 个) ===")
for child in children:
    if not parent_can_view:
        child_can_view = False
    else:
        child_can_view = check_can_view(child)
    print(f"  [{child.id}] {child.category_name}: permission={repr(child.permission)}, can_view={child_can_view}")

db.close()
print("\n=== 诊断完成 ===")
