"""诊断：对比 Excel 权限列中的部门名称与 sys_department.dept_name，找出无法匹配的项"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from openpyxl import load_workbook
from database import SessionLocal
from db.models import Department

EXCEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '知识库映射-0701v3.xlsx')
SHEET_NAME = '知识中台目录树'

db = SessionLocal()

# 1. 获取数据库所有部门名称
depts = db.query(Department).filter(Department.status == 1).all()
db_names = set(d.dept_name for d in depts)
print(f"数据库中有 {len(db_names)} 个部门(status=1)\n")

# 2. 获取 Excel 权限列所有唯一值
wb = load_workbook(EXCEL_PATH, read_only=True)
ws = wb[SHEET_NAME]
headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
col_perm = headers.index('权限')

excel_perms = set()
for row in ws.iter_rows(min_row=2, values_only=True):
    perm_val = row[col_perm]
    if perm_val and str(perm_val).strip():
        excel_perms.add(str(perm_val).strip())
wb.close()

# 去掉特殊值
excel_perms.discard('中层及以上')
excel_perms.discard('隐藏这个目录')

print(f"Excel 中有 {len(excel_perms)} 个部门/权限名称\n")

# 3. 对比
matched = excel_perms & db_names
unmatched = excel_perms - db_names

print(f"=== 精确匹配成功: {len(matched)} 个 ===")
for name in sorted(matched):
    print(f"  [OK] {name}")

print(f"\n=== 精确匹配失败: {len(unmatched)} 个 ===")
for name in sorted(unmatched):
    print(f"  [FAIL] {name}")
    # 尝试模糊匹配
    candidates = [d for d in db_names if name in d or d in name]
    if candidates:
        print(f"     可能匹配: {candidates}")
    else:
        # 按字符相似度找
        similar = []
        for d in db_names:
            # 简单检查：至少有一个共同子串(长度>=2)
            common = False
            for i in range(len(name)-1):
                if name[i:i+2] in d:
                    common = True
                    break
            if common:
                similar.append(d)
        if similar:
            print(f"     相似部门: {similar[:5]}")
        else:
            print(f"     无相似部门")

# 4. 额外检查：Excel中是否有多部门合并在一个单元格的情况
print(f"\n=== 检查是否有多部门合并 ===")
for name in sorted(unmatched):
    if '、' in name or '，' in name or ',' in name:
        parts = name.replace('，', ',').replace('、', ',').split(',')
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) > 1:
            all_found = all(p in db_names for p in parts)
            if all_found:
                print(f"  [SPLIT] '{name}' -> 可拆分为: {parts}")
            else:
                missing = [p for p in parts if p not in db_names]
                print(f"  [SPLIT] '{name}' -> 拆分后仍找不到: {missing}")

db.close()
