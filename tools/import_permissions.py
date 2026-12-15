"""
从 知识库映射-0701v1.xlsx 的 Sheet2 读取"知识中台"路径和"权限"列，
将权限列中的部门名称映射为 sys_department.id，写入 category_config.permission 字段。

特殊值处理：
  - "中层及以上"  → permission 存 "middle_above"（特殊标记）
  - "隐藏这个目录" → status 设为 0（禁用）

用法：
  cd backend
  python tools/import_permissions.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from openpyxl import load_workbook
from database import SessionLocal
from db.models import CategoryConfig, Department
from sqlalchemy import text

# Excel 文件路径
EXCEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '知识库映射-0701v3.xlsx')
SHEET_NAME = '知识中台目录树'


def build_path_to_cat(db):
    """
    重建 Excel 路径 → category_config.id 的映射。
    策略：从所有 category_config 记录，利用 parent_id 关系构建 (parent_id, category_name) → id，
    然后对每条 Excel 路径逐级匹配。
    """
    # 加载所有分类
    all_cats = db.query(CategoryConfig).all()

    # 构建缓存: (parent_id, category_name) → category
    name_cache = {}
    for cat in all_cats:
        key = (cat.parent_id, cat.category_name)
        name_cache[key] = cat

    # 读取 Excel 路径
    wb = load_workbook(EXCEL_PATH, read_only=True)
    ws = wb[SHEET_NAME]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    col_knowledge = headers.index('知识中台')

    path_to_cat = {}  # path_str → CategoryConfig

    for row in ws.iter_rows(min_row=2, values_only=True):
        path_str = row[col_knowledge]
        if not path_str or not str(path_str).strip():
            continue
        path_str = str(path_str).strip()

        if path_str in path_to_cat:
            continue  # 已处理

        parts = [p.strip() for p in path_str.split('/') if p and p.strip()]
        if not parts:
            continue

        parent_id = None
        found_cat = None

        for part in parts:
            key = (parent_id, part)
            if key in name_cache:
                found_cat = name_cache[key]
                parent_id = found_cat.id
            else:
                # 找不到，停止匹配
                found_cat = None
                break

        if found_cat:
            path_to_cat[path_str] = found_cat

    wb.close()
    return path_to_cat


def build_dept_name_to_id(db):
    """构建部门名称 → ID 的映射"""
    depts = db.query(Department).filter(Department.status == 1).all()
    name_to_id = {}
    for dept in depts:
        name_to_id[dept.dept_name] = dept.id
    return name_to_id


def main():
    if not os.path.exists(EXCEL_PATH):
        print(f"错误：文件不存在: {EXCEL_PATH}")
        sys.exit(1)

    db = SessionLocal()

    try:
        # 1. 构建路径 → 分类映射
        print("正在构建路径映射...")
        path_to_cat = build_path_to_cat(db)
        print(f"  匹配到 {len(path_to_cat)} 条路径对应的分类记录")

        # 2. 构建部门名称 → ID 映射
        dept_name_to_id = build_dept_name_to_id(db)
        print(f"  数据库中有 {len(dept_name_to_id)} 个部门")

        # 3. 读取 Excel 权限列
        wb = load_workbook(EXCEL_PATH, read_only=True)
        ws = wb[SHEET_NAME]
        headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
        col_knowledge = headers.index('知识中台')
        col_perm = headers.index('权限')

        # 收集需要更新的数据
        updates = []  # (cat_id, perm_dept_names)
        hide_ids = []  # 需要隐藏的分类ID
        special_middle_above = []  # "中层及以上"标记

        for row in ws.iter_rows(min_row=2, values_only=True):
            path_str = row[col_knowledge]
            perm_val = row[col_perm]

            if not path_str or not str(path_str).strip():
                continue
            path_str = str(path_str).strip()

            if not perm_val or not str(perm_val).strip():
                continue  # 无权限设置，跳过

            perm_str = str(perm_val).strip()

            cat = path_to_cat.get(path_str)
            if not cat:
                print(f"  警告：路径 '{path_str}' 未找到对应分类，跳过")
                continue

            if perm_str == '隐藏这个目录':
                hide_ids.append(cat.id)
            elif perm_str == '中层及以上':
                special_middle_above.append(cat.id)
            else:
                # 部门名称，查找ID
                dept_id = dept_name_to_id.get(perm_str)
                if dept_id:
                    updates.append((cat.id, perm_str, dept_id))
                else:
                    print(f"  警告：部门 '{perm_str}' 在 sys_department 中未找到，路径: {path_str}")

        wb.close()

        # 4. 执行更新
        updated_count = 0
        hidden_count = 0
        middle_above_count = 0

        # 4a. 更新部门权限（同一分类可能有多个部门权限，合并为逗号分隔）
        # 按 cat_id 分组
        cat_perm_map = {}  # cat_id → set of dept_ids
        cat_perm_names = {}  # cat_id → set of dept_names (for logging)
        for cat_id, dept_name, dept_id in updates:
            if cat_id not in cat_perm_map:
                cat_perm_map[cat_id] = set()
                cat_perm_names[cat_id] = set()
            cat_perm_map[cat_id].add(str(dept_id))
            cat_perm_names[cat_id].add(dept_name)

        for cat_id, dept_ids in cat_perm_map.items():
            perm_str = ','.join(sorted(dept_ids))
            db.execute(
                text("UPDATE category_config SET permission = :perm WHERE id = :id"),
                {"perm": perm_str, "id": cat_id}
            )
            updated_count += 1
            names = cat_perm_names[cat_id]
            print(f"  [权限] ID={cat_id} → 部门IDs: {perm_str} ({', '.join(names)})")

        # 4b. 隐藏目录
        for cat_id in hide_ids:
            db.execute(
                text("UPDATE category_config SET status = 0 WHERE id = :id"),
                {"id": cat_id}
            )
            hidden_count += 1
            print(f"  [隐藏] ID={cat_id} → status=0")

        # 4c. 中层及以上
        for cat_id in special_middle_above:
            db.execute(
                text("UPDATE category_config SET permission = '0' WHERE id = :id"),
                {"id": cat_id}
            )
            middle_above_count += 1
            print(f"  [中层及以上] ID={cat_id} → permission='0'")

        db.commit()

        print(f"\n完成！")
        print(f"  更新部门权限: {updated_count} 条")
        print(f"  隐藏目录: {hidden_count} 条")
        print(f"  中层及以上: {middle_above_count} 条")

        # 5. 验证
        result = db.execute(text("""
            SELECT id, category_name, permission, status
            FROM category_config
            WHERE permission IS NOT NULL OR status = 0
            ORDER BY id
        """)).fetchall()

        print(f"\n权限/状态已修改记录 ({len(result)} 条):")
        for row in result:
            perm_display = row[2] if row[2] else '(无)'
            status_display = '启用' if row[3] == 1 else '禁用'
            print(f"  [{row[0]}] {row[1]} | permission={perm_display} | status={status_display}")

    except Exception as e:
        db.rollback()
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


if __name__ == "__main__":
    main()
