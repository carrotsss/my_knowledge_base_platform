"""
解析 知识库映射-0701v1.xlsx 的 Sheet2（知识中台目录树）中的"知识中台"列，
按 / 分割每一级目录，写入 category_config 表。

用法：
  cd backend
  python tools/import_categories_from_mapping.py
"""

import sys
import os
import re

# 确保能导入 backend 下的模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from openpyxl import load_workbook
from database import SessionLocal
from db.models import CategoryConfig
from sqlalchemy import text

# Excel 文件路径
EXCEL_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '知识库映射-0701v2.xlsx')
SHEET_NAME = '知识中台目录树'
COLUMN_NAME = '知识中台'


def sanitize_code(name: str) -> str:
    """将名称转为合法的 category_code（去特殊字符）"""
    name = name.strip()
    # 替换空格和斜杠为下划线
    name = re.sub(r'[\\/\s]+', '_', name)
    # 只保留字母、数字、中文、下划线
    name = re.sub(r'[^\w\u4e00-\u9fff]', '', name)
    return name or 'unknown'


def main():
    if not os.path.exists(EXCEL_PATH):
        print(f"错误：文件不存在: {EXCEL_PATH}")
        sys.exit(1)

    # ── 1. 读取 Excel ──────────────────────────────────────────────
    wb = load_workbook(EXCEL_PATH, read_only=True)
    
    if SHEET_NAME not in wb.sheetnames:
        print(f"错误：未找到 Sheet '{SHEET_NAME}'，当前 Sheets: {wb.sheetnames}")
        wb.close()
        sys.exit(1)
    
    ws = wb[SHEET_NAME]
    print(f"读取 Sheet: {SHEET_NAME}")

    # 获取表头
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    print(f"表头: {headers}")
    
    if COLUMN_NAME not in headers:
        print(f"错误：未找到 '{COLUMN_NAME}' 列")
        wb.close()
        sys.exit(1)

    col_idx = headers.index(COLUMN_NAME)
    print(f"找到 '{COLUMN_NAME}' 列，索引: {col_idx}")

    # 读取数据
    paths = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        val = row[col_idx]
        if val and str(val).strip():
            paths.append(str(val).strip())

    wb.close()
    print(f"读取到 {len(paths)} 条路径记录")
    for p in paths[:5]:
        print(f"   示例: {p}")
    if len(paths) > 5:
        print(f"   ... 共 {len(paths)} 条")

    # ── 2. 连接数据库 ──────────────────────────────────────────────
    db = SessionLocal()

    # 加载已有分类到缓存，加速去重
    cache = {}
    for cat in db.query(CategoryConfig).all():
        key = (cat.parent_id, cat.category_name)
        cache[key] = cat

    created_count = 0
    skipped_count = 0

    try:
        # ── 3. 逐条解析路径并创建分类 ──────────────────────────────
        for row_idx, path_str in enumerate(paths, 1):
            parts = path_str.split('/')
            parts = [p.strip() for p in parts if p and p.strip()]

            if not parts:
                skipped_count += 1
                continue

            parent_id = None
            level = 0
            path_so_far = []

            for part in parts:
                level += 1
                path_so_far.append(part)

                # 检查缓存是否已存在
                cache_key = (parent_id, part)
                if cache_key in cache:
                    existing = cache[cache_key]
                    parent_id = existing.id
                    continue

                # 生成 category_code
                code_parts = [sanitize_code(p) for p in path_so_far]
                category_code = '_'.join(code_parts)
                # 截断到50字符以内
                if len(category_code) > 50:
                    category_code = category_code[:50]

                # 确保 category_code 唯一
                base_code = category_code
                suffix = 1
                while db.query(CategoryConfig).filter(
                    CategoryConfig.category_code == category_code
                ).first():
                    category_code = f"{base_code[:47]}_{suffix}"
                    suffix += 1

                # 计算排序号
                sort_order = db.query(CategoryConfig).filter(
                    CategoryConfig.parent_id == parent_id
                ).count() + 1

                # 创建新分类
                new_cat = CategoryConfig(
                    parent_id=parent_id,
                    category_code=category_code,
                    category_name=part,
                    level=level,
                    sort_order=sort_order,
                    status=1,
                    coins_reward=0,
                )
                db.add(new_cat)
                db.flush()

                # 写入缓存
                cache[(parent_id, part)] = new_cat
                parent_id = new_cat.id
                created_count += 1
                print(f"  L{level}: {part} (ID={new_cat.id}, code={category_code}, parent_id={cache_key[0]})")

        db.commit()
        print(f"\n完成！")
        print(f"   新建分类: {created_count} 个")
        print(f"   跳过空路径: {skipped_count} 个")

        # ── 4. 验证统计 ────────────────────────────────────────────
        result = db.execute(text("""
            SELECT level, COUNT(*) as cnt
            FROM category_config
            WHERE status = 1
            GROUP BY level
            ORDER BY level
        """)).fetchall()
        print("\n各级分类统计:")
        for row in result:
            print(f"   Level {row[0]}: {row[1]} 个")

        # 显示顶级分类
        top_cats = db.execute(text("""
            SELECT id, category_name, category_code
            FROM category_config
            WHERE parent_id IS NULL AND status = 1
            ORDER BY sort_order
        """)).fetchall()
        print(f"\n顶级分类 ({len(top_cats)} 个):")
        for row in top_cats:
            print(f"   [{row[0]}] {row[1]} ({row[2]})")

    except Exception as e:
        db.rollback()
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


if __name__ == "__main__":
    main()
