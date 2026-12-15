"""诊断 import_docs.py 分类未匹配的原因"""
import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ["DATABASE_URL"] = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import openpyxl
from database import SessionLocal
from db.models import CategoryConfig, KnowledgeDocument


def get_category_name(file_path: str) -> str:
    if not file_path:
        return ""
    path = file_path.replace("\\", "/")
    parts = [p for p in path.split("/") if p]
    if not parts:
        return ""
    last = parts[-1]
    if ".pdf" in last or ".ppt" in last or ".doc" in last or ".docx" in last or ".xlsx" in last or ".xls" in last or ".pptx" in last:
        return parts[-2] if len(parts) >= 2 else ""
    else:
        return last


def main():
    xlsx_path = r'D:\projects\zmd\知识中台-0622\知识库文件4.xlsx'
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    headers = [c.value for c in ws[1]]
    col = {name: idx for idx, name in enumerate(headers) if name}
    print(f"列映射：{col}")

    db = SessionLocal()

    # 1. 数据库中所有分类名
    all_cats = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
    cat_name_map = {cat.category_name: cat.id for cat in all_cats}
    print(f"\n=== 数据库分类名 ({len(cat_name_map)} 个) ===")
    for name in sorted(cat_name_map.keys()):
        print(f"  [{cat_name_map[name]}] {name}")

    # 2. 已有文件名
    existing_file_names = set(
        r[0] for r in db.query(KnowledgeDocument.file_name).all()
    )

    # 3. 分析 Excel 中每行的提取结果
    print(f"\n=== 分析 Excel 数据 ===")
    extracted_cats = {}   # cat_name -> count
    unmatched_cats = {}   # cat_name -> count
    sample_paths = {}     # cat_name -> sample file_path

    total_rows = 0
    for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        file_name = row[col['file_name']] if 'file_name' in col and len(row) > col['file_name'] else ""
        file_path = row[col['file_path']] if 'file_path' in col and len(row) > col['file_path'] else ""

        if not file_name or not file_path:
            continue
        if file_name in existing_file_names:
            continue

        total_rows += 1
        cat_name = get_category_name(file_path)
        if not cat_name:
            continue

        extracted_cats[cat_name] = extracted_cats.get(cat_name, 0) + 1
        if cat_name not in cat_name_map:
            unmatched_cats[cat_name] = unmatched_cats.get(cat_name, 0) + 1
            if cat_name not in sample_paths:
                sample_paths[cat_name] = file_path

    print(f"\n待导入总行数: {total_rows}")

    print(f"\n--- 从 Excel 提取到的目录名 ({len(extracted_cats)} 个) ---")
    for name in sorted(extracted_cats.keys()):
        status = "OK" if name in cat_name_map else "MISS"
        print(f"  [{status}] '{name}' ({extracted_cats[name]} 条)")

    if unmatched_cats:
        print(f"\n--- 未匹配的目录名 ({len(unmatched_cats)} 个, 共 {sum(unmatched_cats.values())} 条) ---")
        for name in sorted(unmatched_cats.keys()):
            print(f"  '{name}' ({unmatched_cats[name]} 条)")
            print(f"    示例 file_path: {sample_paths[name]}")

        # 模糊匹配建议
        print(f"\n--- 模糊匹配建议 ---")
        for name in sorted(unmatched_cats.keys()):
            suggestions = []
            for db_name in cat_name_map.keys():
                if name in db_name or db_name in name:
                    suggestions.append(db_name)
            if suggestions:
                print(f"  '{name}' -> 可能匹配: {suggestions}")
            else:
                print(f"  '{name}' -> 无相似分类")
    else:
        print("\n所有目录名都能匹配!")

    db.close()


if __name__ == "__main__":
    main()
