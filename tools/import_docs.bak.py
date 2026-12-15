"""
将 知识库文件.xlsx 中的内容导入 knowledge_document 表
category_id 逻辑：
  1. 取 filepath 最后一个 / 后面的字符串
  2. 如果该字符串包含 .pdf，取该字符串前面的目录（即倒数第二个 / 后面的字符串）
  3. 否则取最后一个 / 后面的字符串本身
  4. 用该字符串匹配 category_config 表中相同 category_name 的 category_id
"""
import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
# sys.path.insert(0, r'D:\projects\zmd\知识中台-0622\backend')
# os.environ["DATABASE_URL"] = "mysql+pymysql://root:Root%402026New!@localhost:3306/knowledge_platform?charset=utf8mb4"
os.environ["DATABASE_URL"] = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import openpyxl
from database import SessionLocal
from db.models import CategoryConfig, KnowledgeDocument, DocStatus, Employee


def get_category_name(file_path: str) -> str:
    """
    从 file_path 提取目录名：
    - 取最后一个 / 后面的字符串
    - 如果包含 .pdf，取前面的目录
    - 否则取最后一个 / 后面的字符串
    """
    if not file_path:
        return ""
    path = file_path.replace("\\", "/")
    parts = [p for p in path.split("/") if p]
    if not parts:
        return ""
    last = parts[-1]
    if ".pdf" in last or ".ppt" in last or ".doc" in last or ".docx" in last or ".xlsx" in last or ".xls" in last or ".pptx" in last:
        # 包含.pdf，取前面的目录
        return parts[-2] if len(parts) >= 2 else ""
    else:
        # 不包含.pdf，直接返回目录名
        return last


def main():
    xlsx_path = r'D:\projects\zmd\知识中台-0622\知识库文件5.xlsx'
    if not os.path.exists(xlsx_path):
        print(f"错误：找不到文件 {xlsx_path}")
        return

    print(f"读取文件：{xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    headers = [c.value for c in ws[1]]
    # 构建列名 -> 索引映射（跳过空列名）
    col = {name: idx for idx, name in enumerate(headers) if name}
    print(f"表头：{headers}")
    print(f"列映射：{col}")
    print(f"数据行数：{ws.max_row - 1}")

    db = SessionLocal()

    try:
        # 1. 加载已有文件名（用于去重）
        existing_file_names = set(
            r[0] for r in db.query(KnowledgeDocument.file_name).all()
        )
        print(f"已加载 {len(existing_file_names)} 个已有文档文件名")

        # 2. 加载分类映射
        all_cats = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
        cat_name_map = {cat.category_name: cat.id for cat in all_cats}
        print(f"已加载 {len(cat_name_map)} 个分类")

        # 2. 获取默认员工
        default_emp = db.query(Employee).filter(Employee.status == 1).first()
        if not default_emp:
            print("错误：数据库中没有可用员工")
            db.close()
            return
        print(f"使用默认员工：{default_emp.emp_name} (id={default_emp.id})")

        success = 0
        skip_no_path = 0
        skip_no_cat = 0
        skip_duplicate = 0
        fail = 0
        unmatched_details = []  # 无法导入的记录

        for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
            file_name = row[col['file_name']] if 'file_name' in col and len(row) > col['file_name'] else ""
            file_path = row[col['file_path']] if 'file_path' in col and len(row) > col['file_path'] else ""
            upload_type = row[col['upload_type']] if 'upload_type' in col and len(row) > col['upload_type'] else ""
            file_url = row[col['file_url']] if 'file_url' in col and len(row) > col['file_url'] else ""

            if not file_name or not file_path:
                skip_no_path += 1
                continue

            # file_name 去重：已存在则跳过
            if file_name in existing_file_names:
                skip_duplicate += 1
                continue

            # 提取目录名
            cat_name = get_category_name(file_path)
            if not cat_name:
                skip_no_path += 1
                unmatched_details.append(f"行{row_idx}：无法提取目录名, file_path={file_path}")
                continue

            # 匹配 category_id
            category_id = cat_name_map.get(cat_name)
            if category_id is None:
                skip_no_cat += 1
                unmatched_details.append(f"行{row_idx}：目录名 '{cat_name}' 在 category_config 中未找到, file_path={file_path}")
                continue

            # 构建唯一键
            file_unique_key = f"{file_path}/{file_name}"

            # 创建文档记录
            doc = KnowledgeDocument(
                title=file_name,
                category_id=category_id,
                doc_type=upload_type or "",
                file_name=file_name,
                file_path=file_path or "",
                file_unique_key=file_unique_key,
                file_url=file_url or "",
                file_size="",
                author_id=default_emp.id,
                description="",
                status=DocStatus.APPROVED,
                coins_earned=0,
                view_count=0,
                download_count=0,
            )
            db.add(doc)
            existing_file_names.add(file_name)
            success += 1

        db.commit()

        # 输出结果
        print(f"\n{'='*60}")
        print(f"导入完成！")
        print(f"  成功：{success}")
        print(f"  跳过（重复文件名）：{skip_duplicate}")
        print(f"  跳过（无路径）：{skip_no_path}")
        print(f"  跳过（分类未匹配）：{skip_no_cat}")
        print(f"  失败：{fail}")
        print(f"{'='*60}")

        # 输出无法导入的记录
        if unmatched_details:
            print(f"\n无法导入的记录共 {len(unmatched_details)} 条：")
            print("-" * 60)

            # 按目录名去重统计
            unique_cats = set()
            for detail in unmatched_details:
                print(f"  {detail}")
                # 提取目录名
                if "目录名 '" in detail:
                    start = detail.index("目录名 '") + len("目录名 '")
                    end = detail.index("'", start)
                    unique_cats.add(detail[start:end])

            if unique_cats:
                print(f"\n{'='*60}")
                print(f"无法匹配的目录名共 {len(unique_cats)} 个（去重）：")
                print("-" * 60)
                for i, name in enumerate(sorted(unique_cats), 1):
                    print(f"  {i}. {name}")

    except Exception as e:
        db.rollback()
        print(f"导入失败，已回滚：{e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


if __name__ == "__main__":
    main()
