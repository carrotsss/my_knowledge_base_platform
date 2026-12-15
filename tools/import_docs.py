"""
将 知识库文件.xlsx 中的内容导入 knowledge_document 表
category_id 逻辑（逐级路径匹配）：
  1. 将 file_path 按 '/' 拆分为路径段
  2. 如果最后一段含文件扩展名，去掉（只保留目录部分）
  3. 从 category_config 的根节点开始，逐级向下匹配路径段
  4. 最终定位到正确的叶子分类，避免同名目录匹配错误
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


FILE_EXTS = ('.pdf', '.ppt', '.doc', '.docx', '.xlsx', '.xls', '.pptx')


def find_category_by_path_segments(segments, children_map):
    """
    沿路径段逐级匹配 category_config 树，返回最终匹配到的 category_id。
    - segments: file_path 拆分后的目录段列表（不含文件名）
    - children_map: {parent_id: [CategoryConfig, ...]}
    - 返回 (category_id, matched_path) 或 (None, matched_path)
    """
    if not segments:
        return None, []

    # 从根节点（parent_id=None）开始匹配第一段
    current_level = children_map.get(None, [])
    matched = []
    found_id = None

    for seg in segments:
        found = None
        for cat in current_level:
            if cat.category_name == seg:
                found = cat
                break
        if not found:
            break
        found_id = found.id
        matched.append(seg)
        # 下一层搜索范围缩小到当前节点的子节点
        current_level = children_map.get(found.id, [])

    return found_id, matched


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

        # 2. 加载分类，构建 parent_id -> 子分类列表 的映射
        all_cats = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
        children_map = {}  # {parent_id: [CategoryConfig, ...]}
        for cat in all_cats:
            pid = cat.parent_id
            if pid not in children_map:
                children_map[pid] = []
            children_map[pid].append(cat)
        print(f"已加载 {len(all_cats)} 个分类（构建目录树）")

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

            # 将 file_path 拆分为目录段（去掉文件名）
            path_str = str(file_path).replace("\\", "/")
            path_segments = [p for p in path_str.split("/") if p]
            if path_segments and any(path_segments[-1].lower().endswith(ext) for ext in FILE_EXTS):
                path_segments = path_segments[:-1]  # 最后一段是文件名，去掉

            if not path_segments:
                skip_no_path += 1
                unmatched_details.append(f"行{row_idx}：无法提取目录路径, file_path={file_path}")
                continue

            # 沿路径逐级匹配 category_config 树
            category_id, matched = find_category_by_path_segments(path_segments, children_map)
            if category_id is None:
                skip_no_cat += 1
                unmatched_details.append(
                    f"行{row_idx}：路径仅匹配到 {'/'.join(matched)}，"
                    f"未匹配段: {'/'.join(path_segments[len(matched):])}, file_path={file_path}"
                )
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

            # 按未匹配段名去重统计
            unmatched_segs = set()
            for detail in unmatched_details:
                print(f"  {detail}")
                if "未匹配段: " in detail:
                    start = detail.index("未匹配段: ") + len("未匹配段: ")
                    end = detail.index(",", start)
                    unmatched_segs.add(detail[start:end])

            if unmatched_segs:
                print(f"\n{'='*60}")
                print(f"未匹配的路径段共 {len(unmatched_segs)} 个（去重）：")
                print("-" * 60)
                for i, name in enumerate(sorted(unmatched_segs), 1):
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
