"""诊断 category 1078 的文件查询问题"""
import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ["DATABASE_URL"] = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from database import SessionLocal
from db.models import CategoryConfig, KnowledgeDocument
from sqlalchemy import func


def print_tree(cat_id, indent=0, db=None):
    """递归打印目录树及文件数"""
    cat = db.query(CategoryConfig).filter(CategoryConfig.id == cat_id, CategoryConfig.status == 1).first()
    if not cat:
        return
    # 直接挂在该目录下的文件数
    direct_count = db.query(func.count(KnowledgeDocument.id)).filter(
        KnowledgeDocument.category_id == cat_id
    ).scalar() or 0
    # 子目录数
    child_count = db.query(func.count(CategoryConfig.id)).filter(
        CategoryConfig.parent_id == cat_id, CategoryConfig.status == 1
    ).scalar() or 0
    print(f"{'  ' * indent}[{cat.id}] {cat.category_name} (level={cat.level}, parent_id={cat.parent_id}, 直接文件={direct_count}, 子目录={child_count})")
    # 递归子目录
    children = db.query(CategoryConfig).filter(
        CategoryConfig.parent_id == cat_id, CategoryConfig.status == 1
    ).order_by(CategoryConfig.sort_order, CategoryConfig.id).all()
    for child in children:
        print_tree(child.id, indent + 1, db)


def main():
    db = SessionLocal()
    target_id = 1078

    # 1. 查看目标目录信息
    cat = db.query(CategoryConfig).filter(CategoryConfig.id == target_id).first()
    if not cat:
        print(f"category_id={target_id} 不存在!")
        db.close()
        return
    print(f"=== 目标目录 ===")
    print(f"  ID: {cat.id}")
    print(f"  名称: {cat.category_name}")
    print(f"  Level: {cat.level}")
    print(f"  Parent ID: {cat.parent_id}")
    print(f"  Status: {cat.status}")

    # 2. 打印完整目录树
    # 先找到最顶层祖先
    print(f"\n=== 目录树（从目标目录开始）===")
    print_tree(target_id, 0, db)

    # 3. 直接查该 category_id 下的文件
    direct_docs = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.category_id == target_id
    ).all()
    print(f"\n=== 直接挂在 category_id={target_id} 下的文件 ({len(direct_docs)} 条) ===")
    for doc in direct_docs[:10]:
        print(f"  [{doc.id}] {doc.file_name} | category_id={doc.category_id} | status={doc.status}")
    if len(direct_docs) > 10:
        print(f"  ... 共 {len(direct_docs)} 条")

    # 4. 递归获取所有后代 ID
    def get_all_descendant_ids(cat_id):
        ids = [cat_id]
        children = db.query(CategoryConfig.id).filter(
            CategoryConfig.parent_id == cat_id,
            CategoryConfig.status == 1
        ).all()
        for (cid,) in children:
            ids.extend(get_all_descendant_ids(cid))
        return ids

    descendant_ids = get_all_descendant_ids(target_id)
    print(f"\n=== 后代目录 ID ({len(descendant_ids)} 个) ===")
    print(f"  {descendant_ids}")

    # 5. 查所有后代目录下的文件总数
    total_files = db.query(func.count(KnowledgeDocument.id)).filter(
        KnowledgeDocument.category_id.in_(descendant_ids)
    ).scalar() or 0
    print(f"\n=== 所有后代目录下的文件总数: {total_files} ===")

    # 6. 按 category_id 分组看文件分布
    dist = db.query(
        KnowledgeDocument.category_id,
        func.count(KnowledgeDocument.id)
    ).filter(
        KnowledgeDocument.category_id.in_(descendant_ids)
    ).group_by(KnowledgeDocument.category_id).all()
    if dist:
        print(f"\n=== 文件分布（按 category_id 分组）===")
        for cid, cnt in dist:
            c = db.query(CategoryConfig).filter(CategoryConfig.id == cid).first()
            cname = c.category_name if c else "未知"
            print(f"  category_id={cid} ({cname}): {cnt} 条")
    else:
        print(f"\n=== 所有后代目录下没有任何文件! ===")

    # 7. 检查是否有文件通过 file_path 能匹配到该目录树
    # 获取该目录的完整路径
    def get_full_path(cat_id):
        parts = []
        while cat_id:
            c = db.query(CategoryConfig).filter(CategoryConfig.id == cat_id, CategoryConfig.status == 1).first()
            if not c:
                break
            parts.insert(0, c.category_name)
            cat_id = c.parent_id
        return "/" + "/".join(parts)

    full_path = get_full_path(target_id)
    print(f"\n=== 目录完整路径 ===")
    print(f"  {full_path}")

    # 8. 用 file_path LIKE 模糊搜索
    like_pattern = f"%{cat.category_name}%"
    like_docs = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_path.like(like_pattern)
    ).all()
    print(f"\n=== file_path 包含 '{cat.category_name}' 的文件 ({len(like_docs)} 条) ===")
    for doc in like_docs[:10]:
        print(f"  [{doc.id}] {doc.file_name} | category_id={doc.category_id} | file_path={doc.file_path}")
    if len(like_docs) > 10:
        print(f"  ... 共 {len(like_docs)} 条")

    db.close()


if __name__ == "__main__":
    main()
