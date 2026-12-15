"""诊断 /月度例会材料及纪要/创新例会材料及纪要/2026年1月 的文件查询问题"""
import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ["DATABASE_URL"] = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from database import SessionLocal
from db.models import CategoryConfig, KnowledgeDocument
from sqlalchemy import func


def main():
    db = SessionLocal()

    # 1. 查找路径中涉及的各级目录
    keywords = ["月度例会材料及纪要", "创新例会材料及纪要", "2026年1月"]
    print("=== 搜索相关目录 ===")
    for kw in keywords:
        cats = db.query(CategoryConfig).filter(
            CategoryConfig.category_name.like(f"%{kw}%"),
            CategoryConfig.status == 1
        ).all()
        if cats:
            for c in cats:
                print(f"  [{c.id}] '{c.category_name}' (level={c.level}, parent_id={c.parent_id})")
        else:
            print(f"  未找到包含 '{kw}' 的目录")

    # 2. 精确匹配这些目录名
    print("\n=== 精确匹配目录名 ===")
    for kw in keywords:
        cat = db.query(CategoryConfig).filter(
            CategoryConfig.category_name == kw,
            CategoryConfig.status == 1
        ).first()
        if cat:
            # 查该目录下直接挂的文件数
            direct = db.query(func.count(KnowledgeDocument.id)).filter(
                KnowledgeDocument.category_id == cat.id
            ).scalar() or 0
            # 查子目录数
            sub = db.query(func.count(CategoryConfig.id)).filter(
                CategoryConfig.parent_id == cat.id,
                CategoryConfig.status == 1
            ).scalar() or 0
            print(f"  [{cat.id}] '{cat.category_name}' parent_id={cat.parent_id} | 直接文件={direct} | 子目录={sub}")
        else:
            print(f"  '{kw}' 不存在于 category_config 中!")

    # 3. 用 file_path LIKE 搜索文件
    print("\n=== file_path 包含 '创新例会' 的文件 ===")
    docs = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_path.like("%创新例会%")
    ).all()
    print(f"  共 {len(docs)} 条")
    for d in docs[:15]:
        print(f"  [{d.id}] {d.file_name} | category_id={d.category_id} | file_path={d.file_path}")
    if len(docs) > 15:
        print(f"  ... 共 {len(docs)} 条")

    # 4. 用 file_path LIKE 搜索 '2026年1月'
    print("\n=== file_path 包含 '2026年1月' 的文件 ===")
    docs2 = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_path.like("%2026年1月%")
    ).all()
    print(f"  共 {len(docs2)} 条")
    for d in docs2[:15]:
        print(f"  [{d.id}] {d.file_name} | category_id={d.category_id} | file_path={d.file_path}")

    # 5. 检查这些文件的 category_id 对应的分类名
    if docs2:
        cat_ids = set(d.category_id for d in docs2 if d.category_id)
        print(f"\n=== 这些文件的 category_id 分布 ===")
        for cid in cat_ids:
            c = db.query(CategoryConfig).filter(CategoryConfig.id == cid).first()
            if c:
                print(f"  category_id={cid} -> '{c.category_name}' (parent_id={c.parent_id})")
            else:
                print(f"  category_id={cid} -> 不存在!")

    # 6. 递归获取所有后代ID（模拟 children 接口逻辑）
    target_cats = db.query(CategoryConfig).filter(
        CategoryConfig.category_name == "创新例会材料及纪要",
        CategoryConfig.status == 1
    ).all()
    if target_cats:
        target = target_cats[0]
        print(f"\n=== 模拟 children 接口（parent={target.id} '{target.category_name}'）===")

        def get_all_descendant_ids(cat_id):
            ids = [cat_id]
            children = db.query(CategoryConfig.id).filter(
                CategoryConfig.parent_id == cat_id,
                CategoryConfig.status == 1
            ).all()
            for (cid,) in children:
                ids.extend(get_all_descendant_ids(cid))
            return ids

        # 子目录
        child_cats = db.query(CategoryConfig).filter(
            CategoryConfig.parent_id == target.id,
            CategoryConfig.status == 1
        ).order_by(CategoryConfig.sort_order, CategoryConfig.id).all()
        print(f"  子目录数: {len(child_cats)}")
        for child in child_cats:
            descendant_ids = get_all_descendant_ids(child.id)
            file_count = db.query(func.count(KnowledgeDocument.id)).filter(
                KnowledgeDocument.category_id.in_(descendant_ids)
            ).scalar() or 0
            print(f"    [{child.id}] '{child.category_name}' | 后代ID={descendant_ids} | 文件数={file_count}")

        # 直接文件
        direct_docs = db.query(KnowledgeDocument).filter(
            KnowledgeDocument.category_id == target.id,
            KnowledgeDocument.status == "approved"
        ).all()
        print(f"  直接文件数: {len(direct_docs)}")

    db.close()


if __name__ == "__main__":
    main()
