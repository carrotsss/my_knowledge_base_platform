"""追踪 category 461 和 63 的父级链路"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ["DATABASE_URL"] = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from database import SessionLocal
from db.models import CategoryConfig, KnowledgeDocument
from sqlalchemy import func

db = SessionLocal()

def trace_parent(cat_id):
    """从当前节点向上追溯到根"""
    path = []
    while cat_id:
        c = db.query(CategoryConfig).filter(CategoryConfig.id == cat_id).first()
        if not c:
            path.append(f"  [{cat_id}] 不存在!")
            break
        path.append(f"  [{c.id}] '{c.category_name}' (level={c.level}, parent_id={c.parent_id})")
        cat_id = c.parent_id
    return path

# 1. 追踪 id=63 (创新例会材料及纪要) 的父级链路
print("=== id=63 创新例会材料及纪要 的父级链路 ===")
for line in trace_parent(63):
    print(line)

# 2. 追踪 id=461 (2026年1月) 的父级链路
print("\n=== id=461 2026年1月 的父级链路 ===")
for line in trace_parent(461):
    print(line)

# 3. 追踪 id=475 (2026年1月的另一个?) 的父级链路
print("\n=== id=475 的父级链路 ===")
for line in trace_parent(475):
    print(line)

# 4. 追踪 id=242 的父级链路
print("\n=== id=242 的父级链路 ===")
for line in trace_parent(242):
    print(line)

# 5. 查看 id=239 (月度例会材料及纪要) 的所有子目录
print("\n=== id=239 月度例会材料及纪要 的直接子目录 ===")
children = db.query(CategoryConfig).filter(
    CategoryConfig.parent_id == 239, CategoryConfig.status == 1
).order_by(CategoryConfig.id).all()
for c in children:
    sub_count = db.query(func.count(CategoryConfig.id)).filter(
        CategoryConfig.parent_id == c.id, CategoryConfig.status == 1
    ).scalar() or 0
    doc_count = db.query(func.count(KnowledgeDocument.id)).filter(
        KnowledgeDocument.category_id == c.id
    ).scalar() or 0
    print(f"  [{c.id}] '{c.category_name}' (子目录={sub_count}, 直接文件={doc_count})")

# 6. 检查是否有多个同名 "创新例会材料及纪要"
print("\n=== 所有名为 '创新例会材料及纪要' 的目录 ===")
cats = db.query(CategoryConfig).filter(
    CategoryConfig.category_name == "创新例会材料及纪要"
).all()
for c in cats:
    print(f"  [{c.id}] status={c.status}, parent_id={c.parent_id}, level={c.level}")

# 7. 检查所有名为 "2026年1月" 的目录
print("\n=== 所有名为 '2026年1月' 的目录 ===")
cats = db.query(CategoryConfig).filter(
    CategoryConfig.category_name == "2026年1月"
).all()
for c in cats:
    print(f"  [{c.id}] status={c.status}, parent_id={c.parent_id}, level={c.level}")

# 8. 检查 file_path 包含 '创新例会' 的文件的 category_id 分布
print("\n=== file_path 含 '创新例会' 的文件的 category_id 分布 ===")
from sqlalchemy import distinct
docs = db.query(KnowledgeDocument).filter(
    KnowledgeDocument.file_path.like("%创新例会%")
).all()
cat_dist = {}
for d in docs:
    cid = d.category_id
    if cid not in cat_dist:
        cat_dist[cid] = 0
    cat_dist[cid] += 1
for cid, cnt in sorted(cat_dist.items()):
    c = db.query(CategoryConfig).filter(CategoryConfig.id == cid).first()
    cname = c.category_name if c else "不存在"
    pid = c.parent_id if c else "?"
    print(f"  category_id={cid} ('{cname}', parent={pid}): {cnt} 条")

db.close()
