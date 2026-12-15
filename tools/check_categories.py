"""检查目录层级结构和文件分布"""
import requests, json

BASE = "https://kip.zmd.com.cn"
H = {"Authorization": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMDAwNTM2MSIsImVtcF9pZCI6MTI0OTUsInJvbGUiOiJhZG1pbiIsImV4cCI6MTc4MzE1MDc4M30.OimV-neBM8fQd4kCMUXUuzOuXFbK5sp_zjxxvf2-5dY"}

# 获取所有分类
r = requests.get(f"{BASE}/api/knowledge/categories", headers=H)
cats = r.json().get("data", [])

# 按层级分组
level1 = [c for c in cats if not c.get("parent_id")]
level2 = [c for c in cats if c.get("parent_id") and any(p["id"] == c["parent_id"] for p in level1)]
level3 = [c for c in cats if c not in level1 and c not in level2]

print(f"=== 分类统计 ===")
print(f"一级目录: {len(level1)} 个")
print(f"二级目录: {len(level2)} 个")
print(f"三级目录: {len(level3)} 个")

print(f"\n=== 一级目录及其 count ===")
for c in level1:
    print(f"  id={c['id']} name={c['category_name']} count={c.get('count', 0)}")

print(f"\n=== 二级目录及其 count（parent -> children）===")
for p in level1:
    children = [c for c in level2 if c.get("parent_id") == p["id"]]
    if children:
        print(f"\n  [{p['category_name']}] 的子目录:")
        for c in children:
            print(f"    id={c['id']} name={c['category_name']} count={c.get('count', 0)}")

print(f"\n=== 检查 258（职能部门知识库）的子目录是否有子目录 ===")
r = requests.get(f"{BASE}/api/knowledge/categories/258/children", headers=H)
data = r.json()
for child in data.get("children", []):
    # 检查每个子目录是否还有自己的子目录
    r2 = requests.get(f"{BASE}/api/knowledge/categories/{child['id']}/children", headers=H)
    sub = r2.json()
    sub_children = sub.get("children", [])
    sub_docs = sub.get("documents", [])
    print(f"  id={child['id']} {child['category_name']}: file_count={child['file_count']}, 子目录数={len(sub_children)}, 直属文件数={len(sub_docs)}")
    if sub_children:
        for sc in sub_children:
            print(f"      -> id={sc['id']} {sc['category_name']} file_count={sc['file_count']}")
