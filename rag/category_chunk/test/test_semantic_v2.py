"""快速测试 semantic_chunker v2 效果"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.parse.semantic_chunker import semantic_chunk

# 测试文件
fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
    "case", "gen", "text_2026年5月合规风控周例会摘要_办公室_党委办公室___pdf_4295eb4b.json")

with open(fpath, "r", encoding="utf-8") as f:
    data = json.load(f)

elements = data["elements"]
print(f"原始元素数: {len(elements)}")
print("元素类型分布:")
types = {}
for e in elements:
    t = e["type"]
    types[t] = types.get(t, 0) + 1
for t, c in sorted(types.items(), key=lambda x: -x[1]):
    print(f"  {t}: {c}")

chunks = semantic_chunk(elements, target_chars=1500, max_chars=3000, min_chunk_chars=100)
print(f"\n语义块数: {len(chunks)}")

tiny = sum(1 for c in chunks if c["char_count"] < 100)
print(f"小碎片(<100字符): {tiny} 个\n")

print("前15个块:")
for c in chunks[:15]:
    preview = c["content"][:120].replace("\n", " ")
    title = c["title"][:25] if c["title"] else "(无)"
    print(f"  [{c['index']:2d}] 字符={c['char_count']:4d}  元素={c['element_count']:2d}  标题={title}")
    print(f"       内容: {preview}...")
    print()
