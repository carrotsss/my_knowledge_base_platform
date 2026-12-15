"""临时调试脚本：检查 deepdoc 解析数据 + 分块效果"""
import json, os, sys

# 确保导入路径正确
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.normpath(os.path.join(_script_dir, '..', '..', '..'))
sys.path.insert(0, _project_root)

from rag.category_chunk.deepdoc.deepdoc_semantic_chunker import semantic_chunk_deepdoc, count_tokens

parsed_dir = os.path.join(_project_root, 'rag', 'case', 'gen', 'parsed', 'deepdoc')

# 找到目标文件
files = [f for f in os.listdir(parsed_dir) if f.endswith('.json')]
target = [f for f in files if '风险' in f and '催收' in f]
if not target:
    target = [f for f in files if '风险' in f]
print(f"目标文件: {target}")

fpath = os.path.join(parsed_dir, target[0])
data = json.load(open(fpath, 'r', encoding='utf-8'))

if isinstance(data, dict):
    elems = data.get('elements', [])
    source_name = data.get('file_name', target[0])
else:
    elems = data
    source_name = target[0]

print(f"\n=== 输入元素分析 ===")
print(f"总元素数: {len(elems)}")

# 统计各类型
from collections import Counter
type_counts = Counter(e.get('type', '?') for e in elems)
print(f"类型分布: {dict(type_counts)}")

# 显示前 30 个元素
print(f"\n--- 前 30 个元素 ---")
for i, e in enumerate(elems[:30]):
    content = e.get('content', '').strip()
    etype = e.get('type', '?')
    print(f"  {i:3d}: [{etype:12s}] len={len(content):4d} | {content[:80]}")

# 运行分块（不生成摘要和QA，加速调试）
print(f"\n=== 分块测试 ===")
chunks = semantic_chunk_deepdoc(elems, filename=source_name, summarize=False, generate_qa=False)
print(f"分块数: {len(chunks)}")
for i, c in enumerate(chunks):
    print(f"  Chunk {i}: chars={c['char_count']:4d}  tokens≈{count_tokens(c['content']):3d}  "
          f"elems={c['element_count']:2d}  title='{c['title'][:30]}'")
    # 显示内容前 100 字符
    print(f"    内容: {c['content'][:100].replace(chr(10), ' ')}")
