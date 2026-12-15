"""分析大表格元素的内容结构"""
import json, os

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'rag', 'case', 'gen', 'parsed', 'deepdoc')
d = os.path.normpath(d)

# 找单元素大文件
for fname in sorted(os.listdir(d)):
    if not fname.endswith('.json') or fname.startswith('_'):
        continue
    data = json.load(open(os.path.join(d, fname), 'r', encoding='utf-8'))
    elems = data if isinstance(data, list) else data.get('elements', [])
    if len(elems) == 1:
        e = elems[0]
        content = e.get('content', '')
        lines = content.split('\n')
        non_empty = [l for l in lines if l.strip()]
        avg_line_len = len(content) // max(len(non_empty), 1)
        max_line = max((len(l) for l in non_empty), default=0)
        print(f"\n{fname}")
        print(f"  type={e.get('type')}, total_chars={len(content)}, lines={len(non_empty)}, avg_line={avg_line_len}, max_line={max_line}")
        # 显示前3行
        for i, l in enumerate(non_empty[:3]):
            print(f"  行{i}: [{len(l)}] {l[:120]}...")
