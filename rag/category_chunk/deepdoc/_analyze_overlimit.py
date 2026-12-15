"""分析超限块的根因"""
import json, os

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'rag', 'case', 'gen', 'chunked', 'deepdoc_semantic')
d = os.path.normpath(d)

MAX_TOKENS = 512

for fname in sorted(os.listdir(d)):
    if not fname.endswith('.json') or fname.startswith('_'):
        continue
    data = json.load(open(os.path.join(d, fname), 'r', encoding='utf-8'))
    chunks = data.get('chunks', [])
    over_chunks = [c for c in chunks if c.get('token_count', 0) > MAX_TOKENS]
    if over_chunks:
        print(f"\n=== {data.get('source_file', fname)} ===")
        print(f"  总块数: {len(chunks)}, 超限: {len(over_chunks)}")
        for c in over_chunks:
            content = c.get('content', '')
            # 分析内容结构
            lines = content.split('\n')
            has_newlines = len(lines) > 1
            # 检查是否包含表格标记
            has_table = '|' in content[:200]
            elem_types = c.get('element_types', [])
            print(f"  块#{c['index']}: tokens={c['token_count']}, chars={c['char_count']}, "
                  f"elems={c.get('element_count', '?')}, types={elem_types[:3]}, "
                  f"lines={len(lines)}, has_table={has_table}")
            # 显示前200字符
            preview = content[:200].replace('\n', '\\n')
            print(f"    预览: {preview}...")
