"""分析 deepdoc 解析数据的元素类型和内联标题情况"""
import json, os, re
from collections import Counter

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'rag', 'case', 'gen', 'parsed', 'deepdoc')
d = os.path.normpath(d)
files = [f for f in os.listdir(d) if f.endswith('.json')]

type_counts = Counter()
title_elem_count = 0
inline_title_count = 0
trivial_table_count = 0
real_table_count = 0
patterns = [
    r'^[一二三四五六七八九十]+[、．.]',
    r'^\d+[\.、．]\s*\S',
    r'^[（\(][一二三四五六七八九十\d]+[）\)]',
    r'^第[一二三四五六七八九十\d]+[章节篇部条]',
]

for fname in files:
    data = json.load(open(os.path.join(d, fname), 'r', encoding='utf-8'))
    elems = data if isinstance(data, list) else data.get('elements', [])
    for e in elems:
        etype = e.get('type', '?')
        type_counts[etype] += 1
        if etype == 'title':
            title_elem_count += 1
        if etype == 'paragraph':
            content = e.get('content', '').strip()
            first_line = content.split('\n')[0].strip()
            for p in patterns:
                if re.match(p, first_line):
                    inline_title_count += 1
                    break
        if etype == 'table':
            content = e.get('content', '').strip()
            stripped = re.sub(r'[|\-\s\n\r]', '', content)
            if len(content) <= 20 or len(stripped) < 5:
                trivial_table_count += 1
            else:
                real_table_count += 1

print(f"=== 全部 {len(files)} 个文件分析 ===")
print(f"类型分布: {dict(type_counts.most_common())}")
print(f"title 元素数: {title_elem_count}")
print(f"paragraph 中的内联标题数: {inline_title_count}")
print(f"空 table 数: {trivial_table_count}")
print(f"有效 table 数: {real_table_count}")
