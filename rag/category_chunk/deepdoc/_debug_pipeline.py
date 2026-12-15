"""调试PPT过度合并：追踪分块流水线各步骤"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deepdoc_semantic_chunker import (
    _merge_broken_titles, _mark_real_titles,
    _pre_group_by_boundaries, _merge_small_groups, _split_large_groups,
    _merge_undersized, DEFAULT_TARGET_CHARS, DEFAULT_MAX_CHARS,
    _is_trivial_table
)

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'rag', 'case', 'gen', 'parsed', 'deepdoc')
d = os.path.normpath(d)

# 分析目标文件
targets = ['202509】10', '订单管理', '费用报销']

for fname in sorted(os.listdir(d)):
    if not fname.endswith('.json') or fname.startswith('_'):
        continue
    match = any(t in fname for t in targets)
    if not match:
        continue
    
    data = json.load(open(os.path.join(d, fname), 'r', encoding='utf-8'))
    elements = data if isinstance(data, list) else data.get('elements', [])
    print(f"\n{'='*60}")
    print(f"文件: {fname}")
    print(f"原始元素数: {len(elements)}")
    
    # 统计类型
    type_counts = {}
    for e in elements:
        t = e.get('type', 'unknown')
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  类型分布: {type_counts}")
    
    # Step 1: merge broken titles
    elements = _merge_broken_titles(elements)
    print(f"合并断行标题后: {len(elements)}")
    
    # Step 2: mark real titles
    elements = _mark_real_titles(elements)
    title_count = sum(1 for e in elements if e.get('type') == 'title' and e.get('_is_real_title'))
    print(f"真标题数: {title_count}")
    
    # 统计强边界数
    strong_boundary_count = sum(1 for e in elements if e.get('type') in ['table'] and not _is_trivial_table(e))
    print(f"非空table数: {strong_boundary_count}")
    
    # Step 3: pre-group
    groups = _pre_group_by_boundaries(elements)
    print(f"预分组数: {len(groups)}")
    group_sizes = [sum(len(e.get('content','')) for e in g) for g in groups]
    group_elem_counts = [len(g) for g in groups]
    print(f"  组大小(chars)分布: min={min(group_sizes) if group_sizes else 0}, "
          f"max={max(group_sizes) if group_sizes else 0}, "
          f"avg={sum(group_sizes)//max(len(group_sizes),1)}")
    print(f"  组元素数分布: min={min(group_elem_counts) if group_elem_counts else 0}, "
          f"max={max(group_elem_counts) if group_elem_counts else 0}")
    # 显示前15个组
    print(f"  前15组(chars): {group_sizes[:15]}")
    print(f"  前15组(elems): {group_elem_counts[:15]}")
    
    # Step 4: merge small groups
    min_chunk_chars = int(DEFAULT_TARGET_CHARS * 0.3)
    groups = _merge_small_groups(groups, DEFAULT_TARGET_CHARS, min_chunk_chars)
    print(f"合并小组后: {len(groups)}")
    group_sizes = [sum(len(e.get('content','')) for e in g) for g in groups]
    group_elem_counts = [len(g) for g in groups]
    print(f"  组大小(chars): {group_sizes[:20]}")
    print(f"  组元素数: {group_elem_counts[:20]}")
    
    # Step 5: split large groups
    groups = _split_large_groups(groups, DEFAULT_MAX_CHARS)
    print(f"切分大组后: {len(groups)}")
    group_sizes = [sum(len(e.get('content','')) for e in g) for g in groups]
    over = sum(1 for s in group_sizes if s > DEFAULT_MAX_CHARS)
    print(f"  超限组数: {over}")
    print(f"  组大小: {group_sizes[:20]}")
    
    # Step 6: merge undersized
    groups = _merge_undersized(groups, min_chunk_chars, DEFAULT_MAX_CHARS)
    print(f"最终合并后: {len(groups)}")
    group_sizes = [sum(len(e.get('content','')) for e in g) for g in groups]
    print(f"  各组大小: {group_sizes[:20]}")
