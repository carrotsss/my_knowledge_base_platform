"""查看分块统计摘要"""
import json, os

d = os.path.dirname(os.path.abspath(__file__))
summary_path = os.path.join(d, '..', '..', '..', 'rag', 'case', 'gen', 'chunked', 'deepdoc_semantic', '_chunk_summary.json')
summary_path = os.path.normpath(summary_path)

data = json.load(open(summary_path, 'r', encoding='utf-8'))
print(f"Total files: {data['total_files']}, Failed: {data['failed_files']}, Total chunks: {data['total_chunks']}")
print(f"Max tokens limit: {data['max_tokens_limit']}")
print()

total_over = 0
total_elems = 0
total_chars = 0
total_toks = 0
for f in data['files']:
    over = f['over_limit']
    total_over += over
    total_elems += f['elements']
    total_chars += f['total_chars']
    total_toks += f['total_tokens']
    flag = f" *** OVER={over}" if over else ""
    avg_chars = f['total_chars'] // max(f['chunks'], 1)
    print(f"  {f['source_file'][:55]:55s} elems={f['elements']:4d} chunks={f['chunks']:3d} avg_chars={avg_chars:4d}{flag}")

print()
print(f"Total elements: {total_elems}")
print(f"Total chars: {total_chars}")
print(f"Total tokens: {total_toks}")
print(f"Total over-limit chunks: {total_over}")
print(f"Avg chunks per file: {data['total_chunks'] / data['total_files']:.1f}")
print(f"Avg chars per chunk: {total_chars // max(data['total_chunks'], 1)}")
