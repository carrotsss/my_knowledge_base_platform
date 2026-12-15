"""快速诊断向量检索为什么返回 0 条"""
import sys, os
_PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, _PROJECT_ROOT)

from config.service_config import QDRANT_HOST, QDRANT_PORT, BGE_M3_API_URL, BGE_M3_MODEL

print("=" * 60)
print("向量检索诊断")
print("=" * 60)

# 1. Qdrant 连接 & collection 数据量
print("\n[1] Qdrant 连接检查...")
try:
    from qdrant_client import QdrantClient
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
    colls = client.get_collections().collections
    print(f"    找到 {len(colls)} 个 collection:")
    for c in colls:
        info = client.get_collection(c.name)
        vp = info.config.params.vectors
        dim = vp.size if hasattr(vp, 'size') else list(vp.values())[0].size
        print(f"    - {c.name}: points={info.points_count}, dim={dim}")
    client.close()
except Exception as e:
    print(f"    ❌ Qdrant 连接失败: {e}")

# 2. Embedding 后端
print("\n[2] Embedding 后端检查...")
try:
    from rag.search.vector_search_service import _init_backend, _encode, _VEC_DIM, _emb_backend
    _init_backend()
    from rag.search.vector_search_service import _VEC_DIM, _emb_backend
    print(f"    后端: {_emb_backend}, 维度: {_VEC_DIM}")

    # 测试编码
    vec = _encode(["测试文本"])
    print(f"    编码成功: 向量维度={len(vec[0])}")
except Exception as e:
    print(f"    ❌ Embedding 失败: {e}")

# 3. 直接查 Qdrant
print("\n[3] 直接向量查询测试...")
try:
    from rag.search.vector_search_service import encode_query
    from qdrant_client import QdrantClient

    query_vec = encode_query("合规风控会议")
    print(f"    查询向量维度: {len(query_vec)}")

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)

    # 尝试所有 collection
    for c in colls:
        try:
            resp = client.query_points(collection_name=c.name, query=query_vec, limit=3)
            print(f"    [{c.name}] 返回 {len(resp.points)} 条结果")
            for p in resp.points[:2]:
                txt = (p.payload or {}).get("content", "")[:80]
                print(f"      score={p.score:.4f} | {txt}")
        except Exception as e:
            print(f"    [{c.name}] ❌ 查询失败: {e}")

    client.close()
except Exception as e:
    print(f"    ❌ 查询失败: {e}")

# 4. 子进程测试 (Windows)
if sys.platform == "win32":
    print("\n[4] Windows 子进程测试...")
    import subprocess
    worker = os.path.join(_PROJECT_ROOT, "rag", "search", "api_search_worker.py")
    cmd = [sys.executable, worker, "--query", "合规风控", "--collection", "api_semantic_chunks_1024",
           "--strategy", "single", "--use-llm", "false", "--top-k", "3", "--kw-method", "jieba"]
    print(f"    命令: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                              cwd=os.path.join(_PROJECT_ROOT, "rag", "search"),
                              encoding="utf-8", errors="replace")
        print(f"    exit code: {proc.returncode}")
        if proc.stdout:
            print(f"    stdout: {proc.stdout[:500]}")
        if proc.stderr:
            print(f"    stderr: {proc.stderr[:500]}")
    except Exception as e:
        print(f"    ❌ 子进程失败: {e}")

print("\n" + "=" * 60)
print("诊断完成")
