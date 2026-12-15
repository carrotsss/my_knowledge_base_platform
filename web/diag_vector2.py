"""诊断向量检索 - 写入文件"""
import sys, os
_PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, _PROJECT_ROOT)

output = []
def log(msg):
    output.append(msg)
    print(msg)

try:
    from config.service_config import QDRANT_HOST, QDRANT_PORT
    log(f"Qdrant config: {QDRANT_HOST}:{QDRANT_PORT}")

    # 1. Qdrant
    log("\n[1] Qdrant collections...")
    from qdrant_client import QdrantClient
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
    colls = client.get_collections().collections
    log(f"  total: {len(colls)}")
    for c in colls:
        info = client.get_collection(c.name)
        vp = info.config.params.vectors
        dim = vp.size if hasattr(vp, 'size') else list(vp.values())[0].size
        log(f"  - {c.name}: points={info.points_count}, dim={dim}")
    client.close()

    # 2. Embedding
    log("\n[2] Embedding backend...")
    from rag.search.vector_search_service import _init_backend
    _init_backend()
    from rag.search.vector_search_service import _VEC_DIM, _emb_backend
    log(f"  backend={_emb_backend}, dim={_VEC_DIM}")

    # 3. Encode + search
    log("\n[3] Vector search test...")
    from rag.search.vector_search_service import encode_query
    qvec = encode_query("test query")
    log(f"  query vec dim={len(qvec)}")

    client2 = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=10)
    for c in colls:
        try:
            resp = client2.query_points(collection_name=c.name, query=qvec, limit=3)
            log(f"  [{c.name}] => {len(resp.points)} results")
            for p in resp.points[:1]:
                log(f"    score={p.score:.4f}")
        except Exception as e:
            log(f"  [{c.name}] ERROR: {e}")
    client2.close()

    # 4. Full search service
    log("\n[4] Full vector_search_service.search()...")
    from rag.search.vector_search_service import search
    result = search(query="test", top_k=3, use_llm=False)
    log(f"  code={result.get('code')}, error={result.get('error','')}")
    data = result.get('data', {})
    log(f"  collection={data.get('collection','')}, total={data.get('total',0)}")

except Exception as e:
    import traceback
    log(f"\nFATAL: {e}")
    log(traceback.format_exc())

# Write to file
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_result.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(output))
