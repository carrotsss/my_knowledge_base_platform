"""
embed_worker_server.py - 常驻向量入库子进程服务

通过 TCP socket 接收向量入库请求，避免每次请求都重新加载模型。
模型在服务启动时加载一次，后续所有请求复用已加载的模型。

协议（JSON over TCP）：
  请求: {"command": "build", "chunked_dir": "/path/to/chunked"}\n
  响应: {"status": "ok", "total_points": "219", "elapsed_seconds": 5.2}\n

启动：
  python embed_worker_server.py [--port 9530]
"""
import json
import logging
import os
import sys
import socket
import time
import threading
import argparse

# 环境变量（必须在所有 import 之前）
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# HF_HUB_OFFLINE 不在此处设置，由 _init_backend() 根据情况动态决定

# 路径
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _RAG_DIR)
sys.path.insert(0, os.path.join(_RAG_DIR, "embed"))

# 配置 logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler(sys.stderr)
_handler.setFormatter(logging.Formatter("[embed-worker %(asctime)s] %(message)s", datefmt="%H:%M:%S"))
logger.addHandler(_handler)

# 全局模型（只加载一次）
_model = None
_model_lock = threading.Lock()

# build 串行锁：防止并发 model.encode() 导致 PyTorch GIL 争用
_build_lock = threading.Lock()

# Embedding 配置（从统一配置文件导入）
from config.service_config import (
    BGE_M3_API_URL,
    BGE_M3_MODEL,
    FALLBACK_EMB_MODEL,
)

# 向量化后端状态
_backend = None       # "bge-m3" 或 "local"
_model = None         # SentenceTransformer 实例（仅 local 后端）
_VEC_DIM = None       # 动态维度，由 _init_backend() 确定


def _resolve_local_model_path(model_name: str) -> str:
    """从 HuggingFace 本地缓存中解析模型的 snapshot 路径。"""
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_id == model_name:
                revisions = list(repo.revisions)
                if revisions:
                    snapshot = str(revisions[0].snapshot_path)
                    logger.info(f"使用本地缓存模型路径: {snapshot}")
                    return snapshot
    except Exception as e:
        logger.warning(f"解析本地模型缓存失败: {e}")
    return model_name


def _check_bge_m3_api() -> bool:
    """检测 bge-m3 API 是否可用"""
    try:
        from openai import OpenAI
        client = OpenAI(base_url=BGE_M3_API_URL, api_key="EMPTY")
        r = client.embeddings.create(model=BGE_M3_MODEL, input=["ping"])
        dim = len(r.data[0].embedding)
        logger.info(f"bge-m3 API 可用: {BGE_M3_API_URL} (维度={dim})")
        return True
    except Exception as e:
        logger.info(f"bge-m3 API 不可用 ({BGE_M3_API_URL}): {type(e).__name__}")
        return False


def _init_backend():
    """初始化向量化后端：优先 bge-m3 API，不可用时加载/下载本地模型"""
    global _backend, _model, _VEC_DIM
    if _backend is not None:
        return

    # ★ 优先尝试 bge-m3 API
    if _check_bge_m3_api():
        _backend = "bge-m3"
        _VEC_DIM = 1024
        logger.info(f"向量化后端: bge-m3 API ({BGE_M3_API_URL})")
        return

    # ★ API 不可用 → 加载/下载本地模型
    logger.info(f"回退到本地模型: {FALLBACK_EMB_MODEL}")
    local_path = _resolve_local_model_path(FALLBACK_EMB_MODEL)
    if local_path != FALLBACK_EMB_MODEL:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        logger.info(f"本地缓存命中，离线加载: {local_path}")
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        logger.info(f"本地无缓存，将联网下载模型: {FALLBACK_EMB_MODEL}")
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer(local_path)
    _VEC_DIM = _model.get_sentence_embedding_dimension()
    _backend = "local"
    logger.info(f"向量化后端: 本地模型 (维度={_VEC_DIM}, 耗时{time.time()-t0:.1f}s)")


def encode(texts, label=""):
    """使用已加载的模型生成向量（自动选择后端）"""
    _init_backend()
    if label:
        logger.info(f"  向量化 [{label}] {len(texts)} 条")

    if _backend == "bge-m3":
        from openai import OpenAI
        client = OpenAI(base_url=BGE_M3_API_URL, api_key="EMPTY")
        all_vecs = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            r = client.embeddings.create(model=BGE_M3_MODEL, input=batch)
            all_vecs.extend([d.embedding for d in r.data])
        return all_vecs
    else:
        return _model.encode(texts, show_progress_bar=False,
                             normalize_embeddings=True).tolist()


def handle_build(chunked_dir: str, collection_name: str = "") -> dict:
    """执行向量入库（复用已加载的模型）
    
    直接调用 api_semantic_qdrant.build()，传入本模块的 encode 函数，
    避免重复加载模型，同时确保 api_semantic_qdrant.py 中的 print 日志正常输出。

    Args:
        chunked_dir: 分块结果目录
        collection_name: 自定义 collection 名称，为空则使用配置默认值
    """
    try:
        from api_semantic_qdrant import build as _qdrant_build
    except ImportError as e:
        return {"status": "error", "error": f"导入 api_semantic_qdrant 失败: {e}"}

    t0 = time.time()
    try:
        _qdrant_build(append_mode=True, chunked_dir=chunked_dir, encode_fn=encode, collection_name=collection_name)
        elapsed = round(time.time() - t0, 1)
        return {"status": "ok", "elapsed_seconds": elapsed, "backend": _backend, "vec_dim": _VEC_DIM}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def handle_client(conn, addr):
    """处理单个客户端连接

    每个连接只处理一条命令（build 命令耗时较长，客户端每次新建连接）。
    ping/shutdown 等轻量命令也处理完后关闭。
    """
    logger.info(f"  连接来自: {addr}")
    buffer = ""
    try:
        while True:
            data = conn.recv(65536).decode("utf-8")
            if not data:
                break
            buffer += data
            # 按换行分割消息
            while "\n" in buffer:
                msg, buffer = buffer.split("\n", 1)
                msg = msg.strip()
                if not msg:
                    continue
                try:
                    req = json.loads(msg)
                except json.JSONDecodeError as e:
                    resp = {"status": "error", "error": f"JSON 解析失败: {e}"}
                    conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode())
                    break

                cmd = req.get("command", "")
                logger.info(f"  收到命令: {cmd}")

                if cmd == "build":
                    chunked_dir = req.get("chunked_dir", "")
                    collection_name = req.get("collection_name", "")
                    try:
                        # 串行化 build：避免并发 model.encode() 导致 GIL 争用
                        logger.info("  等待 build 锁...")
                        with _build_lock:
                            logger.info(f"  开始 build (已获得锁, collection={collection_name or '默认'})")
                            result = handle_build(chunked_dir, collection_name=collection_name)
                        logger.info(f"  build 完成: {result.get('status')}")
                    except Exception as e:
                        logger.info(f"  build 失败: {e}")
                        result = {"status": "error", "error": str(e)}
                    # build 完成后关闭连接（客户端每次新建连接）
                    resp_str = json.dumps(result, ensure_ascii=False) + "\n"
                    conn.sendall(resp_str.encode())
                    conn.close()
                    return
                elif cmd == "ping":
                    result = {"status": "ok", "message": "pong", "model_loaded": _model is not None, "backend": _backend, "vec_dim": _VEC_DIM}
                    resp_str = json.dumps(result, ensure_ascii=False) + "\n"
                    conn.sendall(resp_str.encode())
                    conn.close()
                    return
                elif cmd == "shutdown":
                    result = {"status": "ok", "message": "shutting down"}
                    conn.sendall((json.dumps(result, ensure_ascii=False) + "\n").encode())
                    conn.close()
                    logger.info("收到关闭命令，退出")
                    os._exit(0)
                else:
                    result = {"status": "error", "error": f"未知命令: {cmd}"}
                    resp_str = json.dumps(result, ensure_ascii=False) + "\n"
                    conn.sendall(resp_str.encode())
                    conn.close()
                    return
    except ConnectionResetError:
        logger.info(f"  连接断开: {addr}")
    except Exception as e:
        logger.info(f"  处理异常: {e}")
    finally:
        try:
            conn.close()
        except:
            pass


def main():
    parser = argparse.ArgumentParser(description="向量入库常驻工作器")
    parser.add_argument("--port", type=int, default=9530, help="监听端口 (默认 9530)")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    args = parser.parse_args()

    logger.info(f"启动向量入库工作器: {args.host}:{args.port}")
    logger.info(f"Python: {sys.executable}")
    logger.info(f"工作目录: {os.getcwd()}")

    # 初始化向量化后端（优先 bge-m3 API，不可用时才加载本地模型）
    logger.info("初始化向量化后端...")
    _init_backend()
    logger.info(f"服务就绪 (后端={_backend}, 维度={_VEC_DIM})，等待请求...")

    # 启动 TCP 服务
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(5)
    logger.info(f"监听中: {args.host}:{args.port}")

    try:
        while True:
            conn, addr = server.accept()
            # 每个连接一个线程（串行处理，避免模型并发冲突）
            t = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            t.start()
    except KeyboardInterrupt:
        logger.info("收到中断，退出")
    finally:
        server.close()


if __name__ == "__main__":
    main()
