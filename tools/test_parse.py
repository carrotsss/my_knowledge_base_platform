import requests

base = "http://localhost:8000"
file_path = r"D:\test.pdf"

# ── 接口1：结构化解析 ──
with open(file_path, "rb") as f:
    resp = requests.post(f"{base}/api/doc-parse/parse", files={
        "file": ("test.pdf", f, "application/pdf"),
    }, data={
        "strategy": "hi_res",
        "extract_images": "true",
    })
print("结构化解析:", resp.json())

# ── 接口2：纯文本解析 ──
with open(file_path, "rb") as f:
    resp = requests.post(f"{base}/api/doc-parse/parse/text", files={
        "file": ("test.pdf", f, "application/pdf"),
    }, data={
        "strategy": "fast",
    })
print("纯文本解析:", resp.json())

# ── 接口3：分块解析 ──
with open(file_path, "rb") as f:
    resp = requests.post(f"{base}/api/doc-parse/parse/chunks", files={
        "file": ("test.pdf", f, "application/pdf"),
    }, data={
        "strategy": "auto",
        "chunk_by": "paragraph",
        "max_chunk_chars": "1500",
    })
print("分块解析:", resp.json())

# ── 接口4：支持格式 ──
resp = requests.get(f"{base}/api/doc-parse/supported-formats")
print("支持格式:", resp.json())
