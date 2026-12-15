"""
mineru_api_chunker.py - 调用 doc_chunk_service (7003) 接口进行文档解析分块

功能：
    将本地文件上传到 http://127.0.0.1:7003/parse_and_chunk 接口，
    接收返回的 zip 压缩包（含 father_chunk/ + fine_chunk/ + images/），
    解压保存到输出目录。

依赖：
    - doc_chunk_service 服务已在 7003 端口运行
    - MinerU 解析服务已在 8000 端口运行

用法：
    # 处理单个文件
    python mineru_api_chunker.py --file "D:/path/to/document.pdf"

    # 批量处理目录下所有文件
    python mineru_api_chunker.py --dir "D:/path/to/docs"

    # 指定输出目录
    python mineru_api_chunker.py --dir "D:/path/to/docs" --output "D:/path/to/output"

    # 强制覆盖已处理文件
    python mineru_api_chunker.py --dir "D:/path/to/docs" --force
"""

import argparse
import json
import logging
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

# ===================== 【路径配置】 =====================
_RAG_DIR = Path(__file__).resolve().parent.parent.parent  # rag/

# 输入目录：待处理的原始文档
DEFAULT_INPUT_DIR = str(_RAG_DIR / "case" / "file" / "all")

# 输出目录：分块结果保存位置
DEFAULT_OUTPUT_DIR = str(_RAG_DIR / "case" / "gen" / "chunked" / "mineru")

# doc_chunk_service 接口地址
API_BASE_URL = "http://10.20.2.11:7003"
PARSE_AND_CHUNK_URL = f"{API_BASE_URL}/parse_and_chunk"
HEALTH_URL = f"{API_BASE_URL}/health"

# 支持的文件格式
ALLOWED_SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx", ".doc", ".ppt", ".xls"}

# 请求超时（秒）：大文档解析可能较慢
REQUEST_TIMEOUT = 600

# ===================== 【日志配置】 =====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def check_service_health() -> bool:
    """检查 doc_chunk_service 服务是否可用"""
    try:
        resp = requests.get(HEALTH_URL, timeout=10)
        if resp.status_code == 200:
            info = resp.json()
            logger.info(f"服务状态：{info.get('status', 'unknown')}")
            logger.info(f"  - Tokenizer 可用：{info.get('tokenizer_available', False)}")
            logger.info(f"  - LLM 客户端可用：{info.get('llm_client_available', False)}")
            logger.info(f"  - MinerU API：{info.get('mineru_api', 'unknown')}")
            return True
        else:
            logger.error(f"服务响应异常，状态码：{resp.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        logger.error(f"无法连接到 doc_chunk_service ({API_BASE_URL})，请确认服务已启动：")
        logger.error("  python D:\\projects\\zmd\\knowledge-base-platform\\rag\\parse\\mineru\\doc_chunk_service\\main.py")
        return False
    except Exception as e:
        logger.error(f"服务健康检查失败：{e}")
        return False


def call_parse_and_chunk(file_path: str, output_dir: str) -> dict:
    """
    调用 /parse_and_chunk 接口，上传文件并保存返回的 zip

    参数：
        file_path: 待处理文件路径
        output_dir: 输出目录（zip 解压到此）

    返回：
        dict，含 father_chunk 数、fine_chunk 数、zip 大小等统计信息
    """
    filename = os.path.basename(file_path)
    stem = Path(filename).stem

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"开始处理：{filename}")
    logger.info(f"  输入文件：{file_path}")
    logger.info(f"  输出目录：{output_dir}")

    # 上传文件并接收 zip 响应
    start_time = time.time()
    logger.info(f"  请求接口：{PARSE_AND_CHUNK_URL}")
    logger.info(f"  请求参数：filename={filename}, output_dir={output_dir}, timeout={REQUEST_TIMEOUT}s")

    with open(file_path, "rb") as f:
        files = {"file": (filename, f)}
        data = {"output_dir": output_dir}
        resp = requests.post(
            PARSE_AND_CHUNK_URL,
            files=files,
            data=data,
            timeout=REQUEST_TIMEOUT,
        )

    elapsed = time.time() - start_time
    logger.info(f"  响应状态码：{resp.status_code}, 响应大小：{len(resp.content) / 1024:.2f} KB")

    if resp.status_code != 200:
        logger.error(f"接口返回错误：{resp.status_code}")
        logger.error(f"  响应内容：{resp.text[:500]}")
        raise RuntimeError(f"接口错误 {resp.status_code}: {resp.text[:200]}")

    # 从响应头获取统计信息
    father_chunks = int(resp.headers.get("X-Father-Chunks", 0))
    fine_chunks = int(resp.headers.get("X-Fine-Chunks", 0))
    zip_size_kb = float(resp.headers.get("X-Zip-Size-KB", 0))

    # 保存 zip 文件到临时位置
    zip_filename = f"{stem}_chunks.zip"
    temp_zip = os.path.join(output_dir, zip_filename)
    with open(temp_zip, "wb") as f:
        f.write(resp.content)

    # 解压 zip 到输出目录
    with zipfile.ZipFile(temp_zip, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    # 删除临时 zip
    os.remove(temp_zip)

    stats = {
        "filename": filename,
        "output_dir": output_dir,
        "father_chunks": father_chunks,
        "fine_chunks": fine_chunks,
        "zip_size_kb": zip_size_kb,
        "elapsed_seconds": round(elapsed, 2),
    }

    logger.info(f"处理完成：{filename}")
    logger.info(f"  - 父块数：{father_chunks}")
    logger.info(f"  - 细粒度块数：{fine_chunks}")
    logger.info(f"  - 压缩包大小：{zip_size_kb:.2f} KB")
    logger.info(f"  - 耗时：{elapsed:.2f} 秒")
    logger.info(f"  - 输出目录：{output_dir}")

    return stats


def process_single_file(file_path: str, output_base: str, force: bool = False) -> dict:
    """
    处理单个文件，检查是否已处理（增量执行）

    参数：
        file_path: 文件路径
        output_base: 输出根目录
        force: 是否强制重新处理

    返回：
        统计信息 dict，若跳过则返回 None
    """
    filename = os.path.basename(file_path)
    stem = Path(filename).stem
    output_dir = os.path.join(output_base, stem)

    # 检查是否已处理（存在 fine_chunk/index.json 则认为已完成）
    index_path = os.path.join(output_dir, "fine_chunk", "index.json")
    if not force and os.path.exists(index_path):
        logger.info(f"跳过已处理文件：{filename}（使用 --force 强制重新处理）")
        return None

    try:
        return call_parse_and_chunk(file_path, output_dir)
    except Exception as e:
        logger.error(f"处理失败：{filename} - {e}")
        return {"filename": filename, "error": str(e)}


def process_directory(input_dir: str, output_base: str, force: bool = False) -> list:
    """
    批量处理目录下所有支持格式的文件

    参数：
        input_dir: 输入目录
        output_base: 输出根目录
        force: 是否强制重新处理

    返回：
        统计信息列表
    """
    if not os.path.isdir(input_dir):
        logger.error(f"输入目录不存在：{input_dir}")
        return []

    # 收集所有待处理文件
    files = []
    for fname in sorted(os.listdir(input_dir)):
        fpath = os.path.join(input_dir, fname)
        if not os.path.isfile(fpath):
            continue
        suffix = Path(fname).suffix.lower()
        if suffix in ALLOWED_SUFFIXES:
            files.append(fpath)
        else:
            logger.warning(f"跳过不支持的格式：{fname}")

    if not files:
        logger.warning(f"输入目录无支持的文件：{input_dir}")
        logger.warning(f"支持的格式：{', '.join(sorted(ALLOWED_SUFFIXES))}")
        return []

    logger.info(f"找到 {len(files)} 个待处理文件")
    logger.info(f"输入目录：{input_dir}")
    logger.info(f"输出目录：{output_base}")
    logger.info("=" * 60)

    results = []
    success_count = 0
    skip_count = 0
    fail_count = 0

    for idx, fpath in enumerate(files, 1):
        filename = os.path.basename(fpath)
        logger.info(f"\n[{idx}/{len(files)}] 处理文件：{filename}")
        logger.info("-" * 40)

        result = process_single_file(fpath, output_base, force)
        if result is None:
            skip_count += 1
        elif "error" in result:
            fail_count += 1
            results.append(result)
        else:
            success_count += 1
            results.append(result)

    # 汇总统计
    logger.info("\n" + "=" * 60)
    logger.info("批量处理完成汇总：")
    logger.info(f"  - 总文件数：{len(files)}")
    logger.info(f"  - 成功：{success_count}")
    logger.info(f"  - 跳过（已处理）：{skip_count}")
    logger.info(f"  - 失败：{fail_count}")

    if results:
        logger.info("\n处理结果明细：")
        for r in results:
            if "error" in r:
                logger.error(f"  ✗ {r['filename']}: {r['error']}")
            else:
                logger.info(
                    f"  ✓ {r['filename']}: "
                    f"父块={r['father_chunks']}, "
                    f"细粒度块={r['fine_chunks']}, "
                    f"耗时={r['elapsed_seconds']}s"
                )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="调用 doc_chunk_service (7003) 接口进行文档解析分块",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 处理单个文件
  python mineru_api_chunker.py --file "D:/path/to/document.pdf"

  # 批量处理目录
  python mineru_api_chunker.py --dir "D:/path/to/docs"

  # 强制重新处理所有文件
  python mineru_api_chunker.py --dir "D:/path/to/docs" --force
        """,
    )

    parser.add_argument(
        "--file", "-f",
        type=str,
        help="单个文件路径（与 --dir 二选一）",
    )
    parser.add_argument(
        "--dir", "-d",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help=f"输入目录路径（默认：{DEFAULT_INPUT_DIR}）",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"输出目录路径（默认：{DEFAULT_OUTPUT_DIR}）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新处理已存在的文件（默认跳过）",
    )

    args = parser.parse_args()

    # 打印配置
    logger.info("=" * 60)
    logger.info("MinerU API 分块客户端")
    logger.info("=" * 60)
    logger.info(f"API 地址：{API_BASE_URL}")
    logger.info(f"输入目录：{args.dir if not args.file else args.file}")
    logger.info(f"输出目录：{args.output}")
    logger.info(f"强制模式：{'是' if args.force else '否'}")
    logger.info("=" * 60)

    # 检查服务状态
    if not check_service_health():
        logger.error("服务不可用，退出")
        sys.exit(1)

    logger.info("")

    # 处理文件
    if args.file:
        # 单文件模式
        if not os.path.isfile(args.file):
            logger.error(f"文件不存在：{args.file}")
            sys.exit(1)
        stem = Path(args.file).stem
        output_dir = os.path.join(args.output, stem)
        result = call_parse_and_chunk(args.file, output_dir)
        logger.info(f"\n处理结果：父块={result['father_chunks']}, 细粒度块={result['fine_chunks']}")
    else:
        # 批量模式
        process_directory(args.dir, args.output, args.force)


if __name__ == "__main__":
    main()
