"""
知识中台 - 批量下载数据库 knowledge_document 表中 file_url 字段的所有文件

用法（在 knowledge-base-platform 目录下执行）：
    python tools/download_db_files.py                        # 下载到默认目录 downloads/file_urls
    python tools/download_db_files.py -o D:/downloads        # 指定输出目录
    python tools/download_db_files.py -w 8                   # 8 个并发线程
    python tools/download_db_files.py --skip-existing        # 已存在的文件跳过不重复下载
    python tools/download_db_files.py --db-url "mysql+pymysql://root:pwd@host:3306/knowledge_platform?charset=utf8mb4"
"""
import argparse
import csv
import logging
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# 项目根目录加入 sys.path，便于读取 config.settings / .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("download_db_files")

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "downloads" / "file_urls"
DEFAULT_TIMEOUT = 60          # 单次请求超时（秒）
DEFAULT_RETRIES = 3           # 失败重试次数
CHUNK_SIZE = 1024 * 1024      # 流式下载分块大小 1MB


# ─── 数据库读取 ────────────────────────────────────────────────────────────────

def get_db_url(cli_db_url: str | None) -> str:
    """获取数据库连接串：命令行参数 > 环境变量 DATABASE_URL > settings 配置"""
    if cli_db_url:
        return cli_db_url
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    from config.settings import settings
    return settings.DATABASE_URL


def fetch_file_records(db_url: str):
    """查询 knowledge_document 表中所有非空 file_url 记录"""
    engine = create_engine(
        db_url,
        connect_args={"check_same_thread": False} if "sqlite" in db_url else {},
        pool_pre_ping=True,
    )
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    try:
        rows = db.execute(
            text(
                "SELECT id, title, file_name, file_url, file_path "
                "FROM knowledge_document "
                "WHERE file_url IS NOT NULL AND file_url <> ''"
            )
        ).fetchall()
        return [
            {"id": r[0], "title": r[1], "file_name": r[2], "file_url": r[3].strip(),
             "file_path": (r[4] or "").strip()}
            for r in rows
        ]
    finally:
        db.close()
        engine.dispose()


# ─── 文件名处理 ────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str:
    """去除路径中的非法字符"""
    name = name.replace("/", "_").replace("\\", "_")
    name = re.sub(r'[<>:"|?*]', "_", name).strip().strip(".")
    return name[:200] or "unnamed"


def build_local_name(row: dict) -> str:
    """根据记录生成本地保存文件名：id_file_pathfile_name
    file_path 去掉 / 直接拼接到文件名中"""
    url = row["file_url"]
    name = row.get("file_name") or ""
    if not name:
        path = unquote(urlparse(url).path)
        name = os.path.basename(path)
    name = _safe_name(name)
    # file_path 去掉 / 直接拼接
    file_path = (row.get("file_path") or "").strip().strip("/")
    if file_path:
        path_part = file_path.replace("/", "").replace("\\", "")
        path_part = _safe_name(path_part)
        if path_part:
            return f"{row['id']}_{path_part}_{name}"
    return f"{row['id']}_{name}"


# ─── 下载逻辑 ──────────────────────────────────────────────────────────────────

def download_one(row: dict, output_dir: Path, skip_existing: bool,
                 timeout: int, retries: int) -> dict:
    """下载单个文件，返回结果记录"""
    url = row["file_url"]
    result = {"id": row["id"], "title": row["title"], "file_url": url,
              "status": "", "local_path": "", "error": ""}
    try:
        filename = build_local_name(row)
        target = output_dir / filename
        # 本地路径（非 http/https）：直接复制
        if not url.lower().startswith(("http://", "https://")):
            src = Path(url)
            if not src.exists():
                raise FileNotFoundError(f"本地文件不存在: {url}")
            if skip_existing and target.exists():
                result.update(status="skipped", local_path=str(target))
                logger.info(f"[{row['id']}] 已存在，跳过: {target.name}")
                return result
            shutil.copy2(src, target)
            result.update(status="success", local_path=str(target))
            logger.info(f"[{row['id']}] 本地复制成功: {target.name}")
            return result

        if skip_existing and target.exists():
            result.update(status="skipped", local_path=str(target))
            logger.info(f"[{row['id']}] 已存在，跳过: {target.name}")
            return result

        tmp_path = target.with_suffix(target.suffix + ".part")
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                with requests.get(url, stream=True, timeout=timeout) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                f.write(chunk)
                tmp_path.replace(target)
                result.update(status="success", local_path=str(target))
                logger.info(f"[{row['id']}] 下载成功: {target.name}")
                return result
            except Exception as e:
                last_err = e
                logger.info(f"[{row['id']}] 第 {attempt}/{retries} 次下载失败: {e}")
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        raise last_err
    except Exception as e:
        result.update(status="failed", error=str(e))
        logger.info(f"[{row['id']}] 下载失败: {url} | {e}")
        return result


# ─── 主流程 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="批量下载 knowledge_document 表 file_url 字段的所有文件")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT_DIR), help="文件保存目录")
    parser.add_argument("-w", "--workers", type=int, default=4, help="并发下载线程数（默认4）")
    parser.add_argument("--skip-existing", action="store_true", help="已存在的文件跳过不重复下载")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单请求超时秒数（默认60）")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="失败重试次数（默认3）")
    parser.add_argument("--db-url", default=None, help="自定义数据库连接串（默认读 settings/.env）")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_url = get_db_url(args.db_url)
    logger.info(f"连接数据库: {db_url.split('@')[-1] if '@' in db_url else db_url}")

    rows = fetch_file_records(db_url)
    logger.info(f"共查询到 {len(rows)} 条含 file_url 的记录")
    if not rows:
        logger.info("没有需要下载的文件")
        return

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, row, output_dir, args.skip_existing,
                        args.timeout, args.retries): row
            for row in rows
        }
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 50 == 0:
                logger.info(f"进度: {i}/{len(rows)}")

    # 输出结果报告 CSV
    report_path = output_dir.parent / "download_report.csv"
    order = {r["id"]: idx for idx, r in enumerate(rows)}
    results.sort(key=lambda r: order.get(r["id"], 0))
    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "title", "file_url", "status", "local_path", "error"])
        writer.writeheader()
        writer.writerows(results)

    success = sum(1 for r in results if r["status"] == "success")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    failed = sum(1 for r in results if r["status"] == "failed")
    logger.info(f"下载完成: 成功 {success} | 跳过 {skipped} | 失败 {failed}")
    logger.info(f"报告已生成: {report_path}")


if __name__ == "__main__":
    main()
