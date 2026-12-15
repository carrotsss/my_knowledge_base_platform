"""
知识中台 - MinerU 解析图片批量上传工具（CLI）
==================================
扫描 rag/category_chunk/temp 下各文档目录中的 images 文件夹，
调用 mineru_es.upload_images_to_zmdms 批量上传图片到 zmdms。

使用方式：
    python tools/upload_mineru_images.py

可选参数：
    --base-dir      指定 temp 目录路径（默认: rag/category_chunk/temp）
    --upload-url    指定上传接口地址（默认: http://172.28.6.83:9199/zmdms/file-manage/upload）
    --doc-name      只处理指定文档目录（不传则处理所有）
    --dry-run       仅列出待上传图片，不实际上传
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# 将项目根目录加入 sys.path，确保 routers 等模块可被导入
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 默认配置
BASE_DIR = Path(__file__).resolve().parent.parent / "rag" / "category_chunk" / "temp"
DEFAULT_UPLOAD_URL = "http://172.28.6.83:9199/zmdms/file-manage/upload"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".tiff", ".tif"}


def find_image_dirs(temp_dir: Path, doc_name: str = "") -> list:
    """扫描 temp 目录下所有文档的 images 子目录，返回图片文件夹路径列表。"""
    image_dirs = []

    if not temp_dir.exists():
        logger.error(f"temp 目录不存在: {temp_dir}")
        return image_dirs

    for item in sorted(temp_dir.iterdir()):
        if not item.is_dir() or item.name == "uploads":
            continue
        if doc_name and item.name != doc_name:
            continue

        images_dir = item / "images"
        if images_dir.is_dir():
            image_dirs.append(images_dir)
            logger.info(f"[扫描] 发现图片目录: {images_dir}")
        else:
            logger.info(f"[扫描] 跳过（无 images 目录）: {item}")

    return image_dirs


def collect_images(images_dir: Path) -> list:
    """收集指定 images 目录下所有图片文件（含子目录）"""
    images = []
    for root, dirs, files in os.walk(images_dir):
        for fname in sorted(files):
            ext = Path(fname).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                images.append(Path(root) / fname)
    return images


def process_all(
    temp_dir: Path,
    upload_url: str,
    doc_name: str = "",
    dry_run: bool = False,
):
    """主处理流程"""
    logger.info(f"[开始] temp 目录: {temp_dir}")
    logger.info(f"[开始] 上传接口: {upload_url}")
    if doc_name:
        logger.info(f"[开始] 仅处理文档: {doc_name}")
    if dry_run:
        logger.info("[开始] 模式: 仅列出（dry-run）")

    image_dirs = find_image_dirs(temp_dir, doc_name)
    if not image_dirs:
        logger.info("[完成] 未找到任何图片目录")
        return

    total_images = 0
    total_success = 0
    total_skip = 0
    total_fail = 0

    for images_dir in image_dirs:
        images = collect_images(images_dir)
        logger.info(f"[处理] {images_dir}: 共 {len(images)} 张图片")

        if dry_run:
            for img in images:
                total_images += 1
                logger.info(f"[待上传] {img}")
            continue

        # 调用 mineru_es 中的上传函数
        from routers.mineru_es import upload_images_to_zmdms
        result = upload_images_to_zmdms(str(images_dir.parent), upload_url)

        total_images += result["total"]
        total_success += result["success"]
        total_skip += result["skipped"]
        total_fail += result["failed"]

    logger.info(f"[完成] 总计={total_images}, 成功={total_success}, 跳过={total_skip}, 失败={total_fail}")


def main():
    parser = argparse.ArgumentParser(description="MinerU 解析图片批量上传工具")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=str(BASE_DIR),
        help=f"temp 目录路径（默认: {BASE_DIR}）",
    )
    parser.add_argument(
        "--upload-url",
        type=str,
        default=DEFAULT_UPLOAD_URL,
        help=f"上传接口地址（默认: {DEFAULT_UPLOAD_URL}）",
    )
    parser.add_argument(
        "--doc-name",
        type=str,
        default="",
        help="只处理指定文档目录名（不传则处理所有）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅列出待上传图片，不实际上传",
    )

    args = parser.parse_args()

    temp_dir = Path(args.base_dir)
    process_all(
        temp_dir=temp_dir,
        upload_url=args.upload_url,
        doc_name=args.doc_name,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
