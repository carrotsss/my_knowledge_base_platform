"""
知识中台 - MinerU 解析图片上传工具
==================================
扫描 rag/category_chunk/temp 下各文档目录中的 images 文件夹，
将图片上传到 zmdms 的 /file-manage/upload 接口，
并将返回的 link（追加 ?response-content-type=image/jpeg）保存到同名 .txt 文件中。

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

import requests

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 默认配置
BASE_DIR = Path(__file__).resolve().parent.parent / "rag" / "category_chunk" / "temp"
DEFAULT_BASE_URL = "http://172.28.106.162:8901"
DEFAULT_UPLOAD_URL = f"{DEFAULT_BASE_URL}/file-manage/upload"
DEFAULT_LOGIN_URL = f"{DEFAULT_BASE_URL}/api/auth/login"
DEFAULT_USERNAME = "10005361"
DEFAULT_PASSWORD = "10005361"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".tiff", ".tif"}


def find_image_dirs(temp_dir: Path, doc_name: str = "") -> list:
    """
    扫描 temp 目录下所有文档的 images 子目录，返回图片文件夹路径列表。

    目录结构示例：
        temp/
        ├── 文档A/
        │   ├── images/        ← 目标
        │   ├── father_chunk/
        │   └── fine_chunk/
        ── 文档B/
            └── images/        ← 目标
    """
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


def login_to_zmdms(login_url: str, username: str, password: str) -> str:
    """
    调用 /api/auth/login 接口获取认证 token。

    返回：
        token 字符串，失败返回空字符串
    """
    try:
        resp = requests.post(
            login_url,
            json={"username": username, "password": password},
            timeout=30,
        )
        if resp.status_code != 200:
            msg = f"[登录] 失败: HTTP {resp.status_code}"
            logger.error(msg)
            print(msg)
            logger.error(f"[登录] 请求URL: {login_url}")
            print(f"[登录] 请求URL: {login_url}")
            logger.error(f"[登录] 完整响应: {resp.text}")
            print(f"[登录] 完整响应: {resp.text}")
            return ""

        data = resp.json()
        token = (
            data.get("data", {}).get("token", "")
            or data.get("data", {}).get("access_token", "")
            or data.get("token", "")
            or data.get("access_token", "")
            or ""
        )
        if token:
            logger.info(f"[登录] 成功，获取 token（前20字符）: {token[:20]}...")
        else:
            msg = f"[登录] 响应中无 token 字段: {data}"
            logger.error(msg)
            print(msg)
        return token

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"[登录] 异常: {e}")
        print(f"[登录] 异常: {e}")
        logger.error(f"[登录] 完整堆栈:\n{tb}")
        print(f"[登录] 完整堆栈:\n{tb}")
        return ""


def upload_image(image_path: Path, upload_url: str, token: str = "") -> str | None:
    """
    上传单张图片到 /file-manage/upload 接口。

    返回：
        成功时返回 link 字段值，失败时返回 None
    """
    # 构建请求头（模拟 Knife4j 网关请求，避免被路由到 MinIO）
    headers = {
        "knife4j-gateway-code": "ROOT",
        "Request-Origion": "Knife4j",
        "Referer": upload_url.rsplit("/", 2)[0] + "/doc.html",
    }
    if token:
        headers["Authorization"] = token

    try:
        with open(image_path, "rb") as f:
            files = {"file": (image_path.name, f)}
            resp = requests.post(upload_url, files=files, headers=headers, timeout=120)

        if resp.status_code != 200:
            msg = f"[上传失败] {image_path.name}: HTTP {resp.status_code}"
            logger.error(msg)
            print(msg)
            logger.error(f"[上传失败] 请求URL: {upload_url}")
            print(f"[上传失败] 请求URL: {upload_url}")
            logger.error(f"[上传失败] 请求头: {headers}")
            print(f"[上传失败] 请求头: {headers}")
            logger.error(f"[上传失败] 完整响应: {resp.text}")
            print(f"[上传失败] 完整响应: {resp.text}")
            return None

        data = resp.json()
        if not data.get("success"):
            msg = f"[上传失败] {image_path.name}: {data.get('msg', '未知错误')}"
            logger.error(msg)
            print(msg)
            logger.error(f"[上传失败] 完整响应: {data}")
            print(f"[上传失败] 完整响应: {data}")
            return None

        link = data.get("data", {}).get("link", "")
        if not link:
            msg = f"[上传失败] {image_path.name}: 响应中无 link 字段"
            logger.error(msg)
            print(msg)
            logger.error(f"[上传失败] 完整响应: {data}")
            print(f"[上传失败] 完整响应: {data}")
            return None

        logger.info(f"[上传成功] {image_path.name} -> {link}")
        return link

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"[上传异常] {image_path.name}: {e}")
        print(f"[上传异常] {image_path.name}: {e}")
        logger.error(f"[上传异常] 完整堆栈:\n{tb}")
        print(f"[上传异常] 完整堆栈:\n{tb}")
        return None


def save_url_to_txt(image_path: Path, url: str):
    """
    将 URL 保存到与图片同名（改后缀为 .txt）的文件中。

    例如：image.png -> image.txt
    """
    txt_path = image_path.with_suffix(".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(url)
    logger.info(f"[保存] {txt_path.name} <- {url}")


def process_all(
        temp_dir: Path,
        upload_url: str,
        login_url: str = "",
        username: str = "",
        password: str = "",
        token: str = "",
        doc_name: str = "",
        dry_run: bool = False,
):
    """主处理流程"""
    logger.info(f"[开始] temp 目录: {temp_dir}")
    logger.info(f"[开始] 上传接口: {upload_url}")

    # 无 token 时自动登录获取
    if not token and login_url:
        token = login_to_zmdms(login_url, username, password)
        if not token:
            logger.error("[开始] 登录失败，无法获取 token，将不带 Authorization 头继续上传")

    if token:
        logger.info(f"[开始] 认证 token: {token[:20]}...")
    if doc_name:
        logger.info(f"[开始] 仅处理文档: {doc_name}")
    if dry_run:
        logger.info("[开始] 模式: 仅列出（dry-run）")

    image_dirs = find_image_dirs(temp_dir, doc_name)
    if not image_dirs:
        logger.info("[完成] 未找到任何图片目录")
        return

    total_images = 0
    success_count = 0
    skip_count = 0
    fail_count = 0

    for images_dir in image_dirs:
        images = collect_images(images_dir)
        logger.info(f"[处理] {images_dir}: 共 {len(images)} 张图片")

        for image_path in images:
            total_images += 1

            # 检查是否已有对应的 .txt 文件（跳过已处理的）
            txt_path = image_path.with_suffix(".txt")
            if txt_path.exists():
                logger.info(f"[跳过] {image_path.name}（已有 {txt_path.name}）")
                skip_count += 1
                continue

            if dry_run:
                logger.info(f"[待上传] {image_path}")
                continue

            # 上传图片
            link = upload_image(image_path, upload_url, token)
            if not link:
                fail_count += 1
                continue

            # 追加查询参数并保存
            final_url = f"{link}?response-content-type=image/jpeg"
            save_url_to_txt(image_path, final_url)
            success_count += 1

    logger.info(f"[完成] 总计={total_images}, 成功={success_count}, 跳过={skip_count}, 失败={fail_count}")


def main():
    parser = argparse.ArgumentParser(description="MinerU 解析图片上传工具")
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
        "--login-url",
        type=str,
        default=DEFAULT_LOGIN_URL,
        help=f"登录接口地址（默认: {DEFAULT_LOGIN_URL}）",
    )
    parser.add_argument(
        "--username",
        type=str,
        default=DEFAULT_USERNAME,
        help=f"登录用户名（默认: {DEFAULT_USERNAME}）",
    )
    parser.add_argument(
        "--password",
        type=str,
        default=DEFAULT_PASSWORD,
        help="登录密码",
    )
    parser.add_argument(
        "--token",
        type=str,
        default="",
        help="认证 token（不传则自动登录获取）",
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
        login_url=args.login_url,
        username=args.username,
        password=args.password,
        token=args.token,
        doc_name=args.doc_name,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
