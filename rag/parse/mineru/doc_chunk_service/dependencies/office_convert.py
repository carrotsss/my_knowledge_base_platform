"""
旧版 Office 格式转换
====================

调 LibreOffice 的 soffice 命令行，把 .doc/.ppt/.xls 转成 .docx/.pptx/.xlsx。
因为 MinerU 只认新格式。

依赖：系统要安装 libreoffice（soffice 命令在 PATH 中）。
"""
import os
import subprocess
from pathlib import Path

from config import OFFICE_CONVERT_MAP
from utils.file_tools import mkdir_safe
from utils.logger import logger


def convert_office_file(src_file_path: str, out_base_dir: str) -> str:
    """
    旧 Office 格式 → 新 Office 格式。

    参数：
        src_file_path: 源文件路径（后缀必须在 OFFICE_CONVERT_MAP 里）
        out_base_dir: 输出目录，转换结果会放到 {out_base_dir}/_convert_tmp/ 下

    返回：转换后的新文件路径

    抛 RuntimeError：soffice 没装、转换失败、产物不存在
    """
    src_path = Path(src_file_path)
    suffix = src_path.suffix.lower()
    if suffix not in OFFICE_CONVERT_MAP:
        raise RuntimeError(f"文件 {src_path.name} 无需转换，后缀 {suffix} 不在转换列表内")

    # 转换产物放到 _convert_tmp（clean_useless_mineru_files 后续会清理这个目录）
    tmp_dir = os.path.join(out_base_dir, "_convert_tmp")
    mkdir_safe(tmp_dir)
    target_suffix = OFFICE_CONVERT_MAP[suffix]
    convert_format = target_suffix.lstrip(".")   # "docx" / "pptx" / "xlsx"

    logger.info(f"开始旧版Office格式转换：{src_path.name} → {target_suffix}")

    # soffice --headless --convert-to docx xxx.doc --outdir /tmp
    cmd = [
        "soffice",
        "--headless",                 # 无界面模式
        "--convert-to", convert_format,
        str(src_path),
        "--outdir", tmp_dir
    ]
    try:
        # check=True 让非 0 返回码抛 CalledProcessError
        # capture_output=True 抓 stderr 用于错误日志
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        # soffice 命令不在 PATH → 系统没装 libreoffice
        logger.error("转换失败：未找到 soffice 命令，请安装 libreoffice")
        raise RuntimeError("未找到 soffice 命令，请安装 libreoffice")
    except subprocess.CalledProcessError as e:
        logger.error(f"转换失败，stderr:{e.stderr}")
        raise RuntimeError(f"转换失败，stderr:{e.stderr}")

    # 检查产物是否存在（同名 + 新后缀）
    new_filename = src_path.stem + target_suffix
    new_file_path = os.path.join(tmp_dir, new_filename)
    if not os.path.exists(new_file_path):
        logger.error(f"转换后文件不存在：{new_file_path}")
        raise RuntimeError(f"转换后文件不存在：{new_file_path}")
    logger.info(f"Office格式转换完成：{src_path.name} → {new_filename}")
    return new_file_path
