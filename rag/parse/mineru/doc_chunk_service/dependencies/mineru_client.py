"""
MinerU 解析服务客户端
====================

调用 MinerU HTTP 接口（POST /file_parse），把上传的文档解析成结构化 JSON + 图片。

输入：本地文件路径（pdf/docx/pptx/xlsx）
输出：content_list_v2.json 的本地路径（含元素列表）

副作用：在 output_dir 下解压 MinerU 返回的 zip，并把图片迁移到顶层 images/ 目录。
"""
import os
import zipfile
import shutil

import requests

from config import MINERU_API_URL
from utils.file_tools import move_images_to_top
from utils.logger import logger


def call_mineru_parse(pdf_path: str, output_dir: str) -> str:
    """
    调 MinerU 解析文档，返回 content_list_v2.json 的本地路径。

    参数：
        pdf_path: 待解析的文档路径（名字虽然是 pdf，实际可以是 docx/pptx/xlsx）
        output_dir: 工作目录，MinerU 返回的 zip 会解压到这里

    返回：
        content_list_v2.json 在 output_dir 根目录的最终路径

    副作用：
        - 在 output_dir 下解压 zip
        - 调 move_images_to_top 把散落的图片统一搬到 output_dir/images/
        - 把 v2 json 复制到 output_dir 根目录（如果不在）
    """
    # MinerU 接口参数：要 json、要图片、要 zip 打包；不要 md/middle_json/model_output
    form_data = {
        "return_md": "false",
        "return_middle_json": "false",
        "return_model_output": "false",
        "return_content_list": "true",
        "return_images": "true",
        "response_format_zip": "true",
        "return_original_file": "false"
    }

    # 临时 zip 路径，解压完就删
    temp_zip = os.path.join(output_dir, ".tmp_parse.zip")
    logger.info(f"开始调用MinerU解析：{os.path.basename(pdf_path)}")

    # POST 文件 + form 参数，超时 300 秒（MinerU 解析大文档可能较慢）
    with open(pdf_path, "rb") as f:
        resp = requests.post(MINERU_API_URL, files={"files": f}, data=form_data, timeout=300)

    if resp.status_code != 200:
        logger.error(f"MinerU解析失败 code:{resp.status_code}, msg:{resp.text}")
        raise RuntimeError(f"MinerU解析失败 code:{resp.status_code}, msg:{resp.text}")

    # 把响应内容（zip）写到本地并解压
    with open(temp_zip, "wb") as f:
        f.write(resp.content)
    with zipfile.ZipFile(temp_zip, "r") as zip_ref:
        zip_ref.extractall(output_dir)
    os.remove(temp_zip)

    # 递归找 v2 json（MinerU 可能解压到子目录）
    content_list_path = None
    for root, _, files in os.walk(output_dir):
        for fname in files:
            if fname.endswith("_content_list_v2.json"):
                content_list_path = os.path.join(root, fname)
                break
        if content_list_path:
            break
    if not content_list_path:
        logger.error("未找到 *_content_list_v2.json")
        raise RuntimeError("未找到 *_content_list_v2.json")

    # 图片迁移到顶层 images/（MinerU 输出散落在 hybrid_auto/images/）
    img_count = move_images_to_top(output_dir)

    # v2 json 同步到根目录（element_parser 用 base_dir 找图片，统一在根目录方便）
    v2_filename = os.path.basename(content_list_path)
    target_v2_path = os.path.join(output_dir, v2_filename)
    if os.path.abspath(content_list_path) != os.path.abspath(target_v2_path):
        shutil.copy2(content_list_path, target_v2_path)

    logger.info(f"MinerU解析完成：迁移图片={img_count}张，v2文件已就绪：{v2_filename}")
    return target_v2_path
