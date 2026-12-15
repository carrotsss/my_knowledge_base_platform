"""
文件系统工具
============

3 类操作：
1. mkdir_safe / clean_dir: 目录基础操作
2. move_images_to_top: MinerU 图片归集到顶层
3. clean_useless_mineru_files: 清理 MinerU 临时产物（只保留业务目录 + v2 json）
4. package_chunks: 打 zip（father_chunk + fine_chunk + images + v2 json）
"""
import os
import zipfile
import shutil

from utils.logger import logger


def mkdir_safe(path: str):
    """安全创建目录，已存在不报错（等价于 mkdir -p）"""
    os.makedirs(path, exist_ok=True)


def clean_dir(dir_path: str):
    """清空临时目录的内容，但保留目录本身"""
    if not os.path.exists(dir_path):
        return
    for fname in os.listdir(dir_path):
        f_path = os.path.join(dir_path, fname)
        if os.path.isfile(f_path):
            os.remove(f_path)


def move_images_to_top(base_dir: str) -> int:
    """
    递归找所有子目录下的 images/，把里面的图片复制到顶层 images/。
    返回复制的图片数量。

    背景：MinerU 对不同文件类型把图片放在不同的 pipeline 子目录下：
        - pdf  → hybrid_auto/images/
        - docx/pptx/xlsx → office/images/
    以及 hybrid_auto/preprocessing/images/ 等多级嵌套。
    下游 element_parser._resolve_img_path 只去顶层 images/ 找，所以要先归集。
    这里不限制具体路径名（不再硬编码 hybrid_auto），只要目录名是 images 就搬，
    确保对任何文件类型都生效。
    """
    dst_img_dir = os.path.join(base_dir, "images")
    mkdir_safe(dst_img_dir)
    img_count = 0
    for root, _, files in os.walk(base_dir):
        # 跳过顶层 images 目录本身（避免搬自己造成死循环/重复复制）
        if root == dst_img_dir:
            continue
        # 任何名为 images 的子目录都搬
        if os.path.basename(root) == "images":
            for fname in files:
                src_path = os.path.join(root, fname)
                dst_path = os.path.join(dst_img_dir, fname)
                shutil.copy2(src_path, dst_path)
                img_count += 1
    return img_count


def clean_useless_mineru_files(base_dir: str):
    """
    彻底清理 MinerU 留下的冗余文件/文件夹。

    根目录最终只保留：
        - father_chunk/   (业务)
        - fine_chunk/     (业务)
        - images/         (业务)
        - *_content_list_v2.json  (业务)

    其他全删：hybrid_auto/、_convert_tmp/、原始 pdf、middle.json、旧版 json 等。
    """
    if not os.path.exists(base_dir):
        return

    # 业务目录白名单（base_dir 直接子目录级别）
    keep_dirs = {"father_chunk", "fine_chunk", "images"}

    # ===== 1. 自底向上清理子目录里的临时文件 =====
    # topdown=False 保证从最深目录开始删，避免删父目录时报「目录非空」
    for root, dirs, files in os.walk(base_dir, topdown=False):
        # 删指定名称的临时目录（hybrid_auto / _convert_tmp 在任何层级都删）
        for dname in list(dirs):
            if dname in ("hybrid_auto", "_convert_tmp"):
                shutil.rmtree(os.path.join(root, dname))
                dirs.remove(dname)   # 从 dirs 移除，避免 os.walk 后续误访问

        current_dir_name = os.path.basename(root)
        # 业务目录里的文件一律不删
        if current_dir_name in keep_dirs:
            continue

        # 非业务目录：只保留 v2 json，其他文件全删
        for fname in files:
            if fname.endswith("_content_list_v2.json"):
                continue
            os.remove(os.path.join(root, fname))

    # ===== 2. 删根目录下所有非白名单的子文件夹（如 MinerU 解压出来的多余嵌套目录） =====
    for dname in os.listdir(base_dir):
        dpath = os.path.join(base_dir, dname)
        if os.path.isdir(dpath) and dname not in keep_dirs:
            shutil.rmtree(dpath)

    # ===== 3. 删根目录下非 v2 json 的文件（原始 pdf、middle.json、临时 zip 等） =====
    for fname in os.listdir(base_dir):
        fpath = os.path.join(base_dir, fname)
        if os.path.isfile(fpath) and not fname.endswith("_content_list_v2.json"):
            os.remove(fpath)
    logger.info("冗余文件/文件夹清理完成")


def package_chunks(output_dir: str, base_dir: str, zip_name: str = "chunks_package.zip") -> str:
    """
    打包业务产物成 zip。

    zip 内结构：
        father_chunk/        (所有父块 JSON)
        fine_chunk/          (所有细粒度块 JSON + index.json)
        images/              (所有图片)
        xxx_content_list_v2.json   (MinerU 原始输出，保留作回溯)

    参数：
        output_dir: 业务目录（father_chunk/、fine_chunk/、images/ 的父目录）+ zip 输出目录
        base_dir: v2 json 所在目录（通常和 output_dir 相同）
        zip_name: 输出 zip 文件名

    返回：zip 的本地路径
    """
    zip_path = os.path.join(output_dir, zip_name)
    # 业务目录 → zip 内顶层目录的映射
    pack_target_dirs = [
        ("father_chunk", "father_chunk"),
        ("fine_chunk", "fine_chunk"),
        ("images", "images")
    ]

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # 打包 3 个业务目录（递归）
        for local_dir, arc_root in pack_target_dirs:
            dir_full = os.path.join(output_dir, local_dir)
            if not os.path.isdir(dir_full):
                continue
            for root, _, files in os.walk(dir_full):
                for f in files:
                    full_file = os.path.join(root, f)
                    # rel_path：相对于业务目录的子路径（保留 fine_chunk/index.json 这种结构）
                    rel_path = os.path.relpath(full_file, dir_full)
                    arcname = os.path.join(arc_root, rel_path)
                    zf.write(full_file, arcname)

        # v2 json 单独打到 zip 根目录（只打第一个找到的）
        for fname in os.listdir(base_dir):
            if fname.endswith("_content_list_v2.json"):
                json_full = os.path.join(base_dir, fname)
                zf.write(json_full, fname)
                break

    zip_size = os.path.getsize(zip_path)
    print(f"📦 打包完成：{zip_path}（{zip_size / 1024:.1f} KB）")
    return zip_path
