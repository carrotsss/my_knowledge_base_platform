"""
批量导入脚本：将 rag/case/file/all 目录下的所有文件
通过 /api/doc-upload/upload_batch 接口导入到 向量库(Qdrant) + ES + 知识图谱

使用方式：
    python batch_import_all.py
    python batch_import_all.py --batch-size 5 --dry-run
    python batch_import_all.py --start-from 100  # 从第100个文件开始（断点续传）
    python batch_import_all.py --graph-only      # 仅导入知识图谱，不导入 Qdrant 和 ES
"""

import os
import sys
import time
import json
import glob
import argparse
import requests
from pathlib import Path
from datetime import datetime

# 项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── 配置 ─────────────────────────────────────────────────────────────────────
# 服务地址
BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
BATCH_API_URL = f"{BASE_URL}/api/doc-upload/upload_batch"

# 文件目录
FILE_DIR = Path(__file__).parent / "rag" / "case" / "file" / "all"

# 默认每批文件数量（避免单次请求过大/超时）
DEFAULT_BATCH_SIZE = 10

# 请求超时（秒）—— 大批量处理需要较长超时
REQUEST_TIMEOUT = 600  # 10分钟

# ─── 存储目标库名 ─────────────────────────────────────────────────────────────
# 普通文件
QDRANT_COLLECTION_NAME = "all_semantic_chunks_4"          # Qdrant 向量库 collection（实际会拼接维度后缀 → _1024）
ES_FATHER_INDEX = "all_father_chunk_hybrid_4"             # ES 父块索引
ES_FINE_INDEX = "all_fine_chunk_hybrid_4"                 # ES 子块索引
GRAPH_WORKSPACE = "policies_all_4"                        # 知识图谱工作区

# 法律法规文件（文件名第二段前缀包含"法律法规"）
LAW_QDRANT_COLLECTION_NAME = "all_semantic_chunks_law"
LAW_ES_FATHER_INDEX = "all_father_chunk_hybrid_law"
LAW_ES_FINE_INDEX = "all_fine_chunk_hybrid_law"
LAW_GRAPH_WORKSPACE = "policies_all_law"

# 支持的上传文件格式（与 doc_upload.py 保持一致）
SUPPORTED_SUFFIXES = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".txt", ".csv", ".md", ".html", ".htm", ".json",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff",
    ".zip", ".rar", ".7z",
}


def get_all_files(directory: Path) -> list:
    """获取目录下所有支持的文件，按文件名排序"""
    files = []
    for f in sorted(directory.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(f)
    return files


def extract_file_id(filename: str) -> str:
    """从文件名前缀提取 file_id，格式为 `{file_id}_{file_path}_{原始文件名}`
    
    例如：`42_docsfinance2024_合规风控会议制度.pdf` → `42`
    """
    stem = Path(filename).stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    return ""


def extract_file_directory(filename: str) -> str:
    """从文件名中提取第二段（下划线分割）作为目录名
    
    文件名格式：`{id}_{file_path}_{原始文件名}`
    例如：`42_docsfinance2024_合规风控会议制度.pdf` → `docsfinance2024`
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return parts[1]  # 第二段作为目录
    return ""


def is_law_file(filename: str) -> bool:
    """判断是否为法律法规文件：文件名第二段前缀包含"法律法规"
    
    例如：`101_法律法规_中华人民共和国公司法.pdf` → True
          `42_docsfinance2024_合规风控会议制度.pdf` → False
    """
    directory = extract_file_directory(filename)
    return "法律法规" in directory


def upload_batch(file_paths: list, batch_index: int, total_batches: int, is_law: bool = False,
                 graph_only: bool = False) -> dict:
    """
    调用批量上传接口，上传一批文件

    Args:
        file_paths: 文件路径列表
        batch_index: 当前批次索引
        total_batches: 总批次数
        is_law: 是否为法律法规文件（使用 law 后缀的库）
        graph_only: 是否仅导入知识图谱（不导入 Qdrant 和 ES）

    Returns:
        API 响应 dict
    """
    # 根据文件类型选择目标库
    if is_law:
        qdrant_name = LAW_QDRANT_COLLECTION_NAME
        es_father_name = LAW_ES_FATHER_INDEX
        es_fine_name = LAW_ES_FINE_INDEX
        graph_ws = LAW_GRAPH_WORKSPACE
    else:
        qdrant_name = QDRANT_COLLECTION_NAME
        es_father_name = ES_FATHER_INDEX
        es_fine_name = ES_FINE_INDEX
        graph_ws = GRAPH_WORKSPACE

    filenames = [p.name for p in file_paths]
    file_type = "法律法规" if is_law else "普通"
    target_desc = "仅知识图谱" if graph_only else f"Qdrant({qdrant_name}) ES({es_father_name}/{es_fine_name}) Graph({graph_ws})"
    print(f"\n{'='*60}")
    print(f"[批次 {batch_index}/{total_batches}] 上传 {len(file_paths)} 个{file_type}文件")
    print(f"  文件: {filenames[:3]}{'...' if len(filenames) > 3 else ''}")
    print(f"  目标库: {target_desc}")
    print(f"  时间: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}")

    # 构建 multipart/form-data 请求
    # 注意：files 参数需要是 list of tuples，每个 tuple 是 (field_name, (filename, file_obj, content_type))
    files_data = []
    for fp in file_paths:
        try:
            f = open(fp, "rb")
            # 去掉前两段下划线前缀（{id}_{dir}_{原始文件名}），只保留原始文件名
            parts = fp.name.split("_", 2)
            save_name = parts[2] if len(parts) >= 3 else fp.name
            files_data.append(("files", (save_name, f, "application/octet-stream")))
        except Exception as e:
            print(f"  [错误] 无法打开文件 {fp.name}: {e}")

    if not files_data:
        print("  [跳过] 本批次无有效文件")
        return {"status": "skipped", "message": "无有效文件"}

    # 从文件名前缀提取 file_id 列表
    file_id_list = [extract_file_id(p.name) for p in file_paths]
    extracted_count = sum(1 for fid in file_id_list if fid)
    if extracted_count:
        print(f"  提取 file_id: {extracted_count}/{len(file_paths)} 个")

    # 从文件名第二段提取 file_directory 列表
    file_directory_list = [extract_file_directory(p.name) for p in file_paths]
    dir_count = sum(1 for d in file_directory_list if d)
    if dir_count:
        print(f"  提取 file_directory: {dir_count}/{len(file_paths)} 个")

    # 表单参数：根据 graph_only 决定导入目标
    if graph_only:
        # 仅导入知识图谱，不导入 Qdrant 和 ES
        form_data = {
            "target": "graph",                              # 仅知识图谱（deepdoc 解析 + 图谱索引，不写入 Qdrant/ES）
            "auto_chunk": "true",                          # 自动切块
            "enable_graph_rag": "true",                    # 启用知识图谱
            "graph_workspace": graph_ws,                    # 知识图谱工作区
            "import_father": "false",                       # 不导入父块到 ES
            "import_fine": "false",                         # 不导入子块到 ES
            "rebuild_es": "false",                          # 不重建 ES 索引
            "file_ids": json.dumps(file_id_list),           # 传递 file_id 列表
            "file_directory": json.dumps(file_directory_list),  # 传递 file_directory 列表
        }
    else:
        form_data = {
            "target": "both",                              # 同时导入向量库(Qdrant) + ES
            "auto_chunk": "true",                          # 自动切块
            "enable_graph_rag": "true",                    # 启用知识图谱
            "graph_workspace": graph_ws,                    # 知识图谱工作区
            "import_father": "true",                        # 导入父块到 ES
            "import_fine": "true",                          # 导入子块到 ES
            "rebuild_es": "false",                          # 不重建 ES 索引
            "file_ids": json.dumps(file_id_list),           # 传递 file_id 列表
            "file_directory": json.dumps(file_directory_list),  # 传递 file_directory 列表（每个文件独立目录）
            "collection_name": qdrant_name,                 # Qdrant collection
            "es_father_index": es_father_name,              # ES 父块索引
            "es_fine_index": es_fine_name,                  # ES 子块索引
        }

    try:
        resp = requests.post(
            BATCH_API_URL,
            files=files_data,
            data=form_data,
            timeout=REQUEST_TIMEOUT,
        )
        result = resp.json()
        return result
    except requests.exceptions.Timeout:
        return {"status": "error", "message": f"请求超时（>{REQUEST_TIMEOUT}s）"}
    except requests.exceptions.ConnectionError:
        return {"status": "error", "message": f"无法连接到服务 {BASE_URL}，请确认服务已启动"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
    finally:
        # 关闭所有文件
        for _, (_, fobj, _) in files_data:
            try:
                fobj.close()
            except Exception:
                pass


def _accumulate_result(result: dict, file_paths: list, success_count: int, failed_count: int,
                       skipped_count: int, failed_files: list):
    """处理单批上传结果，累加计数器"""
    if result.get("code") == 200:
        data = result.get("data", {})
        batch_success = data.get("success", 0)
        batch_failed = data.get("failed", 0)
        success_count += batch_success
        failed_count += batch_failed
        print(f"  [结果] 成功={batch_success}, 失败={batch_failed}")

        if batch_failed > 0:
            for r in data.get("results", []):
                if r.get("status") == "error":
                    failed_files.append(r.get("filename", "unknown"))
                    print(f"    [失败] {r.get('filename')}: {r.get('error', '未知错误')}")
    elif result.get("status") == "skipped":
        skipped_count += len(file_paths)
        print(f"  [跳过] {len(file_paths)} 个文件")
    else:
        failed_count += len(file_paths)
        print(f"  [错误] {result.get('message', '未知错误')}")
        failed_files.extend([f.name for f in file_paths])
    return success_count, failed_count, skipped_count


def main():
    parser = argparse.ArgumentParser(description="批量导入文件到知识库（向量库 + ES + 知识图谱）")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"每批上传文件数量（默认 {DEFAULT_BATCH_SIZE}）")
    parser.add_argument("--start-from", type=int, default=0,
                        help="从第 N 个文件开始（断点续传，0-based）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅列出文件信息，不实际上传")
    parser.add_argument("--file-dir", type=str, default=None,
                        help="自定义文件目录路径")
    parser.add_argument("--graph-only", action="store_true",
                        help="仅导入知识图谱，不导入 Qdrant 向量库和 ES")
    parser.add_argument("--skip-law", action="store_true",
                        help="跳过法律法规文件，只导入普通文件（可与 --graph-only 组合使用）")
    args = parser.parse_args()

    file_dir = Path(args.file_dir) if args.file_dir else FILE_DIR
    batch_size = args.batch_size

    graph_only = args.graph_only
    target_summary = "仅知识图谱" if graph_only else f"向量库({QDRANT_COLLECTION_NAME}) + ES({ES_FATHER_INDEX}/{ES_FINE_INDEX}) + 知识图谱({GRAPH_WORKSPACE})"
    print(f"{'='*60}")
    print(f"  批量导入脚本")
    print(f"  文件目录: {file_dir}")
    print(f"  服务地址: {BASE_URL}")
    print(f"  批次大小: {batch_size}")
    print(f"  导入模式: {target_summary}")
    if not graph_only:
        print(f"  法律法规: 向量库({LAW_QDRANT_COLLECTION_NAME}) + ES({LAW_ES_FATHER_INDEX}/{LAW_ES_FINE_INDEX}) + 知识图谱({LAW_GRAPH_WORKSPACE})")
    else:
        print(f"  法律法规图谱: {LAW_GRAPH_WORKSPACE}")
    print(f"{'='*60}")

    # 检查服务是否可用
    if not args.dry_run:
        try:
            health_resp = requests.get(f"{BASE_URL}/health", timeout=5)
            print(f"\n  服务状态: {health_resp.json()}")
        except Exception as e:
            print(f"\n  [错误] 服务不可用: {e}")
            print(f"  请确认服务已启动: python main.py")
            sys.exit(1)

        # 检查上传接口健康状态
        try:
            upload_health = requests.get(f"{BASE_URL}/api/doc-upload/health", timeout=10)
            print(f"  上传接口状态: {json.dumps(upload_health.json(), ensure_ascii=False, indent=2)}")
        except Exception as e:
            print(f"  [警告] 无法检查上传接口状态: {e}")

    # 扫描文件
    if not file_dir.exists():
        print(f"\n[错误] 目录不存在: {file_dir}")
        sys.exit(1)

    all_files = get_all_files(file_dir)
    total_files = len(all_files)
    print(f"\n  扫描到 {total_files} 个支持的文件")

    if total_files == 0:
        print("  没有需要导入的文件")
        return

    # 应用断点续传
    start_idx = min(args.start_from, total_files)
    remaining_files = all_files[start_idx:]
    remaining_count = len(remaining_files)

    if start_idx > 0:
        print(f"  从第 {start_idx} 个文件开始（跳过前 {start_idx} 个）")

    # 统计法律法规文件数
    law_file_count = sum(1 for f in remaining_files if is_law_file(f.name))
    normal_file_count = remaining_count - law_file_count
    print(f"  普通文件: {normal_file_count} 个, 法律法规文件: {law_file_count} 个")

    print(f"  每批 {batch_size} 个文件")
    print(f"  预计开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if args.dry_run:
        print(f"\n  [DRY RUN] 将处理以下文件：")
        for i, f in enumerate(remaining_files[:20]):
            print(f"    [{start_idx + i}] {f.name} ({f.stat().st_size / 1024:.1f} KB)")
        if remaining_count > 20:
            print(f"    ... 还有 {remaining_count - 20} 个文件")
        return

    # 将文件分为普通文件和法律法规文件两组
    normal_files_all = [f for f in remaining_files if not is_law_file(f.name)]
    law_files_all = [f for f in remaining_files if is_law_file(f.name)]

    # --skip-law: 跳过法律法规文件
    if args.skip_law:
        print(f"\n  [跳过法律法规] --skip-law 已启用，跳过 {len(law_files_all)} 个法律法规文件")
        law_files_all = []

    normal_batches = (len(normal_files_all) + batch_size - 1) // batch_size if normal_files_all else 0
    law_batches = (len(law_files_all) + batch_size - 1) // batch_size if law_files_all else 0
    total_upload_batches = normal_batches + law_batches

    # 逐批上传：第一阶段 —— 普通文件，第二阶段 —— 法律法规文件
    success_count = 0
    failed_count = 0
    skipped_count = 0
    start_time = time.time()
    failed_files = []
    batch_counter = 0

    for phase_name, phase_files, phase_is_law in [
        ("普通文件", normal_files_all, False),
        ("法律法规", law_files_all, True),
    ]:
        if not phase_files:
            continue

        phase_total = (len(phase_files) + batch_size - 1) // batch_size
        phase_num = "二" if phase_is_law else "一"
        print(f"\n{'#'*60}")
        print(f"  ▶ 第{phase_num}阶段：上传 {len(phase_files)} 个{phase_name}（{phase_total} 批）")
        print(f"{'#'*60}")

        for bi in range(phase_total):
            bs = bi * batch_size
            be = min(bs + batch_size, len(phase_files))
            batch = phase_files[bs:be]

            batch_counter += 1
            result = upload_batch(batch, batch_counter, total_upload_batches, is_law=phase_is_law,
                                 graph_only=graph_only)
            success_count, failed_count, skipped_count = _accumulate_result(
                result, batch, success_count, failed_count, skipped_count, failed_files)

            # 每 10 批输出一次进度摘要
            if batch_counter % 10 == 0:
                elapsed = time.time() - start_time
                avg_per_batch = elapsed / max(batch_counter, 1)
                remaining_b = total_upload_batches - batch_counter
                eta = avg_per_batch * remaining_b
                print(f"\n  --- 进度摘要 ---")
                print(f"  已完成批次: {batch_counter}/{total_upload_batches}")
                print(f"  成功: {success_count}, 失败: {failed_count}, 跳过: {skipped_count}")
                print(f"  已耗时: {elapsed/60:.1f} 分钟")
                print(f"  预计剩余: {eta/60:.1f} 分钟")
                print(f"  ---\n")

    # 最终汇总
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  批量导入完成！")
    print(f"  总文件数: {remaining_count}")
    print(f"  成功: {success_count}")
    print(f"  失败: {failed_count}")
    print(f"  跳过: {skipped_count}")
    print(f"  总耗时: {total_time/60:.1f} 分钟 ({total_time/3600:.2f} 小时)")
    if failed_files:
        print(f"\n  失败文件列表:")
        for fn in failed_files:
            print(f"    - {fn}")
        # 保存失败文件列表到文件
        fail_log = Path(__file__).parent / "batch_import_failed.txt"
        with open(fail_log, "w", encoding="utf-8") as f:
            f.write("\n".join(failed_files))
        print(f"\n  失败文件已保存到: {fail_log}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
