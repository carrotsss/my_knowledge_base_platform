"""
文档分块处理服务 - FastAPI 入口
================================

流水线完整说明见 PIPELINE.md。本模块只做编排，算法在 core/，外部服务封装在 dependencies/。

主流程：
    POST /parse_and_chunk 上传文件
      → [可选] 旧 Office 转新格式 (.doc → .docx)
      → 调 MinerU 解析 → content_list_v2.json
      → process_document() 完成 8 步流水线
      → 返回 zip（含 father_chunk/ fine_chunk/ images/）

    process_document() 内部：
      1. 读 content_list + 过滤页眉页脚
      2. 元素标准化 (convert_single_element)
      3. 父块切分（标题切 + 合并到 1200 字符）
      4. 每个父块调 LLM 生成摘要，写 father_chunk/{N}.json
      5. 细粒度切分（512 token + 尾块合并），写 fine_chunk/{N}.json + index.json
      6. 清理 MinerU 临时文件 + 打 zip
"""

import json
import os
import traceback
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse

from config import ALLOW_SUFFIX, FILTER_ELEMENT_TYPES, MIN_CHUNK_MERGE_THRESHOLD, FINE_CHUNK_TARGET_LENGTH, \
    LOG_DETAIL_CHUNK, ENABLE_FATHER_CHUNK_SUMMARY, MAX_FATHER_CHUNK_CHARS
from core.element_parser import convert_single_element, extract_chunk_all_text, build_father_chunk_text, \
    build_fine_chunk_content
from core.chunk_splitter import split_by_exist_title, merge_small_chunks, fine_grained_chunk
from core.token_utils import count_tokens, TOKENIZER_AVAILABLE
from dependencies.office_convert import convert_office_file
from dependencies.mineru_client import call_mineru_parse
from dependencies.llm_wrapper import gen_chunk_summary, LLM_CLIENT_AVAILABLE
from utils.file_tools import mkdir_safe, package_chunks, clean_useless_mineru_files
from utils.logger import logger

app = FastAPI(title="文档分块处理服务", version="1.0.0")


def process_document(content_list_path: str, output_dir: str) -> dict:
    """
    8 步流水线的核心编排（PIPELINE.md 步骤 4-9）。

    输入：
        content_list_path: MinerU 输出的 *_content_list_v2.json 路径
        output_dir: 工作目录（包含 images/ 等 MinerU 输出）

    输出：
        stats dict，含 father/fine chunk 数、zip 路径、zip 大小等

    副作用：
        在 output_dir 下创建 father_chunk/ fine_chunk/ 和最终的 zip
    """
    base_dir = os.path.dirname(content_list_path)

    # ===== PIPELINE 步骤 3 后半：读 MinerU 输出的元素列表 =====
    # content_list_v2.json 可能是 [[elem1, elem2], [elem3]] 按页嵌套，
    # 也可能是扁平 [elem1, elem2, ...]，这里统一摊平
    with open(content_list_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    raw_elements = []
    if isinstance(raw_data, list):
        for page in raw_data:
            if isinstance(page, list):
                raw_elements.extend(page)
            else:
                raw_elements.append(page)
    else:
        raw_elements = [raw_data]

    # ===== PIPELINE 步骤 4：过滤页眉/页脚/页码（噪音元素）=====
    before_filter = len(raw_elements)
    raw_elements = [e for e in raw_elements if e.get("type") not in FILTER_ELEMENT_TYPES]
    logger.info(f"原始元素总数：{before_filter}，过滤页眉页脚后剩余：{len(raw_elements)}")

    # ===== PIPELINE 步骤 5：元素标准化 =====
    # 把 MinerU 的复杂嵌套结构（spans、嵌套 content）拍平成统一格式
    # 图片/图表会调 LLM 看图说话生成 image_summary / chart_summary
    converted = []
    for elem in raw_elements:
        res = convert_single_element(elem, base_dir)
        if res:
            converted.append(res)
    if not converted:
        logger.error("无有效文档内容")
        raise RuntimeError("无有效文档内容")

    # ===== 准备输出目录 =====
    father_chunk_dir = os.path.join(output_dir, "father_chunk")
    fine_chunk_dir = os.path.join(output_dir, "fine_chunk")
    mkdir_safe(father_chunk_dir)
    mkdir_safe(fine_chunk_dir)

    # ===== PIPELINE 步骤 6：父块切分 =====
    # (a) split_by_exist_title: 遇到 title 就开新块
    # (b) merge_small_chunks: 累计字符 ≥ MIN_CHUNK_MERGE_THRESHOLD(1200) 才真正封箱
    title_chunks = split_by_exist_title(converted)
    father_chunks = merge_small_chunks(title_chunks, MIN_CHUNK_MERGE_THRESHOLD, MAX_FATHER_CHUNK_CHARS)
    valid_father_chunks = []
    valid_father_chunk_ids = []

    # ===== PIPELINE 步骤 7：每父块生成摘要 + 写文件 =====
    logger.info("===== 父块统计 =====")
    for idx, chunk in enumerate(father_chunks):
        num = idx + 1
        fname = f"{num:05d}.json"
        save_path = os.path.join(father_chunk_dir, fname)

        # 统计标题数，决定 merge_type 标签（用于后续检索/调试分析）
        title_cnt = sum(1 for e in chunk if e.get("type") == "title")
        plain_text = build_father_chunk_text(chunk)
        if not plain_text.strip():
            continue   # 跳过纯空块（理论上 merge_small_chunks 不会产生，但兜底）
        char_cnt = len(plain_text)
        tok_cnt = count_tokens(plain_text)
        if title_cnt == 0:
            mtype = "no_title_prefix"
        elif title_cnt == 1:
            mtype = "single_title"
        else:
            mtype = "multi_title_merged"

        # LLM 摘要：目标字数 = max(50, min(token × 0.25, 600))
        # 截断保护：超过 MAX_CHUNK_TEXT_LENGTH(50000) 字符时按元素级截断
        # ENABLE_FATHER_CHUNK_SUMMARY=False 时返回空串，summary 节点 content 字段为空
        full_text = extract_chunk_all_text(chunk)
        summary = gen_chunk_summary(full_text, tok_cnt, enabled=ENABLE_FATHER_CHUNK_SUMMARY)

        # 父块 JSON 结构：[summary, chunk_text, elem1, elem2, ...]
        # - summary 节点：LLM 摘要 + 统计元信息（不再含正文文本）
        # - chunk_text 节点：父块纯文本正文（独立出来，便于下游直接读，不用再拼）
        # - elemN：原始标准化元素
        summary_node = {
            "type": "summary",
            "content": summary,
            "title_count": title_cnt,
            "merge_type": mtype,
            "total_char_count": char_cnt,
            "total_token_count": tok_cnt
        }
        chunk_text_node = {"type": "chunk_text", "content": plain_text}
        output = [summary_node, chunk_text_node] + chunk
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        valid_father_chunks.append(chunk)
        valid_father_chunk_ids.append(fname.replace(".json", ""))

        # 详细日志（每个父块的字符/token/类型/标题预览）
        if LOG_DETAIL_CHUNK:
            first_title = next((e.get("content", "").strip() for e in chunk
                                if e.get("type") == "title" and e.get("content", "").strip()), "")
            title_preview = (first_title[:30] + "...") if first_title else "无标题"
            logger.info(
                f"父块 {fname.replace('.json', '')}：字符={char_cnt}，token={tok_cnt}，类型={mtype}，标题数={title_cnt}，预览={title_preview}")

    father_chunks = valid_father_chunks
    father_ids = valid_father_chunk_ids
    logger.info(f"父块生成完成，共 {len(father_chunks)} 个有效父块")

    # ===== PIPELINE 步骤 8：细粒度切分 =====
    # 对每个父块再用 fine_grained_chunk 按 512 token 装箱
    # 内部会先 split_overlength_elem 拆超长元素，再合并到目标长度，尾部 < 204 token 并入倒数第二块
    global_idx = 1
    fine_index_list = []
    unit = "token" if TOKENIZER_AVAILABLE else "字符"
    logger.info("===== 细粒度块统计 =====")
    for f_idx, f_chunk in enumerate(father_chunks):
        fid = father_ids[f_idx]
        fine_list = fine_grained_chunk(f_chunk, FINE_CHUNK_TARGET_LENGTH, fid)
        for local_idx, fine_elem_list in enumerate(fine_list):
            fname = f"{global_idx:05d}.json"
            spath = os.path.join(fine_chunk_dir, fname)
            ctext = build_fine_chunk_content(fine_elem_list)
            act_len = count_tokens(ctext)

            # 细粒度块 JSON 文件结构：单个 dict（不是 list），含 father_chunk_id 反查信息
            out_obj = {
                "type": "chunk_meta",
                "father_chunk_id": fid,
                "fine_global_index": global_idx,
                "fine_local_index": local_idx + 1,
                "target_length": FINE_CHUNK_TARGET_LENGTH,
                "length_unit": unit,
                "actual_length": act_len,
                "content": ctext
            }
            with open(spath, "w", encoding="utf-8") as f:
                json.dump(out_obj, f, ensure_ascii=False, indent=2)
            fine_index_list.append({
                "fine_global_index": global_idx,
                "file_name": fname,
                "father_chunk_id": fid,
                "fine_local_index": local_idx + 1,
                "actual_length": act_len,
                "length_unit": unit,
                "element_count": len(fine_elem_list)
            })
            # 单细粒度块详细日志
            if LOG_DETAIL_CHUNK:
                logger.info(
                    f"细粒度块 {global_idx:05d}：父块={fid}，实际长度={act_len}{unit}，元素数={len(fine_elem_list)}")
            global_idx += 1

    # 写索引文件：每个细粒度块 → 父块的映射，供检索时反查
    index_path = os.path.join(fine_chunk_dir, "index.json")
    index_data = {
        "target_length": FINE_CHUNK_TARGET_LENGTH,
        "length_unit": unit,
        "total_father_chunks": len(father_chunks),
        "total_fine_chunks": len(fine_index_list),
        "chunks": fine_index_list
    }
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)
    logger.info(f"细粒度块生成完成，共 {len(fine_index_list)} 个")

    # ===== PIPELINE 步骤 9：清理 + 打包 =====
    # 先清理（zip 还没生成，不会被误删）：删 hybrid_auto/、_convert_tmp/、原始 pdf、middle.json 等
    clean_useless_mineru_files(output_dir)
    # 再打包（v2 json 已在根目录，直接从 output_dir 读）
    zip_path = package_chunks(output_dir, output_dir)
    zip_kb = round(os.path.getsize(zip_path) / 1024, 2)

    stats = {
        "output_dir": os.path.abspath(output_dir),
        "father_chunk_dir": os.path.abspath(father_chunk_dir),
        "fine_chunk_dir": os.path.abspath(fine_chunk_dir),
        "package_zip": os.path.abspath(zip_path),
        "package_zip_size_kb": zip_kb,
        "total_father_chunks": len(father_chunks),
        "total_fine_chunks": len(fine_index_list),
        "filtered_elements": before_filter - len(raw_elements),
        "tokenizer_available": TOKENIZER_AVAILABLE,
        "llm_available": LLM_CLIENT_AVAILABLE,
    }
    logger.info(f"===== 文档处理总览 =====\n"
                f"父块总数：{stats['total_father_chunks']}\n"
                f"细粒度块总数：{stats['total_fine_chunks']}\n"
                f"过滤元素数：{stats['filtered_elements']}\n"
                f"压缩包大小：{stats['package_zip_size_kb']:.2f} KB")
    return stats


@app.post("/parse_and_chunk", summary="PDF/Office文档解析分块一体化接口")
async def parse_and_chunk(
        file: UploadFile = File(...),
        output_dir: str = Form(default="./output"),
        background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    上传文档 → 解析 → 分块 → 返回 zip

    支持格式：pdf / docx / pptx / xlsx / doc / ppt / xls
        （后三种旧 Office 格式会先用 LibreOffice 转新格式）

    返回：application/zip，内含 father_chunk/ + fine_chunk/ + images/ + *_content_list_v2.json
          响应头：X-Father-Chunks / X-Fine-Chunks / X-Zip-Size-KB

    副作用：响应发送完成后异步删本地 zip，磁盘不留存
    """
    filename = file.filename or "document"
    stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()

    # ===== PIPELINE 步骤 1：后缀校验 =====
    if suffix not in ALLOW_SUFFIX:
        logger.warning(f"拒绝不支持格式文件：{filename}，后缀{suffix}")
        raise HTTPException(status_code=400, detail=f"不支持文件格式 {suffix}，仅允许 pdf/docx/pptx/xlsx/doc/ppt/xls")

    # 工作目录 = output_dir/{文件名stem}/，所有中间产物都放这里
    final_out_dir = os.path.join(output_dir, stem)
    mkdir_safe(final_out_dir)

    # 把上传文件先存到本地（MinerU 要本地路径）
    tmp_origin = os.path.join(final_out_dir, filename)
    try:
        with open(tmp_origin, "wb") as f:
            f.write(await file.read())
        file_size_kb = os.path.getsize(tmp_origin) / 1024
        logger.info(f"\n==================== 新请求 ====================\n"
                    f"收到文件：{filename}\n"
                    f"格式：{suffix}\n"
                    f"文件大小：{file_size_kb:.2f} KB\n"
                    f"输出目录：{final_out_dir}")

        # ===== PIPELINE 步骤 2：旧 Office 格式转新格式 =====
        # MinerU 只认 .docx/.pptx/.xlsx，旧格式要先用 soffice 转
        src_parse_path = tmp_origin
        from config import OFFICE_CONVERT_MAP
        if suffix in OFFICE_CONVERT_MAP:
            src_parse_path = convert_office_file(tmp_origin, final_out_dir)

        # ===== PIPELINE 步骤 3：调 MinerU 解析 =====
        # 返回 content_list_v2.json 的路径，里面是元素列表
        content_json = call_mineru_parse(src_parse_path, final_out_dir)

        # ===== PIPELINE 步骤 4-9：核心流水线（在 process_document 里）=====
        stats = process_document(content_json, final_out_dir)
        zip_file = stats["package_zip"]
        download_name = f"{stem}_chunks.zip"

        # ========== 响应发送完成后自动删除本地压缩包，磁盘不留存 ==========
        background_tasks.add_task(os.remove, zip_file)
        logger.info(f"文档 {filename} 处理成功，返回压缩包\n==================== 请求结束 ====================\n")
        return FileResponse(
            path=zip_file,
            filename=download_name,
            media_type="application/zip",
            headers={
                "X-Father-Chunks": str(stats["total_father_chunks"]),
                "X-Fine-Chunks": str(stats["total_fine_chunks"]),
                "X-Zip-Size-KB": str(stats["package_zip_size_kb"]),
            }
        )
    except Exception as e:
        err_msg = f"处理失败：{str(e)}\n{traceback.format_exc()}"
        logger.error(err_msg)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", summary="健康检查")
async def health():
    """健康检查：服务状态 + tokenizer/LLM 是否可用 + MinerU 地址"""
    from config import MINERU_API_URL
    return {
        "status": "ok",
        "tokenizer_available": TOKENIZER_AVAILABLE,
        "llm_client_available": LLM_CLIENT_AVAILABLE,
        "mineru_api": MINERU_API_URL,
    }


if __name__ == "__main__":
    # 本地开发：直接 python main.py 启动 uvicorn
    # 生产建议用 gunicorn + uvicorn worker
    import uvicorn   # 延迟导入：作为 ASGI app 被 gunicorn 加载时不需要
    logger.info("文档分块服务启动，监听端口7003")
    uvicorn.run(app, host="0.0.0.0", port=7003)
