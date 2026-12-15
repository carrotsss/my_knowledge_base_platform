"""
run_gen_father_chunk.py - 批量运行 gen_father_chunk 分块流程

处理指定的 content_list_v2.json 文件，将父块、父块纯检索文本、细粒度子块
输出到 case/gen/chunked/{源文件名}/ 目录下。

用法:
    python rag/run_gen_father_chunk.py
"""

import sys
import os
import json
import time

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ===================== 【LLM 容错：内网不可用时降级为空操作】 =====================
# gen_father_chunk 模块级 import 会初始化 llm_client，即使不调用也会创建 OpenAI 对象
# 这里先尝试导入，失败则 mock
try:
    from rag.llm_client import call_llm as _real_call_llm
    # 快速检测是否可达
    _llm_ok = False
    try:
        import openai
        _test_client = openai.OpenAI(
            base_url=os.environ.get("LLM_BASE_URL", "http://10.20.2.11:8004/v1/"),
            api_key=os.environ.get("LLM_API_KEY", "none"),
            timeout=3.0,
        )
        _test_client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "Qwen3-235B-A22B-Instruct-2507"),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=3,
        )
        _llm_ok = True
        print("✅ LLM 服务可用，将启用摘要生成和图片描述")
    except Exception:
        _llm_ok = False
        print("⚠️ LLM 服务不可达，摘要和图片描述将使用占位文本")
except ImportError:
    _llm_ok = False
    print("⚠️ llm_client 不可用，摘要和图片描述将使用占位文本")


def _mock_call_llm(prompt="", image_path_list=None, stream=False, max_tokens=4096, **kwargs):
    """LLM 不可用时的降级替代"""
    if image_path_list:
        return "图片摘要生成失败（LLM服务不可用）"
    return "文档块摘要生成失败（LLM服务不可用）"


# 在导入 gen_father_chunk 之前，如果 LLM 不可用，替换 llm_client 中的 call_llm
if not _llm_ok:
    import types
    mock_module = types.ModuleType("llm_client")
    mock_module.call_llm = _mock_call_llm
    sys.modules["llm_client"] = mock_module

# ===================== 【导入 gen_father_chunk 核心函数】 =====================
# 由于 gen_father_chunk.py 在 category_chunk/ 目录下，需要临时调整路径
chunk_dir = os.path.join(PROJECT_ROOT, "rag", "category_chunk")
sys.path.insert(0, chunk_dir)

# 导入模块（会触发分词器初始化，失败会回退字符模式）
import gen_father_chunk as gfc

# ===================== 【输出目录配置】 =====================
GEN_DIR = os.path.join(PROJECT_ROOT, "rag", "case", "gen")
CHUNKED_DIR = os.path.join(GEN_DIR, "chunked")

# ===================== 【待处理文件列表】 =====================
INPUT_FILES = [
    "docx_01_content_list_v2.json",
    "2504.08748v1_content_list_v2.json",
]


def process_single_file(input_filename: str):
    """处理单个 content_list_v2.json 文件，输出到 chunked/{文件名}/ 目录"""

    input_path = os.path.join(GEN_DIR, input_filename)
    if not os.path.exists(input_path):
        print(f"❌ 文件不存在: {input_path}")
        return

    # 为每个源文件创建独立输出目录
    base_name = input_filename.replace("_content_list_v2.json", "")
    output_base = os.path.join(CHUNKED_DIR, base_name)

    # 设置 gen_father_chunk 的全局输出路径
    father_dir = os.path.join(output_base, "father_chunk")
    father_text_dir = os.path.join(output_base, "father_chunk_text")
    fine_dir = os.path.join(output_base, "fine_chunk")

    os.makedirs(father_dir, exist_ok=True)
    os.makedirs(father_text_dir, exist_ok=True)
    os.makedirs(fine_dir, exist_ok=True)

    # 临时修改全局配置
    orig_output = gfc.OUTPUT_FOLDER
    orig_text = gfc.FATHER_TEXT_FOLDER
    orig_fine = gfc.FINE_OUTPUT_FOLDER
    orig_json = gfc.JSON_FILE_PATH

    gfc.OUTPUT_FOLDER = father_dir
    gfc.FATHER_TEXT_FOLDER = father_text_dir
    gfc.FINE_OUTPUT_FOLDER = fine_dir
    gfc.JSON_FILE_PATH = input_path

    print(f"\n{'='*60}")
    print(f"📂 开始处理: {input_filename}")
    print(f"📁 输出目录: {output_base}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        # 读取原始数据
        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # 调用 gen_father_chunk 的主处理流程
        gfc.run_process(raw_data)

        elapsed = time.time() - start_time
        print(f"\n✅ {input_filename} 处理完成，耗时 {elapsed:.1f}s")

        # 统计输出
        father_count = len([f for f in os.listdir(father_dir) if f.endswith(".json")])
        text_count = len([f for f in os.listdir(father_text_dir) if f.endswith(".json")])
        fine_count = len([f for f in os.listdir(fine_dir) if f.endswith(".json") and f != "index.json"])
        print(f"   父块: {father_count} 个 | 父块检索文本: {text_count} 个 | 细粒度子块: {fine_count} 个")

    except Exception as e:
        print(f"❌ 处理 {input_filename} 失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 恢复原始配置
        gfc.OUTPUT_FOLDER = orig_output
        gfc.FATHER_TEXT_FOLDER = orig_text
        gfc.FINE_OUTPUT_FOLDER = orig_fine
        gfc.JSON_FILE_PATH = orig_json


def main():
    print(f"📋 gen_father_chunk 批处理脚本")
    print(f"   分词器可用: {gfc.TOKENIZER_AVAILABLE}")
    print(f"   LLM 可用: {_llm_ok}")
    print(f"   输出根目录: {CHUNKED_DIR}")
    print(f"   待处理文件: {len(INPUT_FILES)} 个")

    os.makedirs(CHUNKED_DIR, exist_ok=True)

    for fname in INPUT_FILES:
        process_single_file(fname)

    print(f"\n{'='*60}")
    print(f"🎉 全部处理完成！")
    print(f"📁 结果目录: {CHUNKED_DIR}")

    # 列出输出目录结构
    for base_name in [f.replace("_content_list_v2.json", "") for f in INPUT_FILES]:
        base_path = os.path.join(CHUNKED_DIR, base_name)
        if os.path.exists(base_path):
            for sub in ["father_chunk", "father_chunk_text", "fine_chunk"]:
                sub_path = os.path.join(base_path, sub)
                if os.path.exists(sub_path):
                    count = len(os.listdir(sub_path))
                    print(f"   {base_name}/{sub}/ → {count} 个文件")


if __name__ == "__main__":
    main()
