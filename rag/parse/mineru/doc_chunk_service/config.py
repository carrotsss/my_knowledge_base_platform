"""
全局常量配置
============

所有可调参数集中在这里，方便统一管理。修改阈值时只动这个文件。

参数速查：
    父块合并阈值      MIN_CHUNK_MERGE_THRESHOLD (字符)
    细粒度目标长度    FINE_CHUNK_TARGET_LENGTH (token)
    尾块合并比例      MIN_TAIL_RATIO
    摘要比例          CHUNK_SUMMARY_SCALE_RATIO

详细说明见 PIPELINE.md「关键参数速查表」。
"""


# ==================== MinerU 服务地址 ====================
# 接收文件 → 返回 zip（含 content_list_v2.json + images/）
MINERU_API_URL = "http://127.0.0.1:8000/file_parse"


# ==================== 分块阈值 ====================
# 父块合并：累计字符数 ≥ 此值才真正封一个父块（避免一堆碎块）
# 注意单位是「字符」不是 token，因为父块阶段还没必要请 tokenizer
MIN_CHUNK_MERGE_THRESHOLD = 1200

# 父块硬上限：累计字符数接近此值时强制封箱（按元素粒度，不拆单个元素）
# 用字符不用 token，避免依赖 tokenizer；180000 字符大约相当于 6-12 万 token
MAX_FATHER_CHUNK_CHARS = 180000

# 细粒度切分的目标 token 长度（影响检索粒度）
FINE_CHUNK_TARGET_LENGTH = 512

# 尾块合并比例：最后一块 < 目标 × 此比例 时并入倒数第二块
# 0.4 × 512 = 204 token，避免出现尾巴碎屑
MIN_TAIL_RATIO = 0.4


# ==================== 摘要开关 ====================
# 按类型控制是否调 LLM 生成摘要。False 时跳过 LLM 调用，对应字段为空字符串
# （图片/图表：image_summary/chart_summary 为空；表格：table_summary 为空；父块：summary 节点 content 为空）
# 主流程不受影响，仅影响最终产物的摘要字段是否填充
ENABLE_FATHER_CHUNK_SUMMARY = True   # 父块：每个父块调 LLM 生成摘要
ENABLE_TABLE_SUMMARY = True          # 表格：基于 html 调 LLM 生成文本摘要
ENABLE_CHART_SUMMARY = True          # 图表：基于截图调 LLM 看图说话
ENABLE_IMAGE_SUMMARY = True          # 图片：基于截图调 LLM 看图说话


# ==================== 摘要长度控制 ====================
# 摘要目标字数 = max(MIN_WORDS, min(父块token × SCALE_RATIO, MAX_WORDS))
# 即父块越短摘要越短，封顶 600 字，保底 50 字
CHUNK_SUMMARY_SCALE_RATIO = 0.25
CHUNK_SUMMARY_MIN_WORDS = 50
CHUNK_SUMMARY_MAX_WORDS = 600

# 表格摘要固定目标字数（不随表格大小变化，因为表格本身已结构化，固定长度够用）
TABLE_SUMMARY_TARGET_WORDS = 200

# 表格摘要专用：html 单独限长（caption/footnote 通常很短，不限）
# 触发后直接砍到这个长度，不做字段级 500 字符截断（那套对 table 不合理）
TABLE_HTML_MAX_LENGTH = 80000


# ==================== 分词器路径 ====================
# 用 Qwen 的 tokenizer 精确计数 token；加载失败会自动回退字符计数
TOKENIZER_PATH = '/data/modelscope/Qwen3.6-27B-FP8'


# ==================== 元素过滤 ====================
# 这些 type 的元素是页眉/页脚/页码（噪音），标准化前直接过滤掉
FILTER_ELEMENT_TYPES = {"page_header", "page_footer", "page_number"}


# ==================== LLM 生成参数 ====================
# LLM 单次生成的最大 token 数（父块摘要把 max_tokens 传这个值）
LLM_GEN_MAX_TOKENS = 5120
# 图片/图表看图说话的 max_tokens（约 300-500 字），独立配置避免跟父块摘要混用
# 之前用 LLM_GEN_MAX_TOKENS=5120 导致 LLM 写到接近上限，summary 普遍过长
IMAGE_CAPTION_MAX_TOKENS = 600


# ==================== 图片后缀集合 ====================
# 用于识别文件类型 / 过滤图片资源
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}


# ==================== LLM 提示词模板 ====================
# 图片看图说话：要求 LLM 简短描述，避免冗长 summary 撑爆 fine chunk 配额
# （原版 prompt 让 LLM "最多2048字"，实际 LLM 把上限当目标，平均输出 600-1500 字符，
# 单图就占满一个 fine chunk，且对 logo/封面这种低信息密度图浪费尤其明显）
IMAGE_CAPTION_PROMPT = (
    "请用 100-300 字简短描述这张图片的核心内容，必须是中文。"
    "只保留关键信息（图片类型、主要文字、核心数据、关键流程），"
    "不要罗列细节、不要分段、不要加额外说明。"
)

# 父块摘要：target_words 由 gen_chunk_summary 按公式计算后传入
CHUNK_SUMMARY_PROMPT_TPL = (
    "请总结下面文档内容包含的全部核心信息，输出纯中文，后续会依靠这份摘要快速判断文档是否需要精读。"
    "输出字数控制在 {target_words} 字以内，禁止编造不存在内容；若原文简短无实质信息，摘要可简短。文档内容如下：\n"
    "##############\n{content}\n#############"
)

# 表格摘要：基于 html 走纯文本接口（比看图说话准确，能保留数字和单元格关系）
TABLE_SUMMARY_PROMPT_TPL = (
    "请总结下面表格内容包含的核心信息，输出纯中文，包括并不限于："
    "表格的标题、表头含义、关键数据、整体趋势或结论。"
    "输出字数控制在 {target_words} 字以内，禁止编造不存在内容；若表格本身无实质信息可简短。表格信息如下：\n"
    "##############\n{content}\n#############"
)


# ==================== LLM 失败兜底文案 ====================
# LLM 调用失败时返回这些占位字符串，保证流程不中断（但摘要质量差）
IMAGE_CAPTION_FAIL = "图片摘要生成失败"
CHUNK_SUMMARY_FAIL = "文档块摘要生成失败"
TABLE_SUMMARY_FAIL = "表格摘要生成失败"


# ==================== 文本截断保护 ====================
# 父块/表格送 LLM 摘要前的总字符上限：超过则按元素级（表格是字段级）截断
MAX_CHUNK_TEXT_LENGTH = 90000
# 截断模式下，单个元素保留的字符数（避免某个超长表格吃光配额）
ELEM_TRUNCATE_LENGTH = 500


# ==================== 文件格式配置 ====================
# 旧版 Office → 新版 Office 的映射（MinerU 只认新格式）
OFFICE_CONVERT_MAP = {
    ".doc": ".docx",
    ".ppt": ".pptx",
    ".xls": ".xlsx"
}
# MinerU 直接支持的新格式
DIRECT_SUFFIX = {".pdf", ".docx", ".pptx", ".xlsx"}
# 接口允许上传的所有后缀（DIRECT + 旧版）
ALLOW_SUFFIX = set(list(DIRECT_SUFFIX) + list(OFFICE_CONVERT_MAP.keys()))


# ===================== 日志配置 =====================
LOG_FILE_PATH = "./logs/doc_chunk_service.log"   # 日志文件路径
LOG_LEVEL = "INFO"                               # 日志级别：DEBUG/INFO/WARNING/ERROR
LOG_DETAIL_CHUNK = True                          # 是否记录每个分块的详细字数统计
LOG_MAX_BYTES = 10 * 1024 * 1024                 # 单日志文件最大 10M
LOG_BACKUP_COUNT = 5                             # 最多保留 5 个历史日志文件
