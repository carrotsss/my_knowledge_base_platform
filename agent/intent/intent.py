"""
intent.py - 意图识别服务
================================
对用户问题进行意图识别，判断是否属于法律相关领域。
若识别为法律相关，则切换检索库后缀为 _law。

识别方式：
  1. 关键词快速匹配（优先，低开销）
  2. LLM 语义分类（兜底，更精准）
"""

import logging
import re
from typing import Tuple, List, Optional

import openai

from config.service_config import LLM_BASE_URL, LLM_MODEL_NAME, LLM_API_KEY

logger = logging.getLogger(__name__)

# ─── 法律领域关键词表（强匹配：命中即判定法律相关） ───────────────────────────
# 仅保留无歧义的明确法律名称 / 法律程序术语，不含领域知识词
_STRONG_LAW_KEYWORDS = [
    # 法律法规通称
    "法律", "法规", "条例", "宪法",
    # 明确法律名称
    "民法典", "刑法", "行政法", "诉讼法",
    "劳动法", "合同法", "公司法",
    # 诉讼/仲裁/司法程序（无歧义的法律术语）
    "诉讼", "起诉", "仲裁", "判决", "裁定", "上诉", "申诉",
    "律师", "法务", "公证",
]

# ── 弱关键词表（日常高频泛用词：命中后需 LLM 二次确认） ──────────────────────
_WEAK_LAW_KEYWORDS = [
    # 泛用规则类
    "规章", "办法", "规定", "制度", "规范", "准则",
    # 合规/监管类（日常行政也常用）
    "合规", "违法", "违规", "处罚", "罚款", "整改", "问责", "纪律",
    "监管", "审计", "风控", "内控",
    # 合同/协议类
    "合同", "协议", "签约", "违约", "赔偿", "免责", "条款",
    # 劳动人事类
    "劳动合同", "用工", "社保", "公积金", "工伤", "裁员", "解雇", "辞退",
    # 公司治理类
    "公司章程", "股东会", "董事会", "监事会", "股权", "股份", "融资",
    # 数据/隐私类
    "数据保护", "隐私", "个人信息保护", "网络安全",
    # 知识产权类
    "知识产权", "专利", "商标", "著作权", "版权",
    # 其他泛用词
    "执行", "审查",
]

# 编译正则（强/弱分开），忽略大小写
_STRONG_PATTERN = re.compile("|".join(re.escape(kw) for kw in _STRONG_LAW_KEYWORDS), re.IGNORECASE)
_WEAK_PATTERN = re.compile("|".join(re.escape(kw) for kw in _WEAK_LAW_KEYWORDS), re.IGNORECASE)

# ─── 法律概念 → 法律名称映射（评测驱动新增） ──────────────────────────────────────
# 当问题包含特定法律概念时，自动在检索 query 中追加对应法律名称，提升检索精准度
_LEGAL_CONCEPT_MAP = {
    "间谍行为": ["反间谍法", "间谍"],
    "间谍": ["反间谍法", "间谍"],
    "恐怖活动": ["反恐怖主义法", "恐怖活动"],
    "恐怖": ["反恐怖主义法", "恐怖活动"],
    "动物疫病": ["动物防疫法", "动物疫病"],
    "疫病": ["动物防疫法", "动物疫病"],
    "出口管制": ["出口管制法", "出口管制"],
    "食品浪费": ["反食品浪费法", "食品浪费"],
    "食品安全": ["食品安全法", "食品安全"],
    "国歌": ["国歌法", "国歌"],
    "契税": ["契税法", "契税"],
    "人防工程": ["人民防空法", "人防工程"],
    "人防": ["人民防空法", "人防工程"],
    "防空": ["人民防空法", "人防工程"],
    "国家公园": ["国家公园法", "国家公园"],
    "军官选拔": ["现役军官法", "军官"],
    "军官": ["现役军官法", "军官"],
    "义务兵安置": ["兵役法", "退役安置"],
    "义务兵": ["兵役法", "退役安置"],
    "兵役": ["兵役法", "兵役"],
    "退役": ["退役安置条例", "退役"],
    "出入境": ["出境入境管理法", "出入境"],
    "居留": ["出境入境管理法", "居留"],
    "传染病": ["传染病防治法", "传染病"],
    "检疫": ["国境卫生检疫法", "检疫"],
    "保密": ["保守国家秘密法", "保密"],
    "土地规划": ["土地管理法", "土地利用规划"],
    "土地利用": ["土地管理法", "土地利用"],
    "城乡规划": ["城乡规划法", "城乡规划"],
    "生产者免责": ["产品质量法", "生产者责任"],
    "产品质量": ["产品质量法", "产品质量"],
}

# ─── 闲聊类关键词表（命中即判定为闲聊，无需检索知识库） ───────────────────────
_CASUAL_CHAT_KEYWORDS = [
    # 问候类
    "你好", "您好", "早上好", "中午好", "下午好", "晚上好", "晚安", "早安",
    "嗨", "哈喽", "hello", "hi", "hey",
    # 感谢类
    "谢谢", "感谢", "多谢", "辛苦了", "thank", "thanks",
    # 告别类
    "再见", "拜拜", "bye", "goodbye",
    # 身份/能力询问
    "你是谁", "你是做什么的", "你能做什么", "你是什么", "介绍一下你自己",
    "你能干什么", "你有什么功能",
    # 情绪/语气词
    "哈哈哈", "哈哈", "呵呵", "嘻嘻", "嘿嘿", "haha", "lol",
    # 简单确认/否定
    "好的", "ok", "okay", "嗯嗯", "对的", "是的", "没错",
    # 无意义/测试
    "测试", "test", "在吗", "有人吗",
]

# 编译闲聊正则，忽略大小写
_CASUAL_CHAT_PATTERN = re.compile(
    "|".join(re.escape(kw) for kw in sorted(_CASUAL_CHAT_KEYWORDS, key=len, reverse=True)),
    re.IGNORECASE,
)

# ─── 统一意图识别 Prompt（闲聊 + 法律，单次 LLM 调用） ──────────────────────────
_INTENT_SYSTEM_PROMPT = """你是一个意图分类器。请同时判断用户输入的两个维度：

维度1 - 闲聊/寒暄 (is_casual_chat)：
用户没有提出任何实质性的知识问题，只是在打招呼、表达情感、询问助手身份或进行无意义对话。
属于闲聊：问候/告别、感谢/客套、询问助手身份/能力、情绪表达/语气词、简单确认、无意义/测试
不属于闲聊：任何包含实质性知识/信息需求的问题（即使包含问候语）
判断原则：纯粹问候/感谢/告别/情绪 → true；包含任何知识性需求 → false
**结合历史判断**：如果历史对话正在讨论实质性话题，用户的简短确认/附和（如"好的""嗯嗯""对的"）应视为对话延续，不算闲聊；如果没有任何历史或历史本身就是闲聊，则这些短语算闲聊。

维度2 - 法律相关 (is_law)：
问题在询问法律后果、法律责任、法律程序、权利义务，或明确要求引用法条作答。
属于法律：询问法律法规内容、法律程序、法律责任/后果、权利义务关系
不属于法律：知识性/事实性问答、公司制度/行政规范、纪检党建、财务审计操作、纯业务经营、军事/国防知识性问答、通识问答
判断原则：问"是什么/有哪些/怎么做"等事实性问题 → false；明确问法律条款/后果/程序/权利 → true

**历史对话**（如果提供了，请结合历史理解用户当前问题的真实意图；如果为空则仅根据当前问题判断）：
{history_section}

请严格按以下 JSON 格式回复，不要输出其他内容：
{{"is_casual_chat": true, "is_law": false}}
{{"is_casual_chat": false, "is_law": true}}
{{"is_casual_chat": false, "is_law": false}}"""


class IntentService:
    """统一意图识别服务"""

    def __init__(self):
        self._client = None
        self._client_model = ""  # 记录当前 client 用的模型（切模型时重建）

    def _get_client(self, model_name: str = ""):
        """获取 OpenAI 客户端（按模型名自动匹配 base_url；模型变化时重建）"""
        # 确定实际模型和地址
        if not model_name or model_name == LLM_MODEL_NAME:
            actual_model = LLM_MODEL_NAME
            base_url = LLM_BASE_URL
        elif "Qwen" in model_name:
            actual_model = model_name
            base_url = "http://10.20.2.11:8006/v1/"
        else:
            actual_model = model_name
            base_url = LLM_BASE_URL

        # 模型没变且客户端已存在 → 复用
        if self._client is not None and self._client_model == actual_model:
            return self._client, actual_model

        # 新建或重建
        self._client = openai.OpenAI(base_url=base_url, api_key=LLM_API_KEY)
        self._client_model = actual_model
        return self._client, actual_model

    @property
    def client(self):
        """兼容旧代码的无参访问"""
        c, _ = self._get_client()
        return c

    def detect_unified_intent(self, query: str, history: str = "") -> dict:
        """
        统一意图检测（简化版）：仅关键词快速匹配，不走 LLM。

        流程：
        1. 闲聊关键词命中 + 无历史 + 短输入 → 直接判闲聊（短路跳过检索）
        2. 法律强关键词命中 → 直接判法律（切换法律库）
        3. 其余一律按正常问答处理（非闲聊+非法律），由查询改写（planner）负责理解上下文

        设计说明：
        - 砍掉了 LLM 判定层（原第三、四层），因为 LLM 容易误判模糊表述
          （如"帮我查一下"被误判为闲聊），而查询改写（REWRITE_PROMPT）已经
          能正确结合历史理解用户意图
        - 闲聊关键词只在无历史时直判，有历史时不再走 LLM 确认——
          直接按正常问答处理，改写会补充上下文
        - 省掉了 0.3~0.5s 的意图 LLM 调用

        Returns:
            {"is_casual_chat": bool, "is_law": bool, "method": str}
        """
        query = query.strip()
        history = (history or "").strip()
        if not query:
            return {"is_casual_chat": False, "is_law": False, "method": "empty"}

        # ── 第一层：闲聊关键词（仅在无历史+短输入时才判闲聊） ──
        if _CASUAL_CHAT_PATTERN.search(query) and not history and len(query) <= 20:
            logger.info(f"[统一意图] 闲聊关键词命中(无历史短输入): query='{query[:80]}'")
            return {"is_casual_chat": True, "is_law": False, "method": "casual_kw"}

        # ── 第二层：法律强关键词（不看历史） ──
        if _STRONG_PATTERN.search(query):
            logger.info(f"[统一意图] 法律强关键词命中: query='{query[:80]}'")
            return {"is_casual_chat": False, "is_law": True, "method": "law_strong_kw"}

        # ── 其余：统一按正常问答处理，不调 LLM ──
        logger.info(f"[统一意图] 未命中关键词，按正常问答处理: query='{query[:80]}', has_history={bool(history)}")
        return {"is_casual_chat": False, "is_law": False, "method": "default"}

    def _llm_classify_intent(self, query: str, history: str = "", model_name: str = "") -> dict:
        """
        单次 LLM 调用同时判断闲聊和法律意图（结合历史对话消歧）。
        model_name 可指定模型（空则用默认）。

        Returns:
            {"is_casual_chat": bool, "is_law": bool}
        """
        # 构建历史段落（有历史才注入）
        history_section = ""
        if history:
            # 截取最近 1000 字（意图判断不需要完整历史）
            history_display = history[-2000:] if len(history) > 1000 else history
            history_section = f"以下是之前的对话记录：\n{history_display}\n"

        try:
            client, actual_model = self._get_client(model_name)
            system_prompt = _INTENT_SYSTEM_PROMPT.format(history_section=history_section)
            response = client.chat.completions.create(
                model=actual_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.0,
                max_tokens=50,
            )
            content = response.choices[0].message.content.strip()
            logger.info(f"[统一意图] LLM 返回: {content}")

            import json
            result = json.loads(content)
            return {
                "is_casual_chat": bool(result.get("is_casual_chat", False)),
                "is_law": bool(result.get("is_law", False)),
            }

        except Exception as e:
            logger.warning(f"[统一意图] LLM 分类失败，回退为通用: {e}")
            return {"is_casual_chat": False, "is_law": False}

    # ── 向后兼容包装 ──

    def detect(self, query: str) -> Tuple[bool, str]:
        """兼容旧接口：法律意图检测"""
        result = self.detect_unified_intent(query)
        return result["is_law"], result["method"]

    def detect_by_llm(self, query: str) -> bool:
        """兼容旧接口：LLM 法律意图判断"""
        result = self._llm_classify_intent(query)
        return result["is_law"]

    def detect_by_strong_keywords(self, query: str) -> bool:
        return bool(_STRONG_PATTERN.search(query))

    def detect_by_weak_keywords(self, query: str) -> bool:
        return bool(_WEAK_PATTERN.search(query))

    def detect_by_keywords(self, query: str) -> bool:
        return self.detect_by_strong_keywords(query)

    def detect_casual_chat(self, query: str) -> Tuple[bool, str]:
        """兼容旧接口：闲聊检测"""
        result = self.detect_unified_intent(query)
        return result["is_casual_chat"], result["method"]


# ─── 模块级便捷函数 ──────────────────────────────────────────────────────────

_intent_service = None


def _get_service() -> IntentService:
    global _intent_service
    if _intent_service is None:
        _intent_service = IntentService()
    return _intent_service


def detect_law_intent(query: str) -> Tuple[bool, str]:
    """便捷函数：检测用户问题是否法律相关（兼容旧接口）"""
    return _get_service().detect(query)


def detect_casual_chat_intent(query: str) -> Tuple[bool, str]:
    """便捷函数：检测用户输入是否属于闲聊/寒暄（兼容旧接口）"""
    return _get_service().detect_casual_chat(query)


def detect_legal_concepts(query: str) -> List[str]:
    """
    检测用户问题中包含的法律概念，返回对应的法律名称列表。
    用于在检索 query 中追加法律名称，提升检索精准度。

    Args:
        query: 用户问题文本

    Returns:
        匹配到的法律名称列表，如 ["反间谍法", "间谍"]
    """
    query_stripped = query.strip()
    if not query_stripped:
        return []

    matched_laws = []
    seen = set()
    # 按概念长度降序匹配，优先匹配更具体的概念
    sorted_concepts = sorted(_LEGAL_CONCEPT_MAP.keys(), key=len, reverse=True)
    for concept in sorted_concepts:
        if concept in query_stripped:
            for law_name in _LEGAL_CONCEPT_MAP[concept]:
                if law_name not in seen:
                    seen.add(law_name)
                    matched_laws.append(law_name)
            break  # 匹配到最具体的概念后停止

    return matched_laws


def detect_unified_intent(query: str, history: str = "") -> dict:
    """
    便捷函数：统一意图识别（闲聊 + 法律，合并为一次调用流程）。
    history 传入后 LLM 判定分支会结合历史消歧（如"好的"在讨论正事时不算闲聊）。

    Args:
        query: 用户问题文本
        history: 历史对话记录（可选，用于 LLM 综合判断上下文意图）

    Returns:
        result 包含 is_casual_chat 和 is_law 字段
    """
    return _get_service().detect_unified_intent(query, history)
