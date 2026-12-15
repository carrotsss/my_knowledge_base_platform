"""
meta/agent/nodes.py
===================
元数据生成 Agent 的节点函数。

包含：
  1. 16 个 Schema 元数据定义（分类 + 提取字段）
  2. Schema 分类提示词构建器（基于 SchemaMatchingPrompt + 工程化模板）
  3. 元数据提取提示词构建器（基于 MetadataExtractionPrompt + 工程化模板）
  4. LangGraph 节点函数：vlm_parse → classify_schema → extract_metadata → assemble_result
"""

import json
import logging
import os
import re
import time
from typing import Dict, Any, List, Optional, Tuple


from rag.llm_client import parse_file_with_vlm, call_llm
from .state import MetadataAgentState

logger = logging.getLogger(__name__)


# ===================== 【Schema 数据库配置（knowledge_stage）】 =====================
# 用于从 t_doc_schema / t_doc_schema_field 加载 Schema 定义和字段定义
# 替代原有的硬编码数据结构，实现提示词数据驱动

from sqlalchemy import create_engine as _sa_create_engine, text as _sa_text
from config.service_config import SCHEMA_DB_URL as _SCHEMA_DB_URL

_schema_engine = None
_schema_db_loaded = False


# ===================== 【字典库加载与字段-字典映射】 =====================
# 依据 t_dictionary.xlsx 字典库，提取元数据时字段值须使用字典 code

# 字段名 → 字典类型 映射（key 统一小写，与 _DICTIONARY_DATA 对应）
# 当提取提示词中出现这些字段时，自动注入对应字典的枚举值
# 包含所有 Classify 类型字段，确保提取值都经过字典校验
FIELD_DICT_MAPPING: Dict[str, str] = {
    # ---- NER+Dict / 共享字段 ----
    "commodity": "commodity",
    "industry": "industry",
    "geo": "geo",
    "business_domain": "business_domain",
    # ---- Research ----
    "research_type": "research_type",
    # ---- Policy ----
    "policy_doc_type": "policy_doc_type",
    "policy_domain": "policy_domain",
    # ---- Meeting ----
    "meeting_type": "meeting_type",
    "meeting_doc_type": "meeting_doc_type",
    "presentation_type": "presentation_type",
    # ---- PeriodicReport ----
    "frequency": "frequency",
    "report_scope": "report_scope",
    # ---- BusinessAnalysis ----
    "analysis_type": "analysis_type",
    # ---- Report ----
    "report_type": "report_type",
    "report_subject": "report_subject",
    "report_audience": "report_audience",
    # ---- TradingStrategy ----
    "strategy_type": "strategy_type",
    "direction": "direction",
    # ---- CustomerDocument ----
    "material_type": "material_type",          # CustomerDocument 用 material_type
    "customer_type": "customer_type",
    # ---- CustomerRiskDocument ----
    # material_type 在 CustomerRiskDocument 中映射到 material_type_risk
    # 通过 _SCHEMA_DICT_OVERRIDES 实现 per-schema 覆盖
    "risk_type": "risk_type",
    "risk_level": "risk_level",
    "severity": "risk_level",
    "due_diligence_type": "due_diligence_type",
    # ---- Project ----
    "project_knowledge_type": "project_knowledge_type",
    "phase": "phase",
    "project_type": "project_type",
    # ---- Guide ----
    "guide_type": "guide_type",
    # ---- InternalAudit ----
    "audit_type": "audit_type",
    # ---- HonorReport ----
    "honor_level": "honor_level",
    # ---- Records ----
    "record_type": "record_type",
    "record_status": "record_status",
    # ---- Risk ----
    "risk_knowledge_type": "risk_knowledge_type",
    # ---- Legal ----
    "legal_type": "legal_type",
    "legal_level": "legal_level",
    "legal_status": "legal_status",
    # ---- Core (共享字段) ----
    "knowledge_origin": "knowledge_origin",
    "visibility": "visibility",
}

# Per-Schema 字典类型覆盖：当同一字段名在不同 Schema 中对应不同字典时使用
# 格式: {schema_code: {field_name: dict_type}}
_SCHEMA_DICT_OVERRIDES: Dict[str, Dict[str, str]] = {
    "CustomerRiskDocument": {
        "material_type": "material_type_risk",  # 覆盖全局的 material_type → material_type
    },
}

# ===================== 【硬编码字典数据】 =====================
# 来源：t_dictionary.xlsx，已转为 Python 变量，不再依赖 Excel 文件读取
# 格式: {dict_type: [(code, display_name), ...]}
_DICTIONARY_DATA: Dict[str, List[Tuple[str, str]]] = {
    "commodity": [
        ("BLACK", "黑色"), ("NONFERROUS", "有色"), ("ENERGY_CHEM", "能源化工"),
        ("NEW_ENERGY", "新能源"), ("AGRICULTURE", "农产品"), ("OTHER", "其他"),
        ("IRON_ORE", "铁矿"), ("COKING_COAL", "焦煤"), ("COKE", "焦炭"),
        ("STEEL", "钢材"), ("COPPER", "铜"), ("ALUMINUM", "铝"),
        ("ZINC", "锌"), ("NICKEL", "镍"), ("CRUDE_OIL", "原油"),
        ("NATURAL_GAS", "天然气"), ("METHANOL", "甲醇"), ("PTA", "PTA"),
        ("LITHIUM", "锂"), ("COBALT", "钴"), ("NICKEL_SALT", "镍盐"),
        ("CORN", "玉米"), ("SOYBEAN", "大豆"), ("SUGAR", "白糖"),
        ("RUBBER", "橡胶"),
    ],
    "business_domain": [
        ("DOMESTIC_TRADE", "国内贸易"), ("INTL_TRADE", "国际贸易"),
        ("SUPPLY_CHAIN", "供应链集成"), ("LOGISTICS", "物流仓储"),
        ("MANUFACTURING", "生产加工"), ("DIGITAL_TECH", "数字科技"),
    ],
    "geo": [
        ("EAST_CHINA", "华东"), ("SE_ASIA", "东南亚"),
        ("SOUTH_AMERICA", "南美"), ("AFRICA", "非洲"),
        ("AUSTRALIA", "澳洲"), ("MIDDLE_EAST", "中东"),
        ("NORTH_AMERICA", "北美"), ("EUROPE", "欧洲"),
        ("CN", "中国"), ("ID", "印尼"), ("MY", "马来西亚"),
        ("VN", "越南"), ("CL", "智利"), ("BR", "巴西"),
        ("PE", "秘鲁"), ("CD", "刚果金"), ("JM", "牙买加"),
        ("ZA", "南非"), ("AU", "澳大利亚"), ("US", "美国"),
        ("AE", "阿联酋"),
    ],
    "port": [
        ("SHANGHAI", "上海港"), ("QINGDAO", "青岛港"),
        ("NINGBO", "宁波舟山港"), ("TIANJIN", "天津港"),
        ("SHENZHEN", "深圳港"), ("SINGAPORE", "新加坡港"),
        ("ROTTERDAM", "鹿特丹港"), ("HAMBURG", "汉堡港"),
    ],
    "research_type": [
        ("industry", "行业研究"), ("company", "企业研究"),
        ("market", "市场研究"), ("model", "模式研究"),
        ("topic", "专题研究"),
    ],
    "analysis_type": [
        ("business_analysis", "经营分析"), ("business_summary", "经营总结"),
        ("business_plan", "经营计划"), ("business_review", "经营复盘"),
    ],
    "meeting_type": [
        ("executive", "办公会"), ("topic", "专题会"),
        ("project", "项目会"), ("board", "董事会"),
        ("party", "党委会"), ("weekly", "周例会"),
        ("minutes", "纪要"),
    ],
    "meeting_doc_type": [
        ("material", "材料"), ("resolution", "决议"),
        ("agenda", "议程"),
    ],
    "risk_type": [
        ("credit", "信用风险"), ("market", "市场风险"),
        ("operational", "操作风险"), ("liquidity", "流动性风险"),
    ],
    "risk_level": [
        ("high", "高"), ("medium", "中"), ("low", "低"),
    ],
    "due_diligence_type": [
        ("first", "首次尽调"), ("periodic", "定期复查"),
        ("special", "专项尽调"),
    ],
    "guide_type": [
        ("training", "培训"), ("manual", "手册"),
        ("faq", "FAQ"), ("template", "模板"),
    ],
    "legal_type": [
        ("law", "法律"), ("regulation", "法规"),
        ("compliance", "合规指引"),
    ],
    "legal_level": [
        ("law", "法律"), ("administrative_regulation", "行政法规"),
        ("departmental_rule", "部门规章"), ("local_regulation", "地方性法规"),
        ("normative_document", "规范性文件"),
    ],
    "legal_status": [
        ("in_effect", "现行有效"), ("revised", "已修订"),
        ("repealed", "已废止"),
    ],
    "material_type": [
        ("credit_report", "资信报告"), ("financial_report", "财务报告"),
        ("visit_memo", "拜访纪要"), ("cooperation_plan", "合作方案"),
        ("customer_profile", "客商画像"), ("other", "其他"),
    ],
    "material_type_risk": [
        ("first_dd", "首次尽调"), ("periodic_review", "定期复查"),
        ("special_dd", "专项尽调"), ("risk_event", "风险事件报告"),
    ],
    "customer_type": [
        ("customer", "客户"), ("supplier", "供应商"),
        ("partner", "合作方"), ("financial_institution", "金融机构"),
    ],
    "report_scope": [
        ("macro", "宏观"), ("industry", "行业"),
        ("company", "企业"), ("global", "全球"),
        ("overseas", "海外"), ("domestic", "国内"),
    ],
    "industry": [
        ("nonferrous", "有色金属"), ("ferrous", "黑色金属"),
        ("energy", "能源"), ("chemical", "化工"),
        ("agriculture", "农产品"), ("new_energy", "新能源"),
        ("logistics", "物流"), ("finance", "金融"),
    ],
    "frequency": [
        ("daily", "日度"), ("weekly", "周度"),
        ("monthly", "月度"), ("quarterly", "季度"),
        ("yearly", "年度"),
    ],
    "knowledge_origin": [
        ("internal", "内部"), ("external", "外部"),
    ],
    "visibility": [
        ("public", "公开"), ("org", "组织范围"),
        ("org_role", "组织+角色"), ("role_only", "仅角色"),
    ],
}

# 缓存已加载的字典库
_DICT_CACHE: Optional[Dict[str, List[Tuple[str, str]]]] = None


def _load_dictionary_from_db() -> Optional[Dict[str, List[Tuple[str, str]]]]:
    """从 t_doc_schema_field_type 加载字典数据。

    Returns:
        成功且数据非空时返回 {dict_type: [(code, display_name), ...]}；
        连接失败或数据为空时返回 None，由调用方回退到硬编码默认值。
    """
    engine = _get_schema_engine()
    if engine is None:
        logger.warning(f"[metadata_agent] Schema 数据库引擎不可用，跳过字典库数据库加载")
        return None
    try:
        sql = ("SELECT dict_type, code, display_name "
               "FROM t_doc_schema_field_type "
               "WHERE status = 'ACTIVE' "
               "ORDER BY dict_type, sort_order")
        logger.info(f"[metadata_agent] 执行 SQL: {sql}")
        with engine.connect() as conn:
            rows = conn.execute(_sa_text(sql)).fetchall()
        logger.info(f"[metadata_agent] t_doc_schema_field_type 查询返回 {len(rows)} 行")
        if not rows:
            logger.warning(f"[metadata_agent] t_doc_schema_field_type 数据为空")
            return None
        result: Dict[str, List[Tuple[str, str]]] = {}
        for row in rows:
            dict_type = row[0]
            code = row[1]
            display_name = row[2] or ""
            if dict_type not in result:
                result[dict_type] = []
            result[dict_type].append((code, display_name))
        logger.info(f"[metadata_agent] 从数据库加载字典库: {len(result)} 个字典类型, "
                    f"共 {sum(len(v) for v in result.values())} 条记录")
        return result
    except Exception as e:
        logger.error(f"[metadata_agent] 从数据库加载字典库失败: {type(e).__name__}: {e}")
        return None


def load_dictionary() -> Dict[str, List[Tuple[str, str]]]:
    """返回字典数据：优先从数据库 t_doc_schema_field_type 加载，失败则回退到硬编码。"""
    global _DICT_CACHE
    if _DICT_CACHE is not None:
        return _DICT_CACHE

    # 优先从数据库加载
    db_dict = _load_dictionary_from_db()
    if db_dict:
        _DICT_CACHE = db_dict
        logger.info(f"[metadata_agent] 字典库已加载（数据库 t_doc_schema_field_type）: "
                    f"{len(db_dict)} 个字典类型, "
                    f"共 {sum(len(v) for v in db_dict.values())} 条记录")
        return _DICT_CACHE

    # 数据库不可用或为空，回退到硬编码
    _DICT_CACHE = _DICTIONARY_DATA
    logger.warning(f"[metadata_agent] 字典库回退到硬编码默认值: "
                   f"{len(_DICTIONARY_DATA)} 个字典类型, "
                   f"共 {sum(len(v) for v in _DICTIONARY_DATA.values())} 条记录")
    return _DICT_CACHE



def get_dict_values(dict_type: str) -> List[Tuple[str, str]]:
    """获取指定字典类型的 (code, display_name) 列表"""
    dictionary = load_dictionary()
    return dictionary.get(dict_type, [])


def format_dict_for_prompt(dict_type: str) -> str:
    """
    将字典值格式化为提示词中的枚举文本。

    示例输出: "COKING_COAL(焦煤), COKE(焦炭), IRON_ORE(铁矿), ..."
    """
    values = get_dict_values(dict_type)
    if not values:
        return f"（字典 {dict_type} 暂无数据）"
    return ", ".join(f"{code}({name})" for code, name in values)


# ===================== 【Schema 数据库加载（替代硬编码）】 =====================

def _get_schema_engine():
    """获取 Schema 数据库引擎（懒初始化）"""
    global _schema_engine
    if _schema_engine is None:
        try:
            logger.info(f"[metadata_agent] 创建 Schema 数据库引擎: "
                        f"url={_SCHEMA_DB_URL.split('@')[-1]}")  # 隐藏密码
            _schema_engine = _sa_create_engine(_SCHEMA_DB_URL, pool_pre_ping=True)
            logger.info(f"[metadata_agent] Schema 数据库引擎创建成功")
        except Exception as e:
            logger.warning(f"[metadata_agent] Schema 数据库连接失败: {e}")
    return _schema_engine


def _load_schema_metadata_from_db() -> Dict[str, Dict[str, str]]:
    """从 t_doc_schema 加载 Schema 元数据定义"""
    engine = _get_schema_engine()
    if engine is None:
        logger.warning(f"[metadata_agent] Schema 数据库引擎不可用，跳过 Schema 定义加载")
        return {}
    try:
        sql = ("SELECT schema_code, name, semantic_definition, typical_content "
               "FROM t_doc_schema WHERE status='ACTIVE' ORDER BY priority")
        logger.info(f"[metadata_agent] 执行 SQL: {sql}")
        with engine.connect() as conn:
            rows = conn.execute(_sa_text(sql)).fetchall()
        logger.info(f"[metadata_agent] t_doc_schema 查询返回 {len(rows)} 行")
        result = {}
        for row in rows:
            result[row[0]] = {
                "name": row[1],
                "definition": row[2] or "",
                "typical": row[3] or "",
            }
            logger.info(f"[metadata_agent]   Schema: {row[0]}({row[1]})")
        logger.info(f"[metadata_agent] 从数据库加载 {len(result)} 个 Schema 定义")
        return result
    except Exception as e:
        logger.error(f"[metadata_agent] 加载 Schema 定义失败: {type(e).__name__}: {e}")
        return {}


def _load_fields_from_db() -> Tuple[List[tuple], Dict[str, list]]:
    """从 t_doc_schema_field 加载字段定义，返回 (core_fields, schema_fields)"""
    engine = _get_schema_engine()
    if engine is None:
        logger.warning(f"[metadata_agent] Schema 数据库引擎不可用，跳过字段定义加载")
        return [], {}
    try:
        sql = ("SELECT f.field_code, f.required_flag, f.multi_flag, "
               "f.ai_extraction_method, f.field_definition, f.extraction_hint, "
               "f.namespace_prefix, f.sort_no, s.schema_code "
               "FROM t_doc_schema_field f "
               "JOIN t_doc_schema s ON f.schema_id = s.id "
               "WHERE f.status = 'ACTIVE' "
               "ORDER BY f.namespace_prefix, f.sort_no")
        logger.info(f"[metadata_agent] 执行 SQL: {sql}")
        with engine.connect() as conn:
            rows = conn.execute(_sa_text(sql)).fetchall()
        logger.info(f"[metadata_agent] t_doc_schema_field 查询返回 {len(rows)} 行")

        core_fields: List[tuple] = []
        schema_fields: Dict[str, list] = {}
        skipped_count = 0

        for row in rows:
            field_code = row[0]
            required = "是" if row[1] else "否"
            multi = "是" if row[2] else "否"
            method = row[3] or ""
            definition = row[4] or ""
            hint = row[5] or ""
            ns_prefix = row[6] or ""
            schema_code = row[8]

            # 跳过系统自动填充字段
            if method == "None" or method == "":
                skipped_count += 1
                continue

            field_tuple = (field_code, required, multi, method, definition, hint)

            if ns_prefix == "core":
                core_fields.append(field_tuple)
                logger.info(f"[metadata_agent]   core 字段: {field_code} "
                            f"(required={required}, multi={multi}, method={method})")
            else:
                if schema_code not in schema_fields:
                    schema_fields[schema_code] = []
                schema_fields[schema_code].append(field_tuple)
                logger.info(f"[metadata_agent]   {schema_code}.{field_code} "
                            f"(required={required}, multi={multi}, method={method})")

        logger.info(f"[metadata_agent] 从数据库加载字段定义: "
                    f"core={len(core_fields)}, "
                    f"schema={sum(len(v) for v in schema_fields.values())} 个专属字段, "
                    f"跳过系统字段={skipped_count}")
        return core_fields, schema_fields

    except Exception as e:
        logger.error(f"[metadata_agent] 加载字段定义失败: {type(e).__name__}: {e}")
        return [], {}


def _init_from_db():
    """
    从数据库初始化 Schema 定义和字段定义。

    仅首次调用时执行；成功后替换全局数据结构。
    失败时保留硬编码默认值作为降级方案。
    """
    global SCHEMA_METADATA, CORE_EXTRACTION_FIELDS, SCHEMA_EXTRACTION_FIELDS
    global SCHEMA_NAMESPACE, _SCHEMA_CODE_LOOKUP, _schema_db_loaded

    if _schema_db_loaded:
        logger.info(f"[metadata_agent] Schema 数据库已加载过，跳过重复初始化")
        return
    _schema_db_loaded = True
    logger.info(f"[metadata_agent] ====== 开始从数据库加载 Schema 定义 ======")

    # 1. 加载 Schema 元数据
    db_meta = _load_schema_metadata_from_db()
    if db_meta:
        SCHEMA_METADATA = db_meta
        # 重建 namespace 映射和查找表
        SCHEMA_NAMESPACE = {
            code: code.lower() for code in SCHEMA_METADATA
        }
        _SCHEMA_CODE_LOOKUP = {
            code.lower(): code for code in SCHEMA_METADATA
        }
        logger.info(f"[metadata_agent] SCHEMA_METADATA 已替换为数据库数据, "
                    f"schema_codes={list(SCHEMA_METADATA.keys())}")
    else:
        logger.warning(f"[metadata_agent] 数据库 Schema 为空，保留硬编码默认值")

    # 2. 加载字段定义
    core_fields, schema_fields = _load_fields_from_db()
    if core_fields:
        CORE_EXTRACTION_FIELDS = core_fields
        logger.info(f"[metadata_agent] CORE_EXTRACTION_FIELDS 已替换为数据库数据, "
                    f"fields={[f[0] for f in core_fields]}")
    else:
        logger.warning(f"[metadata_agent] 数据库 core 字段为空，保留硬编码默认值")
    if schema_fields:
        SCHEMA_EXTRACTION_FIELDS = schema_fields
        logger.info(f"[metadata_agent] SCHEMA_EXTRACTION_FIELDS 已替换为数据库数据, "
                    f"schemas={list(schema_fields.keys())}")
    else:
        logger.warning(f"[metadata_agent] 数据库 schema 字段为空，保留硬编码默认值")

    logger.info(f"[metadata_agent] ====== Schema 数据库加载完成 ======")


def _build_display_to_code_map(dict_type: str) -> Dict[str, str]:
    """
    构建 display_name → code 的反查映射。

    用于后处理：当 LLM 返回了中文 display_name 而非英文 code 时，
    通过此映射自动替换为对应的 code。

    Returns:
        {display_name: code} 字典，大小写不敏感
    """
    values = get_dict_values(dict_type)
    # 排除 code == name 的自映射条目（数据库中中文 display_name 被当作 code 存入的重复记录），
    # 确保 display_name 始终映射到英文 code，而非自身。
    return {name.lower(): code for code, name in values if name and code.lower() != name.lower()}


def _normalize_dict_values_in_metadata(
    metadata: Dict[str, Any],
    field_dict_mapping: Dict[str, str],
    label: str = "",
) -> Dict[str, Any]:
    """
    对元数据字典中的字典字段值做 display_name → code 反查替换。

    遍历 metadata 中的每个字段，如果该字段在 field_dict_mapping 中有对应的字典类型，
    则检查其值是否为 display_name（中文），若是则替换为对应的 code（英文）。

    支持单值（str）和多值（list）字段。

    Args:
        metadata: 元数据字典（core_metadata 或 schema_metadata）
        field_dict_mapping: 字段名 → 字典类型 的映射
        label: 日志标签（用于区分 core / schema）

    Returns:
        替换后的元数据字典（原地修改）
    """
    if not metadata:
        return metadata

    for field_name, value in list(metadata.items()):
        if field_name not in field_dict_mapping:
            continue
        if value is None:
            continue

        dict_type = field_dict_mapping[field_name]
        display_to_code = _build_display_to_code_map(dict_type)
        if not display_to_code:
            continue

        if isinstance(value, list):
            # 多值字段
            new_list = []
            for item in value:
                if isinstance(item, str):
                    code = display_to_code.get(item.lower())
                    if code and code != item:
                        logger.info(f"[metadata_agent] 字典反查{label}: "
                                    f"{field_name}.{item} → {code}")
                        new_list.append(code)
                    else:
                        new_list.append(item)
                else:
                    new_list.append(item)
            metadata[field_name] = new_list
        elif isinstance(value, str):
            code = display_to_code.get(value.lower())
            if code and code != value:
                logger.info(f"[metadata_agent] 字典反查{label}: "
                            f"{field_name}.{value} → {code}")
                metadata[field_name] = code

    return metadata


def _collect_dict_miss_candidates(
    metadata: Dict[str, Any],
    field_dict_mapping: Dict[str, str],
) -> List[Dict[str, str]]:
    """
    检查元数据中字典字段的值是否命中字典，未命中的收集为 candidates。

    在反查后处理之后调用：如果字段值仍不是有效的字典 code，
    则将其作为候选值记录，方便后续人工校对或字典扩充。

    Args:
        metadata: 元数据字典（core_metadata 或 schema_metadata）
        field_dict_mapping: 字段名 → 字典类型 的映射

    Returns:
        [{"field": "字段名", "value": "未命中的原值"}, ...]
    """
    if not metadata:
        return []

    miss_list: List[Dict[str, str]] = []

    for field_name, value in metadata.items():
        if field_name not in field_dict_mapping:
            continue
        if value is None:
            continue

        dict_type = field_dict_mapping[field_name]
        dict_entries = get_dict_values(dict_type)
        # 字典表中没有该 dict_type 的任何记录 → 跳过，不报 candidate
        # 只有 dict_type 存在但值未命中任何 code/display_name 时才收集
        if not dict_entries:
            logger.info(f"[metadata_agent] 字典类型 '{dict_type}' 无数据，跳过字段 '{field_name}' 的候选检查")
            continue
        # 构建 code 集合（只包含英文 code，排除数据库中中文 display_name 被当作 code 存入的重复记录）
        valid_codes = {code for code, name in dict_entries if code.lower() != (name or "").lower()}

        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item not in valid_codes:
                    miss_list.append({"field": field_name, "value": item})
        elif isinstance(value, str):
            if value not in valid_codes:
                miss_list.append({"field": field_name, "value": value})

    return miss_list


# ===================== 【16 个 Schema 元数据定义】 =====================
# 依据《Schema匹配提示词-SchemaMatchingPrompt.md》

SCHEMA_METADATA: Dict[str, Dict[str, str]] = {
    "Research": {
        "name": "研究分析",
        "definition": "围绕行业、市场、品种、企业、政策、商业模式、产业链、ESG 等对象形成的研究类知识。核心回答\"这个研究对象怎么样、未来怎么看\"。对象是行业/市场/品种/企业/政策/商业模式，不是单一客商，也不是固定周期连续跟踪的系列报告。",
        "typical": "行业研究报告、企业研究、市场分析、商业模式/贸易模式研究、政策解读、产业链研究、ESG双碳研究、战略规划、五年规划、年度计划、上市公司年报、竞争对手分析、咨询报告。",
    },
    "Policy": {
        "name": "制度规范",
        "definition": "围绕公司规章制度、管理办法、规范标准形成的知识。核心回答\"公司要求怎么做、什么能做、什么不能做\"。是内部规则约束，不是外部法规或操作方法。",
        "typical": "制度、办法、实施细则、规范、标准、规定、通知、公告、法律审核规则。",
    },
    "Meeting": {
        "name": "会议知识",
        "definition": "围绕某次会议形成的知识。核心回答\"会议讨论了什么、决定了什么、谁负责什么\"。依附于一次具体会议。",
        "typical": "会议纪要、会议议程、会议材料、会议决议、行动项、董事会材料。",
    },
    "PeriodicReport": {
        "name": "周期报告",
        "definition": "按固定周期定期发布的数据/信息跟踪形成的知识。核心回答\"最近一段时间发生了什么变化\"。特征是有系列名称、期号、周期频率、报告范围。",
        "typical": "日度/周报/月报/季报/半年报/年报，如\"铜市场周报第30期\"。",
    },
    "BusinessAnalysis": {
        "name": "经营分析",
        "definition": "围绕公司自身经营状况形成的分析知识。核心回答\"公司经营怎么样\"。对象是公司自身经营指标，不是行业研究或客商分析。",
        "typical": "经营分析报告、经营总结、经营计划、经营复盘、经营快报、财务报告、预算、决算。",
    },
    "Report": {
        "name": "报告与披露",
        "definition": "因监管、股东、上级单位或其他特定对象的正式报送、披露或履责要求而形成的知识。核心不是\"长得像报告\"，而是\"为什么被生产出来\"。",
        "typical": "党建报告、党务总结、述职报告、国资监管报告、ESG 报告、社会责任报告。",
    },
    "TradingStrategy": {
        "name": "交易策略/套保",
        "definition": "围绕具体品种的交易决策、策略、执行经验和复盘形成的知识。核心回答\"这个品种怎么套保、这笔交易怎么复盘、为什么这么决策\"。是交易决策层的知识，不是记录事实或经营分析。",
        "typical": "套保方案、保值策略、交易复盘。",
    },
    "CustomerDocument": {
        "name": "客商材料",
        "definition": "围绕单一客商的常规材料形成的知识，核心维度是材料类型（资信报告、财务报告、拜访纪要、合作方案、客商画像）。信用等级、授信额度、财务指标等动态值不入元数据，留在正文。",
        "typical": "资信报告、财务报告、拜访纪要、合作方案、客商画像。",
    },
    "CustomerRiskDocument": {
        "name": "客商尽调/风险材料",
        "definition": "围绕单一客商的尽调与风险类敏感材料形成的知识。核心回答\"这个客户的真实情况如何、有什么风险、结论与处置是什么\"。权限敏感，默认不进公开检索。",
        "typical": "首次尽调、定期复查、专项尽调、风险事件报告。",
    },
    "Project": {
        "name": "项目知识",
        "definition": "围绕某个项目全生命周期形成的知识。核心回答\"项目方案是什么、进展如何、经验教训是什么\"。是项目交付，不是内部审计。",
        "typical": "项目立项方案、项目进展报告、项目总结、项目复盘、项目风险评估。",
    },
    "Guide": {
        "name": "培训与操作指导",
        "definition": "面向某类角色或系统操作的指导性知识。核心回答\"怎么用、怎么做\"。是操作方法，不是规则约束。",
        "typical": "培训课件、操作手册、FAQ、使用指南、操作流程、模板（含合同模板）。",
    },
    "InternalAudit": {
        "name": "内审",
        "definition": "围绕内部审计形成的知识。核心回答\"审计发现了什么、怎么整改\"。是审计治理，不是普通项目或风险案例。",
        "typical": "审计计划、审计方案、工作底稿、审计报告、整改方案、整改跟踪记录。",
    },
    "HonorReport": {
        "name": "荣誉报道",
        "definition": "围绕公司获得的奖项、表彰、荣誉形成的知识。核心回答\"公司获得了什么荣誉\"。是关于公司自身的获奖。",
        "typical": "奖项获奖记录、表彰信息、荣誉报道、荣誉证书、媒体/行业协会表彰报道。",
    },
    "Records": {
        "name": "记录/台账/单证",
        "definition": "记录业务事实、业务行为或业务凭证的知识。核心价值在于保存\"发生了什么\"的可追溯事实，而不是对事实进行分析、评价或指导。",
        "typical": "台账、点检/维护/质检/检验记录、库存/出入库记录、交易/持仓/结算记录、报关单、商检报告、原产地证、信用证、保函、提单、仓单、物流单据、合同、财务报表。",
    },
    "Risk": {
        "name": "风险知识",
        "definition": "围绕风险事件、风险因素、风险案例形成的公司层面通用风险知识。核心回答\"有什么风险、怎么防范\"。不是单一客商的风险，也不是法律法规。",
        "typical": "风险案例、风险提示、风险清单、风险事件记录、风险分析。",
    },
    "Legal": {
        "name": "法律合规",
        "definition": "本身属于外部法律、法规、监管规则等具有法律或监管效力的外部规范。核心回答\"法律依据是什么、监管要求是什么\"。判别标准不是\"与法律有关\"，而是\"本身是外部法律/监管规范\"；内部制度归 Policy，法律业务操作归 Guide。",
        "typical": "法律、行政法规、部门规章、地方性法规、规范性文件、监管规则、合规指引、海关法规。",
    },
}


# ===================== 【共享字段（core）提取定义】 =====================
# 格式与 SCHEMA_EXTRACTION_FIELDS 一致:
# (field_name, required, multi, method, definition, hint)

CORE_EXTRACTION_FIELDS: List[tuple] = [
    ("title",                "是", "否", "Summary",   "知识资产标题", "忠实概括文档内容，不是文件名或文号。优先取正文标题；缺失时从正文概括一句。"),
    ("summary",              "否", "否", "Summary",   "正文自动摘要", "含对象、结论、依据、建议，200 字内。"),
    ("knowledge_origin",     "是", "否", "Classify",  "知识来源：内部/外部（internal/external）", "公司署名/内部文号=internal；国家/外部机构=external；无法判断默认 internal。"),
    ("tags",                 "否", "否", "Classify",  "受控标签", "2-5 个主题标签。"),
    ("document_no",          "否", "否", "NER+Free",  "文号/编号", "匹配“〔〕号/第X号/编号：”。"),
    ("author",               "否", "否", "NER+Free",  "原始创作者", "取署名行；无则 null。"),
    ("entity_references",    "否", "否", "NER+Dict",  "关联业务实体", "只抽核心对象实体，最多 5 个。"),
    ("dimension_references", "否", "否", "NER+Dict",  "关联分类维度", "只抽有分析意义的维度，最多 5 个。"),
    ("business_domain",      "否", "否", "Classify",  "业务领域", "国内贸易/国际贸易/供应链集成/物流仓储/生产加工/数字科技。"),
    ("visibility",           "是", "否", "Classify",  "可见范围", "公开/组织范围/组织+角色/仅角色。默认“组织范围”。"),
]


# ===================== 【16 个 Schema 提取字段定义】 =====================
# 依据《元数据提取提示词-MetadataExtractionPrompt.md》
# 格式: field_name | 必填 | 多值 | 抽取方式 | 字段定义 | 抽取提示

SCHEMA_EXTRACTION_FIELDS: Dict[str, list] = {
    "Research": [
        ("research_type", "是", "否", "Classify", "研究类型", "行业/产业链=行业研究；单一企业=企业研究；供需价格=市场分析；取主类型。"),
        ("issuing_institution", "否", "否", "NER+Dict", "发布机构", "命中机构名册，不等于作者。取封面/落款机构；无则 null。"),
        ("industry", "否", "否", "NER+Dict", "行业分类", "命中 Industry 字典。从研究对象反推；只取展开分析的行业。"),
        ("geo", "否", "是", "NER+Dict", "研究覆盖的地理范围", "最多 5 个。只抽被分析区域，全球=global，去重。"),
        ("commodity", "否", "是", "NER+Dict", "研究品种", "命中 Commodity 字典，最多 5 个。核心品种必抽，去重。"),
        ("company", "否", "是", "NER+Dict", "被研究企业", "多值最多 5 个。只抽有实质分析的企业，保留全称。"),
        ("theme", "否", "否", "NER+Free", "研究主题", "一句话，比标题更聚焦问题。提炼\"对象+问题\"，30 字内。"),
        ("publish_date", "否", "否", "NER+日期校验", "报告发布日期", "取封面/页脚日期；无则 null。"),
    ],
    "Policy": [
        ("policy_doc_type", "是", "否", "Classify", "制度类型", "制度/办法/规范/标准/通知。从标题与措辞判断。"),
        ("policy_domain", "是", "否", "Classify", "制度管理领域", "取主领域，跨领域取先出现且篇幅最大的。"),
        ("issuing_org", "是", "否", "NER+Dict", "发布单位", "命中组织名册。取落款/文头发布单位；不是解释部门。"),
        ("interpret_dept", "否", "否", "NER+Dict", "解释部门", "来自\"由XX负责解释\"。取解释条款部门；无则 null。"),
        ("publish_date", "是", "否", "NER+日期校验", "制度发布日期", "取发布/印发日期。"),
        ("effective_date", "是", "否", "NER+日期校验", "制度生效日期", "取\"自X日起施行\"。"),
        ("expiry_date", "否", "否", "NER+日期校验", "制度失效日期", "无明确约定不抽。取\"有效期至\"。"),
        ("related_policy", "否", "否", "NER+Free", "关联制度名", "最多 3 个。取《》引用制度名。"),
    ],
    "Meeting": [
        ("meeting_type", "是", "否", "Classify", "会议类型", "从标题\"XX会\"判断，取主会议。"),
        ("meeting_date", "是", "否", "NER+日期校验", "会议召开日期", "取标题/正文日期；无则 null。"),
        ("meeting_org", "否", "否", "NER+Dict", "召开部门", "命中组织名册。从\"由XX组织召开\"抽取。"),
        ("participants", "否", "是", "NER+Dict", "参会人员", "人名册校验，最多 10 个。取参会/出席章节，去重。"),
        ("agenda", "否", "是", "NER+Free", "议题列表", "最多 5 条。取议题章节，一条一句。"),
        ("meeting_doc_type", "是", "否", "Classify", "会议文档类型", "纪要/材料/决议/议程。记录过程=纪要，汇报=材料，表决=决议，安排=议程。"),
        ("presentation_type", "否", "否", "Classify", "汇报类型", "汇报材料必填。经营数据=经营汇报，专题=专题汇报。"),
        ("speaker", "否", "否", "NER+Dict", "汇报人", "人名册校验。取\"汇报人\"；不是主持人。"),
        ("decision_items", "否", "是", "NER+Free", "决议事项", "最多 5 条，含责任/时限。取\"会议决定/决议\"段落。"),
    ],
    "PeriodicReport": [
        ("series_name", "是", "否", "NER+Free", "报告系列名", "取标题系列前缀，去期号。"),
        ("issue_no", "是", "否", "NER+Free", "期号", "取\"第X期\"。"),
        ("frequency", "是", "否", "Classify", "周期", "日度/周度/月度/季度/年度。从系列名判断。"),
        ("report_scope", "是", "否", "Classify", "范围", "宏观/行业/企业/全球/海外/国内。从标题与内容判断，最多 3 个。"),
        ("period_start", "是", "否", "NER+日期校验", "覆盖期间起始", "取\"本期X日起\"。"),
        ("period_end", "是", "否", "NER+日期校验", "覆盖期间截止", "取\"至X日\"。"),
        ("commodity", "否", "是", "NER+Dict", "品种", "命中 Commodity 字典，最多 5 个。"),
        ("industry", "否", "是", "NER+Dict", "行业", "最多 5 个。"),
        ("geo", "否", "是", "NER+Dict", "地理范围", "最多 5 个。"),
    ],
    "BusinessAnalysis": [
        ("analysis_type", "是", "否", "Classify", "分析类型", "经营分析/总结/计划/复盘/财务报告/预算/决算。从标题判断，看回顾还是前瞻。"),
        ("analysis_object", "否", "否", "NER+Dict", "分析对象", "公司整体/子公司/部门。取\"对XX经营情况分析\"；无则默认公司整体。"),
        ("period", "是", "否", "Classify", "分析期间", "取标题/首段期间，规范化为 2026Q1 口径。"),
        ("commodity", "否", "是", "NER+Dict", "品种", "从经营板块维度抽取。"),
        ("geo", "否", "是", "NER+Dict", "地理", "从区域维度抽取。"),
    ],
    "Report": [
        ("report_type", "是", "否", "Classify", "报告类型", "党建/党务总结/述职/国资监管/ESG/社会责任。从标题判断。"),
        ("report_period", "是", "否", "NER+Free", "报告期间", "统一为\"2025年度\"口径。"),
        ("report_subject", "是", "否", "Classify", "报告主体", "党委/个人/公司。从落款判断。"),
        ("report_audience", "是", "否", "Classify", "报送对象", "党内/国资委/外部公众。从报送要求判断。"),
        ("disclosure_standard", "否", "否", "Classify", "披露标准", "ESG 可选。取明确引用的标准编号。"),
    ],
    "TradingStrategy": [
        ("strategy_type", "是", "否", "Classify", "套保类型", "套保方案/保值策略/交易复盘。含\"复盘\"=复盘；方案含执行步骤，策略含原则。"),
        ("direction", "否", "否", "Classify", "套保方向", "买入/卖出/双向。取明确表述，无则 null。"),
        ("quantity", "否", "否", "NER+Free", "数量", "保留单位。"),
        ("ratio", "否", "否", "NER+Free", "比例", "保留百分号。"),
        ("period", "否", "否", "NER+Free", "期间", ""),
        ("pnl", "否", "否", "NER+Free", "已实现盈亏", "非复盘不抽；保留正负号。"),
    ],
    "CustomerDocument": [
        ("customer_name", "是", "否", "NER+Dict", "客商名称", "命中客商名册。取主客商，与名册标准名对齐。"),
        ("material_type", "是", "否", "Classify", "材料类型", "资信报告/财务报告/拜访纪要/合作方案/客商画像。从标题判断材料性质。"),
        ("material_date", "是", "否", "NER+日期校验", "材料日期", "报告日/拜访日。从落款/标题取。"),
        ("conclusion", "否", "否", "Classify", "材料结论", "随 material_type 联动枚举。只取结论段；动态值不入。"),
        ("key_findings", "否", "否", "Summary", "材料要点", "3-5 条。从结论与要点章节概括。"),
        ("customer_type", "否", "否", "Classify", "客商类型", "客户/供应商/合作方/金融机构。从业务关系判断。"),
        ("participants", "否", "是", "NER+Dict", "拜访参与人员", "人名册。取参与人员章节，去重。"),
    ],
    "CustomerRiskDocument": [
        ("customer_name", "是", "否", "NER+Dict", "客商名称", "尽调/风险材料指向的客商。取主客商；匿名保留原文并映射名册。"),
        ("material_type", "是", "否", "Classify", "材料类型", "首次尽调/定期复查/专项尽调/风险事件报告。从标题与正文目的判断。"),
        ("material_date", "是", "否", "NER+日期校验", "材料日期", "尽调日或风险发生日。尽调取落款，风险取发生/通报日。"),
        ("conclusion", "否", "否", "Classify", "尽调/风险结论", "尽调取\"建议合作…\"；风险取\"高/中/低风险\"。"),
        ("key_findings", "否", "否", "Summary", "主要发现/风险描述", "从\"主要发现/风险情况\"概括。"),
        ("risk_type", "否", "否", "Classify", "风险类型", "风险事件必填。从风险定性判断。"),
        ("mitigation", "否", "否", "Summary", "风险应对措施", "从\"应对措施\"章节抽取。"),
        ("next_steps", "否", "否", "Summary", "尽调后续行动", "从\"后续行动\"章节抽取。"),
        ("participants", "否", "是", "NER+Dict", "尽调参与人员", "人名册。取\"尽调小组\"，去重。"),
    ],
    "Project": [
        ("project_knowledge_type", "是", "否", "Classify", "方案类型", "方案/总结/复盘/风险评估。从标题与结构判断。"),
        ("phase", "否", "否", "Classify", "项目阶段", "从项目状态章节判断。"),
        ("project_type", "否", "否", "Classify", "项目类型", "投资/信息系统/工程/其他。从立项性质判断；审计归 InternalAudit。"),
    ],
    "Guide": [
        ("guide_type", "是", "否", "Classify", "指导类型", "培训/手册/FAQ/模板。讲解=培训，操作说明=手册，问答=FAQ，可填表单=模板。"),
        ("training_topic", "否", "否", "NER+Free", "培训主题", "取标题/议程主题，去掉\"培训\"泛称。"),
        ("applicable_role", "否", "否", "NER+Free", "适用角色", "取\"适用对象\"章节。"),
        ("system", "否", "否", "NER+Dict", "关联系统", "命中系统名册。只取正文明确操作的系统，最多 3 个。"),
        ("module", "否", "否", "NER+Free", "系统模块", "取章节标题；无则 null。"),
        ("business_process", "否", "否", "NER+Free", "模板关联流程", "取模板说明/适用范围。"),
    ],
    "InternalAudit": [
        ("audit_object", "是", "否", "NER+Free", "被审计主体", "取\"审计对象\"章节。"),
        ("audit_period", "是", "否", "NER+Free", "审计期间", "取起止口径。"),
        ("audit_type", "是", "否", "Classify", "审计类型", "财务/合规/专项审计/巡视巡察。从标题与依据判断。"),
        ("audit_conclusion", "否", "否", "Classify", "审计总体结论", "只取总体结论。"),
    ],
    "HonorReport": [
        ("award_issuer", "是", "否", "NER+Dict", "奖项颁布方", "命中机构名册。取证书/公告落款机构。"),
        ("awardee", "是", "否", "NER+Dict", "获奖主体", "最多 3 个。取实际获奖主体。"),
        ("honor_info", "否", "否", "Summary", "表彰内容", "一句话。格式\"获评X（理由）\"，40 字内。"),
        ("report_source", "否", "否", "NER+Free", "报道来源", "取首发/官方渠道。"),
        ("award_time", "否", "否", "NER+日期校验", "获奖/报道时间", "优先获奖日期。"),
        ("honor_level", "否", "否", "Classify", "荣誉级别", "国家级/省市级/行业级/集团级。从颁奖机构层级判断。"),
        ("related_business_line", "否", "否", "NER+Dict", "关联业务线", "从获奖理由判断。"),
    ],
    "Records": [
        ("record_type", "是", "否", "Classify", "记录/单证类型", "从单据标题/表头判断；财务报表归本 Schema。"),
        ("record_date", "是", "否", "NER+日期校验", "单据日期", "签发/业务发生日期。取签发/申报/成交日期。"),
        ("effective_date", "否", "否", "NER+日期校验", "合同生效日期", "取合同条款明确约定。"),
        ("expiry_date", "否", "否", "NER+日期校验", "合同失效日期", "取合同条款明确约定。"),
        ("reference_no", "否", "否", "NER+Free", "单证号/台账号", "取编号栏完整编号。"),
        ("amount", "否", "否", "NER+Free", "金额", "保留币种/单位。"),
        ("quantity", "否", "否", "NER+Free", "数量", "保留单位。"),
        ("record_status", "否", "否", "Classify", "单据状态", "有效/已核销/已归档。取单据状态栏。"),
    ],
    "Risk": [
        ("risk_knowledge_type", "是", "否", "Classify", "风险知识类型", "案例/提示/清单/分析。从标题与结构判断。"),
        ("risk_type", "是", "否", "Classify", "风险类型", "信用/市场/操作/流动性风险。从定性章节判断，取主类型。"),
        ("severity", "是", "否", "Classify", "严重程度", "高/中/低。取明确评级；推断须标注。"),
        ("risk_description", "否", "否", "Summary", "风险情况描述", "含触发、表现、影响；不含处置。"),
        ("loss_amount", "否", "否", "NER+Free", "损失金额", "案例已发生损失。只取已发生金额，不取预估。"),
        ("business_unit", "否", "否", "NER+Free", "所属业务单元", "取责任/所属单元。"),
    ],
    "Legal": [
        ("legal_type", "是", "否", "Classify", "法律类型", "法律/法规/合规指引。从名称与发布机关判断。"),
        ("legal_level", "是", "否", "Classify", "法律层级", "法律/行政法规/部门规章/地方性法规/规范性文件。从发布机关与名称后缀判断。"),
        ("legal_status", "是", "否", "Classify", "法律状态", "现行有效/已修订/已废止。未声明一律\"现行有效\"，不自行推断废止。"),
        ("applicable_jurisdiction", "是", "否", "Classify", "适用司法管辖区", "从适用范围条款判断。"),
        ("issuing_authority", "否", "否", "NER+Dict", "发布机关", "命中机构名册。取落款全称。"),
        ("industry", "否", "否", "NER+Dict", "适用行业", "明确写明才抽。"),
        ("effective_date", "是", "否", "NER+日期校验", "施行日期", "必抽。"),
        ("expiry_date", "否", "否", "NER+日期校验", "废止日期", "明确才抽。"),
    ],
}

# Schema code → namespace 映射
SCHEMA_NAMESPACE: Dict[str, str] = {
    "Research": "research",
    "Policy": "policy",
    "Meeting": "meeting",
    "PeriodicReport": "periodic_report",
    "BusinessAnalysis": "business_analysis",
    "Report": "report",
    "TradingStrategy": "trading_strategy",
    "CustomerDocument": "customer_document",
    "CustomerRiskDocument": "customer_risk_document",
    "Project": "project",
    "Guide": "guide",
    "InternalAudit": "internal_audit",
    "HonorReport": "honor_report",
    "Records": "records",
    "Risk": "risk",
    "Legal": "legal",
}

# 大小写不敏感查找表：lowercase → PascalCase
_SCHEMA_CODE_LOOKUP: Dict[str, str] = {
    code.lower(): code for code in SCHEMA_METADATA
}


def _normalize_schema_code(code: str) -> str:
    """
    将 LLM 返回的 schema_code 规范化为 SCHEMA_METADATA 中的 PascalCase key。

    支持大小写不敏感匹配：
      - "guide" / "Guide" / "GUIDE" → "Guide"
      - "project" / "Project" → "Project"
      - 无法匹配时原样返回
    """
    if not code:
        return code
    return _SCHEMA_CODE_LOOKUP.get(code.lower(), code)


# ===================== 【提示词构建器】 =====================

def _build_schema_list_text() -> str:
    """构建 Schema 清单文本（用于分类提示词）"""
    _init_from_db()
    parts = []
    for i, (code, meta) in enumerate(SCHEMA_METADATA.items(), 1):
        parts.append(
            f"### S{i} {code}（{meta['name']}）\n\n"
            f"**知识定义**：{meta['definition']}\n\n"
            f"**典型内容**：{meta['typical']}"
        )
    return "\n\n".join(parts)


def _fetch_category_config() -> List[dict]:
    """
    从 category_config 表获取所有启用的目录分类（用于目录分类候选）。

    Returns:
        [{"id": 1, "parent_id": None, "category_name": "...", "level": 1}, ...]
    """
    engine = _get_schema_engine()
    sql = _sa_text("""
        SELECT id, parent_id, category_code, category_name, level
        FROM category_config
        WHERE status = 1
        ORDER BY level, sort_order, id
    """)
    with engine.connect() as conn:
        result = conn.execute(sql)
        rows = result.fetchall()

    categories = []
    for row in rows:
        categories.append({
            "id": row[0],
            "parent_id": row[1],
            "category_code": row[2],
            "category_name": row[3],
            "level": row[4],
        })

    logger.info(f"[metadata_agent] 从 category_config 获取到 {len(categories)} 个目录分类")
    return categories


def _build_category_dir_text(categories: List[dict]) -> str:
    """构建层级目录描述文本"""
    cat_by_level: Dict[int, List[str]] = {}
    for cat in categories:
        level = cat["level"]
        if level not in cat_by_level:
            cat_by_level[level] = []
        cat_by_level[level].append(cat["category_name"])

    level1_cats = cat_by_level.get(1, [])
    level2_map: Dict[str, List[str]] = {}
    for cat in categories:
        if cat["level"] == 2 and cat.get("parent_id"):
            parent = next((c for c in categories if c["id"] == cat["parent_id"]), None)
            if parent:
                parent_name = parent["category_name"]
                if parent_name not in level2_map:
                    level2_map[parent_name] = []
                level2_map[parent_name].append(cat["category_name"])

    dir_text_parts = []
    for l1_name in level1_cats:
        dir_text_parts.append(f"  {l1_name}")
        if l1_name in level2_map:
            for l2_name in level2_map[l1_name]:
                dir_text_parts.append(f"    ├── {l2_name}")
    return "\n".join(dir_text_parts)


def _match_category_name(name: str, categories: List[dict]) -> Optional[dict]:
    """精确 + 模糊匹配目录分类"""
    if not name:
        return None
    name_map = {c["category_name"]: c for c in categories}
    if name in name_map:
        return name_map[name]
    for cat_name, cat in name_map.items():
        if name and (name in cat_name or cat_name in name):
            return cat
    return None


def build_classification_prompt(file_name: str, document_text: str, categories: List[dict] = None) -> str:
    """
    构建 Schema 分类提示词。

    基于《Schema匹配提示词-工程化模板.md》结构 +
         《Schema匹配提示词-SchemaMatchingPrompt.md》16 个 Schema 定义。
    """
    schema_list_text = _build_schema_list_text()

    # 构建目录分类文本（可选）
    category_section = ""
    if categories:
        dir_text = _build_category_dir_text(categories)
        category_section = f"""

## 可用目录分类结构
{dir_text}

请同时判断该文档最可能归属的目录分类（最多3个候选，按匹配度降序）。
"""

    return f"""你是企业知识中台的文档分类助手。给定一份文档的标题和正文，你的任务是判断它属于预定义 Schema 清单中的哪一个。

本阶段只做知识类型判断，不提取元数据。字段值在后续的 Schema 元数据提取阶段处理，不在本阶段输出。

## Schema 清单（16 个）

{schema_list_text}

## 分类规则

### 分类方法（全局语义匹配）

不要机械地逐层判断，也不要"先命中先结束"地短路。正确做法：

1. 理解文档承载的核心知识：知识对象是谁（行业/品种/客商/公司/项目/风险/法规/会议/荣誉）、知识目的是什么（研究/跟踪/分析/规范/记录/审计/指导/报送/披露）、内容形态如何（专题 vs 系列、过程 vs 综合、事实 vs 策略）。

2. 基于以上理解，全局比较 Schema 清单中所有 Schema 的知识定义，选择语义最匹配的一个。

3. 当两个 Schema 都很接近时，用下面的易混淆对消歧。

### 边界与歧义处理

| 易混淆对 | 核心区别 |
|---------|---------|
| 客商材料 vs 客商尽调/风险 | 常规材料（资信/财务/拜访/画像）归 CustomerDocument；尽调/风险类敏感材料归 CustomerRiskDocument |
| 制度 vs 法律 | 制度是内部规范，法律是外部法规 |
| 制度 vs 指导 | 制度是规则约束，指导是操作方法 |
| 项目 vs 内审 | 内审独立，整改跟踪是硬区分 |
| 研究 vs 周期报告 | 研究是专题，周期报告是定期跟踪 |
| 经营分析 vs 周期报告 | 经营分析是公司经营本身，周期报告是行业/市场数据 |
| 研究 vs 客商材料 | 研究是行业/市场/品种，客商材料是单一客户的常规材料 |
| 风险 vs 客商尽调/风险 | 风险是公司层面案例，客商尽调/风险是单一客户敏感材料 |
| 荣誉报道 vs 研究分析 | 荣誉报道关于公司自己，研究分析关于行业/企业/市场等外部对象 |
| 记录 vs 交易策略 | 记录是"发生了什么"的事实，交易策略是"为什么这么决策"的知识 |
| 记录 vs 经营分析 | 记录是事实凭证，经营分析是对事实的分析评价 |
| 报告 vs 研究/经营分析 | 报告是履行报送/披露义务，研究/经营分析是分析判断本身 |
| 法律 vs 制度 vs 指导 | 法律是外部法规，制度是内部规则，指导是操作方法；合同模板归指导，法律审核规则归制度 |

### 无匹配处理

当文档语义上确实不属于任何 Schema 时，schema_code 和 schema_name 输出 null，reasoning 说明原因，交回人工进入待治理队列。

## 输出格式

只输出以下 JSON，不要包裹在 Markdown 代码块中：

{{"title": "原文标题", "schema_code": "CustomerRiskDocument", "schema_name": "客商尽调/风险材料", "reasoning": "判断理由", "category_results": [{{"primary_category": "一级分类名称", "secondary_category": "二级分类名称", "confidence": "high", "reason": "分类理由"}}]}}

字段说明：
- title：原文标题，原样带回，不可省略或改写。
- schema_code：Schema 英文编码，必须是完整的英文名称（如 Guide、Research、Policy），不是编号；无匹配时输出 null。
- schema_name：中文名称；无匹配时输出 null。
- reasoning：简短判断理由。
- category_results：目录分类候选列表，最多3个，按匹配度降序。每个元素包含 primary_category（一级分类名称）、secondary_category（二级分类名称，无则留空）、confidence（high/medium/low）、reason（分类理由）。如果无法匹配任何目录分类，输出空数组 []。

{category_section}
## 文档信息

文件名：{file_name}

## 文档正文

{document_text}
"""


def _build_dict_reference_section(fields: list, schema_code: str = "") -> str:
    """
    构建字典枚举参考段落。

    根据当前 Schema 的字段列表 + 共享字段列表，查找字典映射中对应的字典类型，
    从字典库中加载枚举值并格式化为提示词段落。
    只注入当前 Schema 实际用到的字典，避免提示词过长。
    支持 per-schema 字典覆盖（_SCHEMA_DICT_OVERRIDES）。
    """
    # 构建有效映射（应用 per-schema 覆盖）
    effective_mapping = dict(FIELD_DICT_MAPPING)
    if schema_code and schema_code in _SCHEMA_DICT_OVERRIDES:
        effective_mapping.update(_SCHEMA_DICT_OVERRIDES[schema_code])

    # 收集当前 Schema 用到的字典类型
    used_dicts: Dict[str, List[str]] = {}  # dict_type -> [field_names]

    # 先处理共享字段（从 CORE_EXTRACTION_FIELDS 读取）
    for fname, required, multi, method, definition, hint in CORE_EXTRACTION_FIELDS:
        dict_type = effective_mapping.get(fname)
        if dict_type:
            if dict_type not in used_dicts:
                used_dicts[dict_type] = []
            used_dicts[dict_type].append(fname)

    # 再处理专属字段
    if fields:
        for fname, required, multi, method, definition, hint in fields:
            dict_type = effective_mapping.get(fname)
            if dict_type:
                if dict_type not in used_dicts:
                    used_dicts[dict_type] = []
                if fname not in used_dicts[dict_type]:  # 避免重复
                    used_dicts[dict_type].append(fname)

    if not used_dicts:
        return ""

    logger.info(f"[metadata_agent] 字典注入: {len(used_dicts)} 个字典类型 "
                f"({', '.join(f'{dt}({len(get_dict_values(dt))}项)' for dt in used_dicts)})")

    lines = ["\n## 字典枚举清单（以下字段的值必须使用 code，不要输出中文名）\n"]
    for dict_type, field_names in used_dicts.items():
        values = get_dict_values(dict_type)
        if not values:
            continue
        fields_str = ", ".join(field_names)
        lines.append(f"**{dict_type}**（适用字段：{fields_str}）：")
        value_str = ", ".join(f"{code}({name})" for code, name in values)
        lines.append(f"{value_str}\n")

    return "\n".join(lines)


def build_extraction_prompt(
    schema_code: str,
    schema_name: str,
    file_name: str,
    document_text: str,
) -> str:
    """
    构建元数据提取提示词。

    基于《元数据提取提示词-工程化模板.md》结构 +
         《元数据提取提示词-MetadataExtractionPrompt.md》字段定义。
    """
    _init_from_db()
    namespace = SCHEMA_NAMESPACE.get(schema_code, schema_code.lower())

    # 构建共享字段清单（从 CORE_EXTRACTION_FIELDS 动态生成）
    core_field_lines = []
    for fname, required, multi, method, definition, hint in CORE_EXTRACTION_FIELDS:
        req_mark = "【必填】" if required == "是" else ""
        multi_mark = "(多值)" if multi == "是" else ""
        core_field_lines.append(f"- {fname} {req_mark}{multi_mark} | 抽取方式: {method}\n  字段定义: {definition}\n  抽取提示: {hint}")
    core_fields_text = "\n".join(core_field_lines)

    # 构建专属字段清单
    fields = SCHEMA_EXTRACTION_FIELDS.get(schema_code, [])
    if fields:
        field_lines = []
        for fname, required, multi, method, definition, hint in fields:
            req_mark = "【必填】" if required == "是" else ""
            multi_mark = "(多值)" if multi == "是" else ""
            field_lines.append(f"- {fname} {req_mark}{multi_mark} | 抽取方式: {method}\n  字段定义: {definition}\n  抽取提示: {hint}")
        schema_fields_text = "\n".join(field_lines)
    else:
        schema_fields_text = "（该 Schema 暂无专属字段定义）"

    # 构建字典枚举参考（只注入当前 Schema 用到的字典）
    dict_section = _build_dict_reference_section(fields, schema_code)

    return f"""你是企业知识中台的元数据提取助手。文档已匹配 Schema：{schema_code}（{schema_name}）。请阅读下面的文档，提取该 Schema 的元数据，只输出 JSON。

## 一、输入

文档标题：{file_name}

文档正文：
{document_text}

## 二、任务

从文档中提取两类字段：

1. **共享字段**：所有文档都提取，输出到 `core` 对象；
2. **{schema_name} 专属字段**：只提取下方“专属字段清单”中列出的字段，输出到 `{namespace}` 对象。

## 三、字段清单

### 共享字段清单（core）

{core_fields_text}

### {schema_name}（{namespace}）专属字段清单

{schema_fields_text}

### 专属字段值 字典枚举清单
{dict_section}

## 四、抽取方式说明

- Classify：从给定选项中选一个值；未命中填 null；
- NER+Dict：从正文识别实体，**必须输出字典 code**（见上方字典枚举清单）；未命中填 null；
- NER+Free：从正文识别自由文本，必须有原文依据；
- Summary：用 1-2 句话概括正文内容；
- NER+日期校验：提取日期，输出 YYYY-MM-DD。

## 五、提取规则

1. 只提取上方字段清单中列出的字段，未列出的字段不要输出；
2. 每个值必须有原文依据，找不到填 null，禁止编造；
3. 多值字段输出数组，最多 5 个；
4. 日期统一 YYYY-MM-DD；
5. 动态数据不入元数据：授信额度、信用等级、财务指标等随时间变化的值不提取，留在正文；
6. **字典字段必须使用字典 code 作为值**：抽取方式为 NER+Dict 或 Classify 的字段，如果上方提供了字典枚举清单，必须输出对应的 code（如 COKING_COAL），不要输出中文名（如“焦煤”）；
7. **未命中字典时**：如果正文中的值不在字典枚举中，将该字段设为 null，并将原值记录到 `_candidates` 数组；
8. 只输出 JSON，不要输出解释、不要用 Markdown 代码块。

## 六、输出格式

{{"core": {{"title": "文档标题", "summary": "AI摘要", "knowledge_origin": "internal or external", "tags": ["标签"], "document_no": "文号或null", "author": "作者或null", "entity_references": [{{"entity_type": "客户", "display_name": "宝钢股份"}}], "dimension_references": [{{"dimension_type": "品种", "display_name": "铜", "code": "COPPER"}}], "business_domain": "国内贸易", "visibility": "组织范围"}}, "{namespace}": {{"专属字段1": "字典code值", "专属字段2": null}}, "_candidates": [{{"field": "字段名", "value": "未被字典命中的原值"}}]}}
"""


# ===================== 【JSON 解析辅助函数】 =====================

def _parse_json_response(text: str) -> Dict[str, Any]:
    """解析 LLM 返回的 JSON 字符串，兼容 Markdown 代码块包裹"""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 尝试提取 ```json ... ```
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    # 尝试提取第一个 { ... }
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    logger.warning(f"[metadata_agent] LLM 返回内容无法解析为 JSON (len={len(text)})")
    return {}


# ===================== 【LangGraph 节点函数】 =====================

# temp 目录：项目根目录下的 temp/
_TEMP_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "temp"
)


def _save_extracted_text(file_name: str, content: str, vlm_model: str):
    """
    将提取的文本保存到 temp 目录，便于调试查看。

    文件命名: {原文件名}_{vlm_model}.txt
    例如: 订单管理.pptx_raw_text_extraction.txt
    """
    try:
        os.makedirs(_TEMP_DIR, exist_ok=True)
        # 去掉原始扩展名，加上 vlm_model 标记
        stem = os.path.splitext(file_name)[0]
        # 清理文件名中的非法字符
        safe_model = re.sub(r'[\\/:*?"<>|]', '_', vlm_model or 'unknown')
        out_name = f"{stem}_{safe_model}.txt"
        out_path = os.path.join(_TEMP_DIR, out_name)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# 源文件: {file_name}\n")
            f.write(f"# 提取模型: {vlm_model}\n")
            f.write(f"# 文本长度: {len(content)} 字符\n")
            f.write(f"# {'=' * 60}\n\n")
            f.write(content)

        logger.info(f"[metadata_agent] 提取文本已保存: {out_path}")
    except Exception as e:
        logger.warning(f"[metadata_agent] 保存提取文本失败 (不影响主流程): {e}")

def vlm_parse_node(state: MetadataAgentState) -> Dict[str, Any]:
    """节点 1: VLM 多模态解析文件 → 纯文本"""
    file_path = state["file_path"]
    file_name = state["file_name"]
    file_ext = state.get("file_ext", "")
    file_size = state.get("file_size", 0)
    dpi = state.get("dpi", 150)
    max_pages = state.get("max_pages", 80)
    max_chars = state.get("max_content_chars", 15000)

    logger.info(f"[metadata_agent] ====== [1/4] vlm_parse 开始 ======")
    logger.info(f"[metadata_agent] vlm_parse: 输入 state: "
                f"file={file_name}, ext={file_ext}, size={file_size}B, "
                f"dpi={dpi}, max_pages={max_pages}, max_chars={max_chars}")
    t0 = time.time()

    try:
        vlm_result = parse_file_with_vlm(file_path, dpi=dpi, max_pages=max_pages)
        plain_text = vlm_result.get("plain_text", "")
    except Exception as e:
        parse_time = round((time.time() - t0) * 1000, 1)
        logger.error(f"[metadata_agent] vlm_parse: VLM 解析失败 "
                     f"(耗时={parse_time}ms): {e}", exc_info=True)
        return {"error": f"VLM 解析失败: {e}"}

    raw_text_len = len(plain_text)
    if not plain_text.strip():
        parse_time = round((time.time() - t0) * 1000, 1)
        logger.error(f"[metadata_agent] vlm_parse: VLM 解析后内容为空 "
                     f"(耗时={parse_time}ms)")
        return {"error": "VLM 解析后内容为空"}

    # 截取过长内容
    content = plain_text[:max_chars]
    truncated = len(plain_text) > max_chars
    if truncated:
        content += "\n\n... [内容过长，已截断]"
        logger.info(f"[metadata_agent] vlm_parse: 文本截断 "
                    f"raw={raw_text_len} → truncated={len(content)} "
                    f"(max_chars={max_chars})")

    # 保存提取的文本到 temp 目录（调试用）
    vlm_model = vlm_result.get("vlm_model", "")
    _save_extracted_text(file_name, content, vlm_model)

    parse_time = round((time.time() - t0) * 1000, 1)
    logger.info(f"[metadata_agent] vlm_parse: ====== [1/4] 完成 ======")
    logger.info(f"[metadata_agent] vlm_parse: 输出 state: "
                f"model={vlm_model}, "
                f"pages={vlm_result.get('page_images_count', 0)}, "
                f"raw_text={raw_text_len}, final_text={len(content)}, "
                f"truncated={truncated}, 节点耗时={parse_time}ms")

    return {
        "vlm_result": vlm_result,
        "plain_text": content,
        "vlm_info": {
            "page_count": vlm_result.get("page_images_count", 0),
            "parse_time_ms": vlm_result.get("parse_time_ms", 0),
            "vlm_model": vlm_model,
        },
    }


def classify_schema_node(state: MetadataAgentState) -> Dict[str, Any]:
    """节点 2: LLM Schema 分类 → 匹配 16 个 Schema 之一"""
    if state.get("error"):
        logger.warning(f"[metadata_agent] classify_schema: 跳过（上游有错误: "
                       f"{state.get('error', '')[:80]}）")
        return {}

    file_name = state["file_name"]
    plain_text = state["plain_text"]
    vlm_model = state.get("vlm_info", {}).get("vlm_model", "N/A")

    logger.info(f"[metadata_agent] ====== [2/4] classify_schema 开始 ======")
    logger.info(f"[metadata_agent] classify_schema: 输入 state: "
                f"file={file_name}, text_len={len(plain_text)}, "
                f"vlm_model={vlm_model}")
    t0 = time.time()

    # 加载目录分类配置（可选，失败不阻断主流程）
    categories = []
    try:
        categories = _fetch_category_config()
    except Exception as e:
        logger.warning(f"[metadata_agent] classify_schema: 加载 category_config 失败（不影响主流程）: {e}")

    # 构建分类提示词（含目录分类）
    prompt = build_classification_prompt(file_name, plain_text, categories=categories if categories else None)
    logger.info(f"[metadata_agent] classify_schema: 提示词构建完成, "
                f"prompt_len={len(prompt)} chars, categories={len(categories)}")

    try:
        response = call_llm(
            prompt=prompt,
            max_tokens=2048,
            temperature=0.1,
            system_prompt="你是企业知识中台的文档分类助手，擅长判断文档属于哪种知识类型。请严格输出 JSON 格式。",
        )
    except Exception as e:
        elapsed = round((time.time() - t0) * 1000, 1)
        logger.error(f"[metadata_agent] classify_schema: LLM 分类调用失败 "
                     f"(耗时={elapsed}ms): {e}", exc_info=True)
        return {"error": f"LLM 分类调用失败: {e}"}

    if not response:
        elapsed = round((time.time() - t0) * 1000, 1)
        logger.warning(f"[metadata_agent] classify_schema: LLM 返回空结果 "
                       f"(耗时={elapsed}ms)")
        return {"error": "LLM 分类返回空结果"}

    logger.info(f"[metadata_agent] classify_schema: LLM 原始响应 "
                f"(len={len(response)}): {response[:200]}{'...' if len(response) > 200 else ''}")

    parsed = _parse_json_response(response)
    raw_code = parsed.get("schema_code") or ""
    schema_name = parsed.get("schema_name") or ""
    reasoning = parsed.get("reasoning", "")
    title_from_llm = parsed.get("title", "")

    # 大小写不敏感规范化：LLM 可能返回 "guide" / "GUIDE" → 统一为 "Guide"
    schema_code = _normalize_schema_code(raw_code)
    if raw_code and raw_code != schema_code:
        logger.info(f"[metadata_agent] classify_schema: schema_code 规范化 "
                    f"'{raw_code}' → '{schema_code}'")

    # 检查解析是否成功
    if not parsed:
        logger.warning(f"[metadata_agent] classify_schema: JSON 解析失败, "
                       f"LLM 原始响应前 200 字: {response[:200]}")
    elif title_from_llm:
        logger.info(f"[metadata_agent] classify_schema: LLM 提取标题: "
                    f"'{title_from_llm[:60]}'")

    # 解析目录分类结果
    category_results = []
    raw_category_results = parsed.get("category_results", []) or []
    if categories and raw_category_results:
        for item in raw_category_results:
            if not isinstance(item, dict):
                continue
            primary_name = (item.get("primary_category") or "").strip()
            secondary_name = (item.get("secondary_category") or "").strip()
            confidence = (item.get("confidence") or "low").strip()
            reason = (item.get("reason") or "").strip()

            primary_match = _match_category_name(primary_name, categories)
            secondary_match = _match_category_name(secondary_name, categories)

            category_results.append({
                "primary_category": primary_match["category_name"] if primary_match else primary_name,
                "primary_category_id": primary_match["id"] if primary_match else None,
                "secondary_category": secondary_match["category_name"] if secondary_match else secondary_name,
                "secondary_category_id": secondary_match["id"] if secondary_match else None,
                "confidence": confidence if confidence in ("high", "medium", "low") else "low",
                "reason": reason,
            })
        logger.info(f"[metadata_agent] classify_schema: 目录分类候选 {len(category_results)} 个")

    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[metadata_agent] classify_schema: ====== [2/4] 完成 ======")
    logger.info(f"[metadata_agent] classify_schema: 输出 state: "
                f"schema_code={schema_code}, schema_name={schema_name}, "
                f"reasoning={reasoning[:80]}, 节点耗时={elapsed}ms")
    logger.info(f"[metadata_agent] classify_schema: 文档分类结果: "
                f"schema_code={schema_code}, schema_name={schema_name}")

    return {
        "schema_code": schema_code,
        "schema_name": schema_name,
        "schema_reasoning": reasoning,
        "classification_time_ms": elapsed,
        "classification_response_raw": response,
        "category_results": category_results,
    }


def extract_metadata_node(state: MetadataAgentState) -> Dict[str, Any]:
    """节点 3: LLM 元数据提取 → 按匹配 Schema 提取专属字段"""
    if state.get("error"):
        logger.warning(f"[metadata_agent] extract_metadata: 跳过（上游有错误: "
                       f"{state.get('error', '')[:80]}）")
        return {}

    file_name = state["file_name"]
    plain_text = state["plain_text"]
    schema_code = state.get("schema_code", "")
    schema_name = state.get("schema_name", "")
    classify_time = state.get("classification_time_ms", 0)

    logger.info(f"[metadata_agent] ====== [3/4] extract_metadata 开始 ======")
    logger.info(f"[metadata_agent] extract_metadata: 输入 state: "
                f"file={file_name}, schema={schema_code}({schema_name}), "
                f"text_len={len(plain_text)}, 上一步分类耗时={classify_time}ms")

    if not schema_code or schema_code == "null":
        logger.warning(f"[metadata_agent] extract_metadata: 无匹配 Schema，跳过提取")
        return {
            "core_metadata": {},
            "schema_metadata": {},
            "candidates": [],
        }

    t0 = time.time()

    # 构建提取提示词
    prompt = build_extraction_prompt(schema_code, schema_name, file_name, plain_text)
    logger.info(f"[metadata_agent] extract_metadata: 提示词构建完成, "
                f"prompt_len={len(prompt)} chars")
    logger.info(f"[metadata_agent] extract_metadata: ====== 提取提示词全文 ======")
    logger.info(f"{prompt}")
    logger.info(f"[metadata_agent] extract_metadata: ====== 提取提示词结束 ======")

    try:
        response = call_llm(
            prompt=prompt,
            max_tokens=4096,
            temperature=0.1,
            system_prompt="你是企业知识中台的元数据提取助手。请严格输出 JSON 格式，不要包含其他文本。",
        )
    except Exception as e:
        elapsed = round((time.time() - t0) * 1000, 1)
        logger.error(f"[metadata_agent] extract_metadata: LLM 提取调用失败 "
                     f"(耗时={elapsed}ms): {e}", exc_info=True)
        return {"error": f"LLM 提取调用失败: {e}"}

    if not response:
        elapsed = round((time.time() - t0) * 1000, 1)
        logger.warning(f"[metadata_agent] extract_metadata: LLM 返回空结果 "
                       f"(耗时={elapsed}ms)")
        return {"error": "LLM 提取返回空结果"}

    logger.info(f"[metadata_agent] extract_metadata: LLM 原始响应 "
                f"(len={len(response)}): {response[:300]}{'...' if len(response) > 300 else ''}")

    parsed = _parse_json_response(response)
    if not parsed:
        logger.warning(f"[metadata_agent] extract_metadata: JSON 解析失败, "
                       f"LLM 原始响应前 300 字: {response[:300]}")

    namespace = SCHEMA_NAMESPACE.get(schema_code, schema_code.lower())
    core_meta = parsed.get("core", {})
    schema_meta = parsed.get(namespace, {})
    candidates = parsed.get("_candidates", [])

    # ---- 构建当前 Schema 的有效字典映射（应用 per-schema 覆盖） ----
    _effective_mapping = dict(FIELD_DICT_MAPPING)
    _overrides = _SCHEMA_DICT_OVERRIDES.get(schema_code, {})
    if _overrides:
        _effective_mapping.update(_overrides)
        logger.info(f"[metadata_agent] extract_metadata: 应用字典覆盖 ({schema_code}): {_overrides}")

    # ---- 字典值反查后处理：display_name → code ----
    # 对专属字段做反查
    _normalize_dict_values_in_metadata(schema_meta, _effective_mapping, label=f"[{namespace}]")
    # 对共享字段做反查（从 CORE_EXTRACTION_FIELDS 动态获取有字典映射的字段）
    _core_dict_fields = {
        fname: _effective_mapping[fname]
        for fname, _, _, _, _, _ in CORE_EXTRACTION_FIELDS
        if fname in _effective_mapping
    }
    _normalize_dict_values_in_metadata(core_meta, _core_dict_fields, label="[core]")

    # ---- 收集字典未命中的值到 candidates ----
    # 反查后仍然不是有效 code 的值，记录为候选值
    _existing_cand_keys = {(c.get("field"), c.get("value")) for c in candidates}
    for miss in _collect_dict_miss_candidates(schema_meta, _effective_mapping):
        key = (miss["field"], miss["value"])
        if key not in _existing_cand_keys:
            candidates.append(miss)
            _existing_cand_keys.add(key)
    for miss in _collect_dict_miss_candidates(core_meta, _core_dict_fields):
        key = (miss["field"], miss["value"])
        if key not in _existing_cand_keys:
            candidates.append(miss)
            _existing_cand_keys.add(key)

    # 详细字段日志
    if core_meta:
        logger.info(f"[metadata_agent] extract_metadata: core 字段明细:")
        for k, v in core_meta.items():
            v_str = str(v)[:60]
            logger.info(f"[metadata_agent]   core.{k} = {v_str}")
    if schema_meta:
        logger.info(f"[metadata_agent] extract_metadata: schema({namespace}) 字段明细:")
        for k, v in schema_meta.items():
            v_str = str(v)[:60]
            logger.info(f"[metadata_agent]   {namespace}.{k} = {v_str}")
    if candidates:
        logger.info(f"[metadata_agent] extract_metadata: 字典未命中候选值:")
        for c in candidates[:10]:
            logger.info(f"[metadata_agent]   candidate: "
                        f"field={c.get('field')}, value={c.get('value')}")

    elapsed = round((time.time() - t0) * 1000, 1)
    logger.info(f"[metadata_agent] extract_metadata: ====== [3/4] 完成 ======")
    logger.info(f"[metadata_agent] extract_metadata: 输出 state: "
                f"core_fields={len(core_meta)}, "
                f"schema_fields={len(schema_meta)}, "
                f"candidates={len(candidates)}, "
                f"parsed_keys={list(parsed.keys()) if parsed else '[]'}, "
                f"节点耗时={elapsed}ms")

    return {
        "core_metadata": core_meta,
        "schema_metadata": schema_meta,
        "candidates": candidates,
        "extraction_time_ms": elapsed,
        "extraction_response_raw": response,
    }


def assemble_result_node(state: MetadataAgentState) -> Dict[str, Any]:
    """节点 4: 汇总最终结果"""
    file_name = state.get("file_name", "")

    logger.info(f"[metadata_agent] ====== [4/4] assemble_result 开始 ======")

    if state.get("error"):
        logger.warning(f"[metadata_agent] assemble_result: 上游有错误，构造错误结果 "
                       f"(error={state.get('error', '')[:80]})")
        error_result = _error_result(state)
        logger.info(f"[metadata_agent] assemble_result: ====== [4/4] 完成(错误) ======")
        return {"final_result": error_result}

    file_ext = state.get("file_ext", "")
    file_size = state.get("file_size", 0)
    schema_code = state.get("schema_code", "")
    vlm_info = state.get("vlm_info", {})
    classify_time = state.get("classification_time_ms", 0)
    extract_time = state.get("extraction_time_ms", 0)
    core_meta = state.get("core_metadata", {})
    schema_meta = state.get("schema_metadata", {})
    candidates = state.get("candidates", [])

    logger.info(f"[metadata_agent] assemble_result: 输入 state 汇总: "
                f"file={file_name}, ext={file_ext}, size={file_size}B, "
                f"schema={schema_code}, "
                f"vlm_model={vlm_info.get('vlm_model', 'N/A')}, "
                f"vlm_pages={vlm_info.get('page_count', 'N/A')}, "
                f"classify_time={classify_time}ms, "
                f"extract_time={extract_time}ms")

    # 中间结果（用于全链路保存）
    intermediate_results = {
        "plain_text": state.get("plain_text", ""),
        "classification_response_raw": state.get("classification_response_raw", ""),
        "extraction_response_raw": state.get("extraction_response_raw", ""),
    }

    result = {
        "file_name": file_name,
        "file_ext": file_ext,
        "file_size": file_size,
        "vlm_parse": vlm_info,
        "schema_info": {
            "schema_code": schema_code,
            "schema_name": state.get("schema_name", ""),
            "reasoning": state.get("schema_reasoning", ""),
            "classification_time_ms": classify_time,
        },
        "category_results": state.get("category_results", []),
        "common_metadata": core_meta,
        "schema_metadata": schema_meta,
        "candidates": candidates,
        "extraction_time_ms": extract_time,
        "total_time_ms": 0,  # 由外层计算
        "success": True,
        "error": None,
        "intermediate_results": intermediate_results,
    }

    logger.info(f"[metadata_agent] assemble_result: ====== [4/4] 完成 ======")
    logger.info(f"[metadata_agent] assemble_result: 最终结果: "
                f"success=True, schema={schema_code}, "
                f"common_fields={len(core_meta)}, "
                f"schema_fields={len(schema_meta)}, "
                f"candidates={len(candidates)}, "
                f"各阶段耗时: "
                f"vlm={vlm_info.get('parse_time_ms', 'N/A')}ms, "
                f"classify={classify_time}ms, "
                f"extract={extract_time}ms")

    return {"final_result": result}


def _error_result(state: MetadataAgentState) -> Dict[str, Any]:
    """构造错误返回"""
    return {
        "file_name": state.get("file_name", ""),
        "file_ext": state.get("file_ext", ""),
        "file_size": state.get("file_size", 0),
        "vlm_parse": state.get("vlm_info"),
        "schema_info": {
            "schema_code": state.get("schema_code", ""),
            "schema_name": state.get("schema_name", ""),
            "reasoning": state.get("schema_reasoning", ""),
        },
        "common_metadata": state.get("core_metadata", {}),
        "schema_metadata": state.get("schema_metadata", {}),
        "candidates": [],
        "success": False,
        "error": state.get("error", "未知错误"),
    }
