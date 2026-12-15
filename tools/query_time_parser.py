"""
query_time_parser.py - 查询时间意图解析

从用户自然语言查询中自动识别时间意图，转换为时间范围。
支持：
  - 模糊时间词："最近"、"最新"、"前几天"、"上个月"、"今年" 等
  - 明确时间："2024年"、"2024年3月"、"2024-03-15" 等
"""

import re
import logging
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict

logger = logging.getLogger(__name__)

# ===================== 模糊时间关键词 → 天数映射 =====================
# 值越大表示时间范围越宽
_FUZZY_TIME_KEYWORDS = {
    # 最近 / 最新 → 近 3 个月
    "最新": 90,
    "最近": 90,
    "近期": 90,
    "近来": 90,
    "近日": 30,
    "日前": 30,

    # 天前
    "前几天": 7,
    "前几天的": 7,
    "这几天": 7,
    "这两天": 3,
    "昨天": 2,
    "前三天": 3,
    "前七天": 7,
    "前一周": 7,

    # 周
    "上周": 14,
    "这周": 7,
    "本周": 7,

    # 月
    "上个月": 60,
    "这个月": 30,
    "本月": 30,
    "近几个月": 180,

    # 季度
    "上季度": 180,
    "上个季度": 180,
    "本季度": 90,
    "这个季度": 90,
    "近几个季度": 365,

    # 半年
    "上半年": 180,
    "下半年": 180,
    "近半年": 180,
    "半年内": 180,

    # 年
    "去年": 365,
    "前年": 730,
    "今年": 365,
    "本年": 365,
    "这一年": 365,
    "近几年": 1095,
    "这两年": 730,
}

# 按关键词长度降序排列，确保先匹配长关键词（避免 "近几个月" 被 "最近" 先匹配）
_SORTED_KEYWORDS = sorted(_FUZZY_TIME_KEYWORDS.keys(), key=len, reverse=True)


# ===================== 明确日期正则 =====================
_DATE_PATTERNS = [
    # 2024年03月15日 / 2024年3月15日
    (r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日', 'ymd'),
    # 2024-03-15 / 2024/03/15
    (r'(\d{4})[-/](\d{1,2})[-/](\d{1,2})', 'ymd'),
    # 2024年03月 / 2024年3月
    (r'(\d{4})\s*年\s*(\d{1,2})\s*月', 'ym'),
    # 2024年
    (r'(\d{4})\s*年', 'y'),
]


def parse_time_intent(query: str) -> Optional[Dict]:
    """
    从查询文本中解析时间意图。

    Args:
        query: 用户查询文本

    Returns:
        检测到时间意图时返回:
        {
            "type": "range",           # 固定为 "range"
            "start": "2026-05-23",     # 时间范围起始 (YYYY-MM-DD)
            "end": "2026-08-23",       # 时间范围结束 (YYYY-MM-DD)
            "keyword": "最近",          # 匹配到的关键词或日期原文
            "days": 90,                # 时间跨度天数
        }
        未检测到返回 None
    """
    if not query:
        return None

    # 策略1: 先尝试匹配明确日期（优先级更高）
    for pattern, fmt in _DATE_PATTERNS:
        match = re.search(pattern, query)
        if match:
            return _build_date_range(match, fmt)

    # 策略2: 匹配模糊时间关键词
    for kw in _SORTED_KEYWORDS:
        if kw in query:
            days = _FUZZY_TIME_KEYWORDS[kw]
            today = datetime.now()
            start = today - timedelta(days=days)
            result = {
                "type": "range",
                "start": start.strftime("%Y-%m-%d"),
                "end": today.strftime("%Y-%m-%d"),
                "keyword": kw,
                "days": days,
            }
            logger.info(f"[时间意图] 检测到关键词 '{kw}' → 时间范围 {result['start']} ~ {result['end']}")
            return result

    return None


def _build_date_range(match, fmt: str) -> Dict:
    """根据正则匹配结果构建时间范围"""
    groups = match.groups()
    today = datetime.now()

    if fmt == 'ymd':
        year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
        try:
            target = datetime(year, month, day)
        except ValueError:
            target = datetime(year, month, 1)
        # 明确日期：前后各扩展 7 天
        start = target - timedelta(days=7)
        end = target + timedelta(days=7)
        keyword = match.group(0)
        days = 14

    elif fmt == 'ym':
        year, month = int(groups[0]), int(groups[1])
        try:
            start = datetime(year, month, 1)
        except ValueError:
            start = datetime(year, 1, 1)
        # 月末
        if month == 12:
            end = datetime(year + 1, 1, 1) - timedelta(days=1)
        else:
            end = datetime(year, month + 1, 1) - timedelta(days=1)
        keyword = match.group(0)
        days = (end - start).days

    elif fmt == 'y':
        year = int(groups[0])
        start = datetime(year, 1, 1)
        end = datetime(year, 12, 31)
        keyword = match.group(0)
        days = 365

    else:
        start = today - timedelta(days=90)
        end = today
        keyword = match.group(0)
        days = 90

    result = {
        "type": "range",
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "keyword": keyword,
        "days": days,
    }
    logger.info(f"[时间意图] 检测到明确日期 '{keyword}' → 时间范围 {result['start']} ~ {result['end']}")
    return result


def strip_time_keywords(query: str) -> str:
    """
    从查询中去除时间关键词，得到更纯粹的语义查询文本。
    用于在应用时间过滤后，让向量检索更聚焦于内容语义。

    Args:
        query: 原始查询

    Returns:
        去除时间关键词后的查询文本
    """
    if not query:
        return query

    result = query

    # 去除明确日期
    for pattern, _ in _DATE_PATTERNS:
        result = re.sub(pattern, '', result)

    # 去除模糊关键词
    for kw in _SORTED_KEYWORDS:
        result = result.replace(kw, '')

    # 清理多余空格
    result = re.sub(r'\s+', ' ', result).strip()
    return result if result else query  # 如果清空了则返回原文
