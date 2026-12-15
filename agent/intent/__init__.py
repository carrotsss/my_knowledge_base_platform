"""
意图识别模块
============
提供用户问题意图识别能力，支持法律领域识别以动态切换检索库。
"""

from agent.intent.intent import IntentService, detect_law_intent, detect_legal_concepts, detect_unified_intent

__all__ = ["IntentService", "detect_law_intent", "detect_legal_concepts", "detect_unified_intent"]
