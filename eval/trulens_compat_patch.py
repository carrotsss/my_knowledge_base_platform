"""langchain.schema 兼容性补丁
langchain 1.0.5 移除了 langchain.schema 模块，但 trulens 仍依赖它。
此补丁在 trulens 导入前创建必要的兼容性别名。
"""
import sys
import importlib

def patch_langchain_schema():
    """为 trulens 兼容性创建 langchain.schema 模块别名"""
    if 'langchain.schema' in sys.modules:
        return  # 已存在，无需补丁

    try:
        import langchain
        langchain_ver = getattr(langchain, '__version__', '0')
        major = int(langchain_ver.split('.')[0])
        if major < 1:
            return  # 旧版本已有此模块
    except Exception:
        return

    # 创建 langchain.schema 兼容模块
    import types
    schema_mod = types.ModuleType('langchain.schema')

    # 从 langchain_core 导入相关类
    try:
        from langchain_core.messages import (
            BaseMessage, HumanMessage, AIMessage, SystemMessage, ChatMessage,
            FunctionMessage, ToolMessage
        )
        schema_mod.BaseMessage = BaseMessage
        schema_mod.HumanMessage = HumanMessage
        schema_mod.AIMessage = AIMessage
        schema_mod.SystemMessage = SystemMessage
        schema_mod.ChatMessage = ChatMessage
        schema_mod.FunctionMessage = FunctionMessage
        schema_mod.ToolMessage = ToolMessage
    except ImportError:
        pass

    try:
        from langchain_core.outputs import ChatGeneration, Generation as CoreGeneration
        schema_mod.ChatGeneration = ChatGeneration
        schema_mod.Generation = CoreGeneration
    except (ImportError, AttributeError):
        # Generation 可能在 langchain_core.outputs 中不存在
        # 创建一个兼容别名
        try:
            from langchain_core.outputs import ChatGeneration
            schema_mod.ChatGeneration = ChatGeneration
            # 创建 Generation 别名
            from langchain_core.outputs import ChatGeneration as Generation
            schema_mod.Generation = Generation
        except ImportError:
            pass

    try:
        from langchain_core.documents import Document
        schema_mod.Document = Document
    except ImportError:
        pass

    try:
        from langchain_core.messages import BaseMessage
        schema_mod.BaseMessage = BaseMessage
    except ImportError:
        pass

    # 注册模块
    sys.modules['langchain.schema'] = schema_mod

    # 同时设置 langchain 模块属性
    import langchain
    langchain.schema = schema_mod

    return True


def patch_openai_callback_handler():
    """修复 langchain_community.callbacks.openai_info.OpenAICallbackHandler
    与 pydantic 2.x 的兼容性问题。
    trulens 的 EndpointCallback 子类引用了此类作为字段类型，
    但 pydantic 2.x 无法为其生成 schema。
    """
    try:
        from langchain_community.callbacks.openai_info import OpenAICallbackHandler
    except ImportError:
        return False

    # 检查是否已有 __get_pydantic_core_schema__
    if hasattr(OpenAICallbackHandler, '__get_pydantic_core_schema__'):
        return False

    # 添加 pydantic 兼容方法
    @classmethod
    def _get_pydantic_core_schema(cls, source_type, handler):
        from pydantic_core import core_schema
        return core_schema.any_schema()

    OpenAICallbackHandler.__get_pydantic_core_schema__ = _get_pydantic_core_schema
    return True


def apply_trulens_patch():
    """应用完整的 trulens 兼容性补丁"""
    patched = patch_langchain_schema()
    callback_patched = patch_openai_callback_handler()
    if patched or callback_patched:
        import logging
        logger = logging.getLogger(__name__)
        if patched:
            logger.info("已应用 langchain.schema 兼容性补丁 (for trulens)")
        if callback_patched:
            logger.info("已应用 OpenAICallbackHandler pydantic 兼容性补丁 (for trulens)")
