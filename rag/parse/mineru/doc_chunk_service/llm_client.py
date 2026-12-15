"""
LLM 公共客户端：模型服务配置 + 多模态调用入口
================================================

供 dependencies/llm_wrapper.py 调用，封装 OpenAI client 初始化与 endpoint 配置。

设计要点：
1. 多模型 endpoint 通过 MODEL_ENDPOINT_MAP 配置，切换模型只改 CURRENT_MODEL
2. 客户端初始化失败时不抛异常，CLIENT_AVAILABLE=False，让上层走兜底文案
3. call_llm 同时支持纯文本和多模态（image_path_list 非空就发图）
"""
import base64
from typing import List, Optional, Union, Generator

from openai import OpenAI


# ===================== 模型服务配置 =====================
# 模型名 → OpenAI 兼容 endpoint
MODEL_ENDPOINT_MAP = {
    # "Qwen3.6-27B-FP8": "http://localhost:8006/v1/",
    "Qwen3.6-27B-FP8": "http://10.20.2.11:8006/v1/",
    # "PaddleOCR-VL-1.6": "http://localhost:8009/v1/",
    "PaddleOCR-VL-1.6": "http://10.20.2.11:8009/v1/",
}
CURRENT_MODEL = "Qwen3.6-27B-FP8"
API_KEY = "none"             # 本地 vLLM 服务一般不要 key，占位即可
REQUEST_TIMEOUT = 90         # 单次请求超时（秒），摘要/看图可能比较慢


# ===================== 默认推理参数（调用方可通过 kwargs 覆盖） =====================
# enable_thinking=False 关闭 Qwen3 的思维链输出，避免污染摘要内容
LLM_DEFAULT_PARAMS = {
    "extra_body": {
        "chat_template_kwargs": {"enable_thinking": False}
    }
}


# ===================== 客户端初始化 =====================
# try-except 保护：服务挂了不让 import 失败，CLIENT_AVAILABLE=False 让上层兜底
try:
    client = OpenAI(
        base_url=MODEL_ENDPOINT_MAP[CURRENT_MODEL],
        api_key=API_KEY,
        timeout=REQUEST_TIMEOUT,
    )
    CLIENT_AVAILABLE = True
except Exception as e:
    print(f"⚠️ LLM 客户端初始化失败: {str(e)}")
    client = None
    CLIENT_AVAILABLE = False


def encode_image_to_base64(image_path: str) -> Optional[str]:
    """本地图片转 Base64，失败返回 None"""
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return None


def call_llm(
    prompt: str,
    image_path_list: Optional[List[str]] = None,
    stream: bool = False,
    model: str = CURRENT_MODEL,
    **kwargs,
) -> Union[str, Generator[str, None, None], None]:
    """
    通用 LLM 调用入口，支持纯文本和多模态。

    参数：
        prompt: 文本提示词
        image_path_list: 本地图片路径列表；非空则发多模态请求
        stream: True 返回生成器（逐 token），False 返回完整字符串
        model: 模型名，默认 CURRENT_MODEL
        **kwargs: 覆盖默认推理参数（如 max_tokens / temperature）

    返回：
        stream=False → 完整字符串 or None（调用失败）
        stream=True  → 生成器 or None
    """
    if not CLIENT_AVAILABLE:
        return None

    # 合并默认参数和调用方覆盖的参数
    call_params = {**LLM_DEFAULT_PARAMS, **kwargs}
    content_list = []

    # 多模态：先放图片，再放文本（OpenAI 多模态格式）
    if image_path_list and isinstance(image_path_list, list):
        for img_path in image_path_list:
            b64 = encode_image_to_base64(img_path)
            if b64:
                content_list.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
    content_list.append({"type": "text", "text": prompt})

    if not content_list:
        return None

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content_list}],
            stream=stream,
            **call_params,
        )

        # 流式：返回生成器，调用方自己迭代
        if stream:
            def gen():
                for chunk in response:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
            return gen()

        # 非流式：返回完整文本
        content = response.choices[0].message.content
        return (content or "").strip()
    except Exception as e:
        print(f"⚠️ LLM 调用异常: {str(e)}")
        return None
