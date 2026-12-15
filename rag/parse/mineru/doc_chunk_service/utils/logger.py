"""
日志配置
========

提供全局 logger 实例：同时输出到控制台 + 文件（带轮转）。

用法：各模块 from utils.logger import logger 直接用。

设计要点：
- 用 logging.getLogger(name) 单例，重复 import 不会重复添加 handler
- propagate=False 避免向 root logger 冒泡导致重复输出
- 文件 handler 用 RotatingFileHandler 自动轮转
"""
import logging
from logging.handlers import RotatingFileHandler
import os

from config import LOG_FILE_PATH, LOG_LEVEL, LOG_MAX_BYTES, LOG_BACKUP_COUNT


def get_logger(name: str = "doc_chunk_service") -> logging.Logger:
    """
    获取（或创建）一个 logger 实例。

    首次调用会：
    1. 设级别（来自 config.LOG_LEVEL）
    2. 关 propagate（防止 root logger 重复打印）
    3. 加 console handler（实时看）
    4. 加 file handler（带轮转，留存历史）

    再次调用同名 logger 直接返回，不重复初始化。
    """
    logger = logging.getLogger(name)
    # 已有 handler 说明初始化过，直接返回（单例模式）
    if logger.handlers:
        return logger

    # 日志级别（LOG_LEVEL 是字符串如 "INFO"，转成 logging 模块的常量）
    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False   # 不冒泡到 root，避免重复输出

    # 日志格式：时间 - 级别 - 消息
    log_format = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. 控制台输出（开发期看实时日志）
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    # 2. 文件输出（生产期回溯），自动轮转避免单个文件过大
    log_dir = os.path.dirname(LOG_FILE_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    file_handler = RotatingFileHandler(
        LOG_FILE_PATH,
        maxBytes=LOG_MAX_BYTES,       # 单文件超 10M 就轮转
        backupCount=LOG_BACKUP_COUNT, # 保留最近 5 个历史文件
        encoding="utf-8"
    )
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    return logger


# 全局默认 logger 实例，各模块直接 import 使用
logger = get_logger()
