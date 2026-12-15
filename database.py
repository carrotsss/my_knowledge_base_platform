"""
知识中台 - 数据库连接与会话管理
"""
import os
import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from config.settings import settings

logger = logging.getLogger(__name__)

# 是否跳过数据库初始化（无数据库环境时仍可启动项目）
SKIP_DB = settings.SKIP_DB

# 创建数据库引擎
if SKIP_DB:
    engine = None
    SessionLocal = None
    logger.info("[数据库] SKIP_DB=1，跳过数据库连接")
else:
    try:
        engine = create_engine(
            settings.DATABASE_URL,
            connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {},
            echo=settings.DEBUG,
            pool_pre_ping=True,
        )
        # 创建会话工厂
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    except Exception as e:
        engine = None
        SessionLocal = None
        logger.warning(f"[数据库] 连接失败，将以无数据库模式运行: {e}")

# 创建基类
Base = declarative_base()


def get_db():
    """获取数据库会话依赖（用于 FastAPI Depends）"""
    if SessionLocal is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="数据库未连接，此接口不可用")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """初始化数据库（创建所有表）"""
    if engine is None:
        logger.info("[数据库] 跳过 init_db（无数据库连接）")
        return
    from db.models import (
        Department, Employee, CoinAccount, CoinTransaction,
        CoinGrantRecord, CategoryConfig, KnowledgeDocument,
        DocumentReviewRecord, SpecialQuotaRequest, SchedulerLog,
        ChatHistory, QaChatAttachment
    )
    Base.metadata.create_all(bind=engine)


def seed_data():
    """初始化种子数据"""
    if SessionLocal is None:
        logger.info("[数据库] 跳过 seed_data（无数据库连接）")
        return
    from db.seed import seed_all
    db = SessionLocal()
    try:
        seed_all(db)
    finally:
        db.close()
