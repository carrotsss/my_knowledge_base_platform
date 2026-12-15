"""
知识中台 - 应用配置
支持通过环境变量切换测试/生产环境
"""
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置"""

    # ─── 基础配置 ───────────────────────────────────────────────────────────────
    APP_NAME: str = "知识中台"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # ─── 数据库配置 ─────────────────────────────────────────────────────────────
    # 设为 1 可跳过数据库连接（无 MySQL 环境时使用，解析/向量入库接口仍可正常访问）
    SKIP_DB: bool = True

    # MySQL
    # DATABASE_URL: str = "mysql+pymysql://root:Root%402026New!@localhost:3306/knowledge_platform?charset=utf8mb4"
    DATABASE_URL: str = "mysql+pymysql://root:Admin123@localhost:3306/knowledge_platform?charset=utf8mb4"

    # SQLite (开发/测试)
    # DATABASE_URL: str = "sqlite:///./knowledge_platform.db"

    # ─── JWT 认证配置 ───────────────────────────────────────────────────────────
    SECRET_KEY: str = "knowledge-platform-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24小时

    # ─── SSO 单点登录配置（OA统一认证平台） ──────────────────────────────────────
    # OA_TOKEN_URL: str = "https://nportal.zmd.com.cn/api/sys/load/getToken"
    # OA_USER_INFO_URL: str = "https://nportal.zmd.com.cn/api/sys/load/getUserInfo"
    # 参考文档：单点登录接口文档v7.docx
    SSO_ENABLED: bool = True
    # OA 门户基础地址（baseUrl）
    # OA_BASE_URL: str = "http://192.168.0.156:8089"
    OA_BASE_URL: str = "https://oa16.zmd.com.cn/"
    # getToken 接口路径：baseUrl + /getToken
    OA_TOKEN_URL: str = "/api/sys/load/getToken"
    # getUserInfo 接口路径：baseUrl + /getUserInfo
    OA_USER_INFO_URL: str = "/api/sys/load/getUserInfo"
    # 登录成功后跳转的系统地址
    # OA_REDIRECT_URL: str = "http://172.28.106.161/intelligent/home"
    OA_REDIRECT_URL: str = "http://172.28.106.163/kip/home"
    # OA 系统注册的客户端凭据
    OA_CLIENT_ID: str = "BUcqyX5l9VC4Eqt9qkl96xlECBZHxQrY"
    OA_CLIENT_SECRET: str = "kgmghv58HEsYUWK5WsgEiXHquw5vSie9"
    # 授权模式（固定值）
    OA_GRANT_TYPE: str = "authorization_code"
    # 默认密码（SSO自动创建用户时使用）
    SSO_DEFAULT_PASSWORD: str = "Zszt@123456"

    # ─── ESB 企业服务总线配置 ───────────────────────────────────────────────────
    ESB_ENABLED: bool = False
    ESB_BASE_URL: str = "https://esb.example.com/api"
    ESB_APP_KEY: str = "your-esb-app-key"
    ESB_APP_SECRET: str = "your-esb-app-secret"

    # ─── 拓拓币配置 ─────────────────────────────────────────────────────────────
    # 月度配额
    QUOTA_NORMAL: int = 500       # 普通员工月配额
    QUOTA_MIDDLE: int = 1000      # 中层管理月配额
    QUOTA_HIGH: int = 2000        # 高层管理月配额

    # 积分获取规则
    COINS_REPORT_ORIGINAL: int = 10      # 原创行业报告（研究资料）
    COINS_INTEL: int = 8                 # 市场情报/客户/竞品信息（行业信息、市场和客户资料）
    COINS_KNOWLEDGE_BASE: int = 5        # 知识库完善/纠错
    COINS_BUG_FEEDBACK: int = 5          # Bug反馈
    COINS_DATA_ANNOTATION: int = 5       # 数据标注

    # 积分消耗规则
    COST_TRANSLATE: int = 5              # 翻译文档
    COST_CUSTOMER_ANALYSIS: int = 10     # 客商分析报告
    COST_INTEL_REPORT: int = 20          # 品种情报/智能研报

    # 月底清零开关
    MONTH_END_CLEAR_ENABLED: bool = False
    # 月底保留比例 (0.0~1.0)，如0.3表示保留30%
    MONTH_END_KEEP_RATIO: float = 0.0

    # ─── 定时任务配置 ───────────────────────────────────────────────────────────
    # 月度清零日（每月几号清零）
    MONTHLY_CLEAR_DAY: int = 1
    # 月度清零时间（1:00）
    MONTHLY_CLEAR_HOUR: int = 1
    # 月度发放日（每月几号发放）
    MONTHLY_GRANT_DAY: int = 1
    # 月度发放时间（1:10）
    MONTHLY_GRANT_HOUR: int = 1
    MONTHLY_GRANT_MINUTE: int = 10
    # 高层/中层发放额度
    QUOTA_HIGH_MIDDLE: int = 1000
    # 普通员工发放额度
    QUOTA_NORMAL: int = 500

    # ─── CORS 配置 ──────────────────────────────────────────────────────────────
    CORS_ORIGINS: list = ["*"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# 全局配置实例
settings = Settings()
