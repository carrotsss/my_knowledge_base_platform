"""
知识中台 - 智能应用路由
提供智能应用列表、知识库检索、情报生成、客商分析、翻译等接口
"""
from fastapi import APIRouter, Depends, HTTPException
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from database import get_db
from db.models import KnowledgeDocument, CategoryConfig, DocStatus
from auth import get_current_user, get_current_user_from_db
from services.coin_service import CoinService
from config.settings import settings

router = APIRouter(prefix="/api/apps", tags=["智能应用"])


# ─── 静态数据：智能应用配置 ─────────────────────────────────────────────────────

SMART_APPS = [
    {
        "id": "1", "name": "企业知识库", "tag": "核心",
        "desc": "检索内部研报、合同、操作规范；文档比对；智能合同录入与合规审查",
        "icon": "Database", "color": "from-blue-600 to-blue-400",
        "freeFeatures": ["知识检索与问答", "文档比对", "智能合同录入与审查"],
        "paidFeatures": [{"label": "大模型翻译外文文件", "cost": "5币/份"}],
    },
    {
        "id": "2", "name": "智能情报", "tag": "热门",
        "desc": "实时追踪产区天气、港口库存、船期货盘、政策变动，生成品种情报速报及研报",
        "icon": "Globe", "color": "from-violet-500 to-purple-500",
        "freeFeatures": ["情报速递中心", "情报解读"],
        "paidFeatures": [{"label": "生成品种情报/智能研报", "cost": "20币/份"}],
    },
    {
        "id": "3", "name": "客商分析助手", "tag": "实用",
        "desc": "输入企业名称一键生成客户/供应商尽职调查报告，含工商、财务、信用、合作历史",
        "icon": "UserCheck", "color": "from-emerald-500 to-teal-400",
        "freeFeatures": [],
        "paidFeatures": [{"label": "生成智能客商分析报告", "cost": "10币/份"}],
    },
    {
        "id": "4", "name": "大模型翻译", "tag": "常用",
        "desc": "专业翻译英文贸易合同、CBOT期货条款、外文产区报告，保留术语精准度",
        "icon": "FileBarChart", "color": "from-orange-500 to-amber-400",
        "freeFeatures": ["普通文本翻译"],
        "paidFeatures": [{"label": "翻译专业文档", "cost": "5币/份"}],
    },
]


@router.get("/", summary="获取所有智能应用")
async def get_apps(current_user: dict = Depends(get_current_user)):
    """获取所有可用的智能应用列表"""
    return SMART_APPS


@router.get("/{app_id}", summary="获取应用详情")
async def get_app_detail(app_id: str, current_user: dict = Depends(get_current_user)):
    """获取指定智能应用的详细信息"""
    app = next((a for a in SMART_APPS if a["id"] == app_id), None)
    if not app:
        raise HTTPException(status_code=404, detail="应用不存在")
    return app


# ─── 企业知识库 ─────────────────────────────────────────────────────────────────

class SearchQuery(BaseModel):
    """知识库检索请求"""
    query: str
    top_k: int = 5


@router.post("/knowledge/search", summary="知识库检索")
async def knowledge_search(
    search_query: SearchQuery,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    企业知识库检索（免费）
    从 knowledge_document 表中检索已通过文档
    """
    docs = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.status == DocStatus.APPROVED,
        (KnowledgeDocument.title.contains(search_query.query)) |
        (KnowledgeDocument.description.contains(search_query.query))
    ).limit(search_query.top_k).all()

    results = [
        {
            "title": d.title,
            "content": d.description or "",
            "score": 0.9 if d.coins_earned >= 10 else 0.7,
            "source": d.category.category_name if d.category else "未分类",
            "doc_id": d.id,
        }
        for d in docs
    ]

    return {
        "query": search_query.query,
        "results": results or [
            {
                "title": f"关于「{search_query.query}」的检索结果",
                "content": "暂未找到匹配的文档，请尝试其他关键词",
                "score": 0.0,
                "source": "系统提示",
            }
        ],
        "total": len(results),
        "cost": 0,
    }


@router.post("/knowledge/compare", summary="文档比对")
async def document_compare(
    doc_ids: List[int],
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """文档比对（免费）"""
    docs = db.query(KnowledgeDocument).filter(KnowledgeDocument.id.in_(doc_ids)).all()
    titles = [d.title for d in docs]
    return {
        "doc_ids": doc_ids,
        "comparison": {
            "similarities": ["文档结构相似", "都涉及大宗商品贸易相关内容"],
            "differences": ["数据来源不同", "分析时间跨度不同"],
            "summary": f"共比对 {len(docs)} 份文档",
            "doc_titles": titles,
        },
        "cost": 0,
    }


# ─── 智能情报 ───────────────────────────────────────────────────────────────────

@router.get("/intel/latest", summary="获取最新情报")
async def get_latest_intel(current_user: dict = Depends(get_current_user)):
    """获取最新市场情报（免费）"""
    return {
        "intel": [
            {
                "id": "1",
                "title": "巴西马托格罗索州大豆种植进度加快",
                "summary": "截至6月20日，马州大豆播种已完成85%...",
                "category": "产区动态",
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "importance": "high",
            },
            {
                "id": "2",
                "title": "宁波港大豆库存降至低位",
                "summary": "宁波港大豆库存降至50万吨，为近三个月低位...",
                "category": "港口库存",
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "importance": "medium",
            },
            {
                "id": "3",
                "title": "CBOT大豆期货价格小幅上涨",
                "summary": "受美国产区干旱天气影响，CBOT大豆期货主力合约上涨1.2%...",
                "category": "价格行情",
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "importance": "high",
            },
        ],
        "total": 3,
    }


@router.post("/intel/generate", summary="生成品种情报/智能研报")
async def generate_intel_report(
    variety: str,
    report_type: str = "品种情报",
    current_user: dict = Depends(get_current_user_from_db),
    db: Session = Depends(get_db),
):
    """
    生成品种情报或智能研报
    - 付费功能：20币/份
    - 检查用户余额并扣减
    """
    emp_id = current_user.get("emp_id")
    cost = settings.COST_INTEL_REPORT

    if emp_id:
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account or account.balance < cost:
            raise HTTPException(status_code=400, detail=f"拓拓币余额不足，需要 {cost} 币")

        CoinService.consume_coins(db, emp_id, cost, f"生成{report_type}（{variety}）", "intel_report", None)
        balance = account.balance
    else:
        balance = 0

    return {
        "report": {
            "title": f"{variety}{report_type} - {datetime.now().strftime('%Y年%m月')}",
            "type": report_type,
            "content": f"这是关于{variety}的智能生成报告内容...",
            "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "dataSources": ["CBOT期货数据", "海关进出口数据", "港口库存数据"],
        },
        "cost": cost,
        "remainingBalance": balance,
    }


# ─── 客商分析 ───────────────────────────────────────────────────────────────────

@router.post("/customer/analyze", summary="生成客商分析报告")
async def analyze_customer(
    company_name: str,
    current_user: dict = Depends(get_current_user_from_db),
    db: Session = Depends(get_db),
):
    """
    生成智能客商分析报告
    - 付费功能：10币/份
    """
    emp_id = current_user.get("emp_id")
    cost = settings.COST_CUSTOMER_ANALYSIS

    if emp_id:
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account or account.balance < cost:
            raise HTTPException(status_code=400, detail=f"拓拓币余额不足，需要 {cost} 币")

        CoinService.consume_coins(db, emp_id, cost, f"生成客商分析报告（{company_name}）", "customer_report", None)
        balance = account.balance
    else:
        balance = 0

    return {
        "report": {
            "companyName": company_name,
            "title": f"{company_name}尽职调查报告",
            "sections": [
                {"title": "工商信息", "content": "工商注册信息、股权结构..."},
                {"title": "财务状况", "content": "近三年营收、利润、资产负债情况..."},
                {"title": "信用评级", "content": "企业信用评级、历史履约记录..."},
                {"title": "合作历史", "content": "历史交易记录、合作评价..."},
            ],
            "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "riskLevel": "中等",
        },
        "cost": cost,
        "remainingBalance": balance,
    }


# ─── 大模型翻译 ─────────────────────────────────────────────────────────────────

class TranslateRequest(BaseModel):
    """翻译请求"""
    text: str
    source_lang: str = Field(default="en", alias="sourceLang")
    target_lang: str = Field(default="zh", alias="targetLang")
    is_document: bool = Field(default=False, alias="isDocument")

    class Config:
        populate_by_name = True


@router.post("/translate", summary="翻译文本/文档")
async def translate(
    request: TranslateRequest,
    current_user: dict = Depends(get_current_user_from_db),
    db: Session = Depends(get_db),
):
    """
    大模型翻译
    - 普通文本翻译：免费
    - 专业文档翻译：5币/份
    """
    emp_id = current_user.get("emp_id")
    cost = settings.COST_TRANSLATE if request.is_document else 0

    if cost > 0 and emp_id:
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account or account.balance < cost:
            raise HTTPException(status_code=400, detail=f"拓拓币余额不足，需要 {cost} 币")

        CoinService.consume_coins(db, emp_id, cost, f"翻译文档（{request.source_lang}->{request.target_lang}）", "translate", None)
        balance = account.balance
    else:
        balance = 0

    translated = f"[翻译结果] {request.text[:50]}..." if len(request.text) > 50 else f"[翻译结果] {request.text}"

    return {
        "original": request.text,
        "translated": translated,
        "sourceLang": request.source_lang,
        "targetLang": request.target_lang,
        "cost": cost,
        "remainingBalance": balance,
    }
