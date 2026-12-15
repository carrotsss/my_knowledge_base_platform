"""
知识中台 - 首页/仪表盘路由
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from database import get_db
from db.models import (
    KnowledgeDocument, CategoryConfig, Employee, DocStatus
)
from auth import get_current_user

router = APIRouter(prefix="/api/dashboard", tags=["首页"])


@router.get("/", summary="获取首页数据")
async def get_dashboard(
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取首页数据
    - 知识库分类概览（含文档数量）
    - 待审核数量
    - 最近更新
    """
    # 获取一级分类及其文档数
    categories = db.query(CategoryConfig).filter(
        CategoryConfig.level == 1, CategoryConfig.status == 1
    ).order_by(CategoryConfig.sort_order).all()

    folders = []
    for cat in categories:
        doc_count = db.query(KnowledgeDocument).filter(
            KnowledgeDocument.category_id == cat.id
        ).count()
        # 获取二级分类
        children = db.query(CategoryConfig).filter(
            CategoryConfig.parent_id == cat.id, CategoryConfig.status == 1
        ).order_by(CategoryConfig.sort_order).all()

        sub_folders = [
            {"name": c.category_name, "count": db.query(KnowledgeDocument).filter(
                KnowledgeDocument.category_id == c.id
            ).count()}
            for c in children
        ]

        folders.append({
            "id": cat.category_code,
            "name": cat.category_name,
            "count": doc_count,
            "icon": cat.icon,
            "children": sub_folders,
        })

    # 待审核文档数
    pending_count = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.status == DocStatus.PENDING
    ).count()

    # 总文档数
    total_docs = db.query(KnowledgeDocument).count()

    # 总员工数
    total_employees = db.query(Employee).filter(Employee.status == 1).count()

    return {
        "folders": folders,
        "pendingCount": pending_count,
        "totalDocs": total_docs,
        "totalEmployees": total_employees,
    }


@router.get("/notifications", summary="获取通知列表")
async def get_notifications(
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """获取当前用户的通知列表"""
    role = current_user.get("role", "user")
    notifications = []

    # 待审核通知（管理员/知识管理员可见）
    if role in ["admin", "knowledge_admin"]:
        pending_count = db.query(KnowledgeDocument).filter(
            KnowledgeDocument.status == DocStatus.PENDING
        ).count()
        if pending_count > 0:
            notifications.append({
                "id": "n1",
                "type": "review",
                "title": f"有 {pending_count} 份文档待审核",
                "time": "系统通知",
                "isRead": False,
            })

    # 通用通知
    notifications.extend([
        {
            "id": "n2",
            "type": "system",
            "title": "知识中台系统已上线，欢迎使用！",
            "time": "系统通知",
            "isRead": False,
        },
        {
            "id": "n3",
            "type": "coin",
            "title": "本月拓拓币已自动发放",
            "time": "系统通知",
            "isRead": True,
        },
    ])

    return {
        "notifications": notifications,
        "unreadCount": len([n for n in notifications if not n.get("isRead")]),
    }
