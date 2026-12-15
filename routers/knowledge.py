"""
知识中台 - 知识库路由
对接数据库，支持知识分类、文档上传、审核
"""
from fastapi import APIRouter, Depends, Query, HTTPException, Body, UploadFile, File, Form
from sqlalchemy.orm import Session, joinedload
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel
import os
import uuid
from database import get_db
from db.models import (
    CategoryConfig, KnowledgeDocument, DocumentReviewRecord,
    Employee, DocStatus
)
from auth import get_current_user, get_current_user_from_db, require_admin_or_knowledge_admin

# 文件上传目录
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "knowledge")
os.makedirs(UPLOAD_DIR, exist_ok=True)

router = APIRouter(prefix="/api/knowledge", tags=["\u77e5\u8bc6\u5e93"])


def calculate_coins_by_category(category_name: str, category_coins: Optional[int] = None) -> int:
    """
    根据分类名称计算拓拓币奖励

    规则（根据图片）：
    - 研究资料 → 10个/份
    - 行业信息、市场和客户资料 → 8个/份
    - 其他 → 使用分类配置的默认值或5个

    Args:
        category_name: 分类名称
        category_coins: 分类配置的默认coins值

    Returns:
        应该给予的拓拓币数量
    """
    if not category_name:
        return category_coins or 0

    # 检查是否是"研究资料"相关分类
    if "研究资料" in category_name:
        return 10

    # 检查是否是"行业信息"相关分类
    if "行业信息" in category_name or "行业动态" in category_name:
        return 8

    # 检查是否是"市场和客户资料"相关分类
    if "市场" in category_name or "客户" in category_name:
        return 8

    # 返回分类配置的默认值或使用默认5
    return category_coins if category_coins is not None else 0


class ReviewDocumentRequest(BaseModel):
    doc_id: int
    action: str  # approved / rejected
    note: Optional[str] = None


# ─── 知识分类 ───────────────────────────────────────────────────────────────────

@router.get("/categories", summary="获取知识分类列表")
async def get_categories(
    emp_no: Optional[str] = Query(None, description="员工工号，传入后返回每个目录的 can_view 权限标记"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    获取知识分类配置（支持任意层级嵌套）
    - 返回树形结构的分类列表
    - 包含每个分类的文档数量统计
    - 传入 emp_no 时，每个分类额外返回 can_view 标记
    """
    # ── 权限预计算：根据 emp_no 获取 dept_id 和 level_name ──
    user_dept_id = None
    user_level_name = None
    if emp_no:
        emp = db.query(Employee).filter(Employee.emp_no == emp_no).first()
        if emp:
            user_dept_id = emp.dept_id
            user_level_name = emp.level_name or ""

    def check_can_view(cat) -> bool:
        """判断当前用户是否可查看该分类"""
        if user_dept_id is None:
            # 未传 emp_no 或找不到员工，仅对无权限限制的目录可见
            return cat.permission is None
        perm = cat.permission
        if perm is None:
            return True  # 无权限限制，全员可见
        if perm == '0':
            # 中层及以上可见：level_name 以"高层"或"中层"开头
            return user_level_name.startswith("高层") or user_level_name.startswith("中层")
        # 逗号分隔的部门ID列表
        allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
        return user_dept_id in allowed_ids

    # ── 性能优化：一次性加载所有分类和文档统计，避免 N+1 查询 ──
    from sqlalchemy import func

    # 1. 一次查询所有启用的分类
    all_categories = db.query(CategoryConfig).filter(
        CategoryConfig.status == 1
    ).order_by(CategoryConfig.sort_order, CategoryConfig.id).all()

    if not all_categories:
        return {"categories": [], "total_count": 0}

    # 2. 一次查询所有分类的直接文档统计（count + last_modified）
    doc_stats_rows = db.query(
        KnowledgeDocument.category_id,
        func.count(KnowledgeDocument.id),
        func.max(KnowledgeDocument.updated_at)
    ).group_by(KnowledgeDocument.category_id).all()

    direct_stats = {row[0]: (row[1] or 0, row[2]) for row in doc_stats_rows}

    # 3. 构建 parent_id -> children 映射
    children_map = {}  # parent_id -> [cat, ...]
    for cat in all_categories:
        children_map.setdefault(cat.parent_id, []).append(cat)

    # 4. 递归计算包含子分类的汇总统计（纯内存计算，无 DB 查询）
    def get_subtree_count(cat_id):
        """递归计算某分类及其所有后代的文档总数和最后修改时间"""
        direct_count, latest_time = direct_stats.get(cat_id, (0, None))
        total = direct_count
        for child in children_map.get(cat_id, []):
            child_total, child_time = get_subtree_count(child.id)
            total += child_total
            if child_time and (latest_time is None or child_time > latest_time):
                latest_time = child_time
        return total, latest_time

    # 5. 递归构建树（纯内存，无 DB 查询）
    def build_tree(parent_id=None, level=1, parent_can_view=True):
        result = []
        for cat in children_map.get(parent_id, []):
            total_count, last_modified = get_subtree_count(cat.id)
            # 计算当前节点的 can_view：如果父级为 false，子级全部为 false
            if not parent_can_view:
                current_can_view = False
            elif not emp_no or emp_no == '':
                current_can_view = True
            else:
                current_can_view = check_can_view(cat)
            category_dict = {
                "id": cat.id,
                "category_code": cat.category_code,
                "category_name": cat.category_name,
                "icon": cat.icon,
                "level": cat.level,
                "coins_reward": cat.coins_reward,
                "count": total_count,
                "last_modified": last_modified.isoformat() if last_modified else None,
                "can_view": current_can_view
            }
            children = build_tree(cat.id, level + 1, parent_can_view=current_can_view)
            if children:
                category_dict["children"] = children
            result.append(category_dict)
        return result

    result = build_tree(parent_id=None, level=1)

    # 6. 文档总数：直接求和所有分类的直接统计
    total_doc_count = sum(count for count, _ in direct_stats.values())

    return {"categories": result, "total_count": total_doc_count}


@router.get("/categories/recommend", summary="推荐目录")
async def recommend_categories(
    emp_no: Optional[str] = Query(None, description="员工工号，传入后按Excel推荐知识库顺序返回目录"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    推荐目录接口
    - 无 emp_no：返回文件数最多的 top 20 目录
    - 有 emp_no：按 Excel 推荐知识库顺序返回目录及其子目录，结构与 categories 接口一致
    """
    from sqlalchemy import func

    # 获取所有启用的分类
    all_categories = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
    if not all_categories:
        return {"recommend": [], "message": "暂无分类数据"}

    cat_map = {cat.id: cat for cat in all_categories}

    # ── 有 emp_no 时，按 Excel 推荐知识库顺序返回 ──
    if emp_no:
        # 权限预计算：根据 emp_no 获取 dept_id 和 level_name
        user_dept_id = None
        user_level_name = None
        emp = db.query(Employee).filter(Employee.emp_no == emp_no).first()
        if emp:
            user_dept_id = emp.dept_id
            user_level_name = emp.level_name or ""

        def check_can_view(cat) -> bool:
            """判断当前用户是否可查看该分类"""
            if user_dept_id is None:
                return cat.permission is None
            perm = cat.permission
            if perm is None:
                return True
            if perm == '0':
                return user_level_name.startswith("高层") or user_level_name.startswith("中层")
            allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
            return user_dept_id in allowed_ids

        import openpyxl as _openpyxl
        excel_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', '知识库映射-0701v1.xlsx')
        if not os.path.exists(excel_path):
            return {"categories": [], "message": "推荐配置文件不存在"}

        wb = _openpyxl.load_workbook(excel_path, read_only=True)
        ws = wb['知识中台目录树']
        headers = [c.value for c in ws[1]]
        ci_kp = headers.index('知识中台')
        ci_rec = headers.index('推荐知识库')

        # 收集有推荐值的行: (推荐序号, 路径字符串)
        rec_items = []
        for row in ws.iter_rows(min_row=2, values_only=True):
            rec_val = row[ci_rec]
            kp_val = row[ci_kp]
            if rec_val is not None and kp_val and str(kp_val).strip():
                rec_items.append((int(rec_val), str(kp_val).strip()))
        wb.close()

        # 按推荐序号升序排列
        rec_items.sort(key=lambda x: x[0])

        # 构建路径 → cat_id 的映射缓存
        path_cache = {}
        for cat in all_categories:
            path_cache[(cat.parent_id, cat.category_name)] = cat

        def find_cat_by_path(path_str: str) -> Optional[CategoryConfig]:
            """通过 Excel 路径字符串找到对应的分类记录"""
            parts = [p.strip() for p in path_str.split('/') if p and p.strip()]
            if not parts:
                return None
            parent_id = None
            found = None
            for part in parts:
                key = (parent_id, part)
                found = path_cache.get(key)
                if found is None:
                    return None
                parent_id = found.id
            return found

        # 复用 build_category_tree 来构建子树
        def build_category_tree(parent_id=None, level=1, parent_can_view=True):
            """递归构建分类树"""
            categories = db.query(CategoryConfig) \
                .filter(
                    CategoryConfig.parent_id == parent_id,
                    CategoryConfig.status == 1
                ) \
                .order_by(CategoryConfig.sort_order, CategoryConfig.id) \
                .all()

            result = []
            for cat in categories:
                def get_category_stats(cat_id):
                    from sqlalchemy import func as _func
                    doc_stats = db.query(
                        _func.count(KnowledgeDocument.id),
                        _func.max(KnowledgeDocument.updated_at)
                    ).filter(
                        KnowledgeDocument.category_id == cat_id
                    ).first()
                    direct_count = doc_stats[0] or 0
                    latest_time = doc_stats[1]
                    children = db.query(CategoryConfig).filter(
                        CategoryConfig.parent_id == cat_id,
                        CategoryConfig.status == 1
                    ).all()
                    child_count = 0
                    for child in children:
                        child_stats = get_category_stats(child.id)
                        child_count += child_stats[0]
                        if child_stats[1]:
                            if latest_time is None or child_stats[1] > latest_time:
                                latest_time = child_stats[1]
                    return direct_count + child_count, latest_time

                total_count, last_modified = get_category_stats(cat.id)

                # 计算当前节点的 can_view：如果父级为 false，子级全部为 false
                if not parent_can_view:
                    current_can_view = False
                elif not emp_no or emp_no == '':
                    current_can_view = True
                else:
                    current_can_view = check_can_view(cat)

                children = build_category_tree(cat.id, level + 1, parent_can_view=current_can_view)

                category_dict = {
                    "id": cat.id,
                    "category_code": cat.category_code,
                    "category_name": cat.category_name,
                    "icon": cat.icon,
                    "level": cat.level,
                    "coins_reward": cat.coins_reward,
                    "count": total_count,
                    "last_modified": last_modified.isoformat() if last_modified else None,
                    "can_view": current_can_view
                }
                if children:
                    category_dict["children"] = children
                result.append(category_dict)
            return result

        # 按推荐顺序构建结果
        result = []
        seen_ids = set()
        for rec_order, path_str in rec_items:
            cat = find_cat_by_path(path_str)
            if cat and cat.id not in seen_ids:
                seen_ids.add(cat.id)

                def get_category_stats(cat_id):
                    from sqlalchemy import func as _func
                    doc_stats = db.query(
                        _func.count(KnowledgeDocument.id),
                        _func.max(KnowledgeDocument.updated_at)
                    ).filter(
                        KnowledgeDocument.category_id == cat_id
                    ).first()
                    direct_count = doc_stats[0] or 0
                    latest_time = doc_stats[1]
                    children_q = db.query(CategoryConfig).filter(
                        CategoryConfig.parent_id == cat_id,
                        CategoryConfig.status == 1
                    ).all()
                    child_count = 0
                    for child in children_q:
                        child_stats = get_category_stats(child.id)
                        child_count += child_stats[0]
                        if child_stats[1]:
                            if latest_time is None or child_stats[1] > latest_time:
                                latest_time = child_stats[1]
                    return direct_count + child_count, latest_time

                total_count, last_modified = get_category_stats(cat.id)

                # 先计算根节点的 can_view
                root_can_view = True if not emp_no or emp_no == '' else check_can_view(cat)
                # 构建子目录树，传入父级 can_view
                subtree = build_category_tree(cat.id, cat.level + 1, parent_can_view=root_can_view)

                cat_dict = {
                    "id": cat.id,
                    "category_code": cat.category_code,
                    "category_name": cat.category_name,
                    "icon": cat.icon,
                    "level": cat.level,
                    "coins_reward": cat.coins_reward,
                    "count": total_count,
                    "last_modified": last_modified.isoformat() if last_modified else None,
                    "can_view": root_can_view
                }
                if subtree:
                    cat_dict["children"] = subtree
                result.append(cat_dict)

        total_doc_count = db.query(KnowledgeDocument).count()
        return {"categories": result, "total_count": total_doc_count}

    # ── 无 emp_no 时，按文件数 top 20 返回，结构与 categories 一致 ──
    from sqlalchemy import func as _func

    def get_category_stats(cat_id):
        """递归统计某分类及其所有子分类的文档数和最后修改时间"""
        doc_stats = db.query(
            _func.count(KnowledgeDocument.id),
            _func.max(KnowledgeDocument.updated_at)
        ).filter(
            KnowledgeDocument.category_id == cat_id
        ).first()
        direct_count = doc_stats[0] or 0
        latest_time = doc_stats[1]
        children = db.query(CategoryConfig).filter(
            CategoryConfig.parent_id == cat_id,
            CategoryConfig.status == 1
        ).all()
        child_count = 0
        for child in children:
            child_stats = get_category_stats(child.id)
            child_count += child_stats[0]
            if child_stats[1]:
                if latest_time is None or child_stats[1] > latest_time:
                    latest_time = child_stats[1]
        return direct_count + child_count, latest_time

    def build_category_tree(parent_id=None):
        """递归构建分类树"""
        categories = db.query(CategoryConfig) \
            .filter(
                CategoryConfig.parent_id == parent_id,
                CategoryConfig.status == 1
            ) \
            .order_by(CategoryConfig.sort_order, CategoryConfig.id) \
            .all()
        result = []
        for cat in categories:
            total_count, last_modified = get_category_stats(cat.id)
            children = build_category_tree(cat.id)
            category_dict = {
                "id": cat.id,
                "category_code": cat.category_code,
                "category_name": cat.category_name,
                "icon": cat.icon,
                "level": cat.level,
                "coins_reward": cat.coins_reward,
                "count": total_count,
                "last_modified": last_modified.isoformat() if last_modified else None,
                "can_view": True,
            }
            if children:
                category_dict["children"] = children
            result.append(category_dict)
        return result

    result = build_category_tree(parent_id=None)
    total_doc_count = db.query(KnowledgeDocument).count()
    return {"categories": result, "total_count": total_doc_count}


@router.get("/categories/{parent_id}/children", summary="查询子目录及文件")
async def get_category_children(
    parent_id: int,
    emp_no: Optional[str] = Query(None, description="员工工号，传入后进行权限校验"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    通过父级目录ID查询：
    - 所有下一级子目录（含每个目录下的文件数、目录名称）
    - 父级目录下面的文件（返回文件路径、名称、最后修改时间、描述等）
    - 传入 emp_no 时，校验父目录权限；无权限则返回 403 提示
    """
    from sqlalchemy import func

    # 验证父级目录存在
    parent_cat = db.query(CategoryConfig).filter(
        CategoryConfig.id == parent_id,
        CategoryConfig.status == 1
    ).first()
    if not parent_cat:
        raise HTTPException(status_code=404, detail="父级目录不存在")

    # ── 权限计算：根据 emp_no 判断是否有权查看 ──
    user_dept_id = None
    user_level_name = None
    if emp_no:
        emp = db.query(Employee).filter(Employee.emp_no == emp_no).first()
        if emp:
            user_dept_id = emp.dept_id
            user_level_name = emp.level_name or ""

    def check_can_view(cat) -> bool:
        """判断当前用户是否可查看该分类"""
        if user_dept_id is None:
            # 未传 emp_no 或找不到员工，仅对无权限限制的目录可见
            return cat.permission is None
        perm = cat.permission
        if perm is None:
            return True  # 无权限限制，全员可见
        if perm == '0':
            # 中层及以上可见
            return user_level_name.startswith("高层") or user_level_name.startswith("中层")
        # 逗号分隔的部门ID列表
        allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
        return user_dept_id in allowed_ids

    # 计算父目录的 can_view
    parent_can_view = check_can_view(parent_cat) if emp_no else True

    # 查询所有下一级子目录
    child_categories = db.query(CategoryConfig).filter(
        CategoryConfig.parent_id == parent_id,
        CategoryConfig.status == 1
    ).order_by(CategoryConfig.sort_order, CategoryConfig.id).all()

    # 递归获取所有后代分类ID的辅助函数
    def get_all_descendant_ids(cat_id: int) -> list:
        """递归获取指定分类下所有后代分类的 ID（含自身）"""
        ids = [cat_id]
        children = db.query(CategoryConfig.id).filter(
            CategoryConfig.parent_id == cat_id,
            CategoryConfig.status == 1
        ).all()
        for (cid,) in children:
            ids.extend(get_all_descendant_ids(cid))
        return ids

    children_data = []
    for child in child_categories:
        # 统计该子目录下所有后代目录的文件总数（递归）
        descendant_ids = get_all_descendant_ids(child.id)
        file_count = db.query(func.count(KnowledgeDocument.id)).filter(
            KnowledgeDocument.category_id.in_(descendant_ids)
        ).scalar() or 0

        # 级联逻辑：父级 can_view=false 则子级全部 false
        if not parent_can_view:
            child_can_view = False
        elif not emp_no:
            child_can_view = True
        else:
            child_can_view = check_can_view(child)

        children_data.append({
            "id": child.id,
            "category_name": child.category_name,
            "category_code": child.category_code,
            "icon": child.icon,
            "file_count": file_count,
            "can_view": child_can_view,
        })

    # 查询父级目录下面的文件（父级不可见时不返回文件）
    if parent_can_view:
        documents = db.query(KnowledgeDocument).options(
            joinedload(KnowledgeDocument.author_employee),
        ).filter(
            KnowledgeDocument.category_id == parent_id,
            KnowledgeDocument.status == DocStatus.APPROVED,
        ).order_by(KnowledgeDocument.updated_at.desc()).all()

        documents_data = [
            {
                "id": doc.id,
                "title": doc.title,
                "file_name": doc.file_name,
                "file_path": doc.file_path,
                "file_size": doc.file_size,
                "doc_type": doc.doc_type,
                "description": doc.description,
                "author_name": doc.author_employee.emp_name if doc.author_employee else "",
                "updated_at": doc.updated_at.isoformat() if doc.updated_at else "",
                "created_at": doc.created_at.isoformat() if doc.created_at else "",
                "view_count": doc.view_count,
                "download_count": doc.download_count,
                "coins_earned": doc.coins_earned,
                "file_url": doc.file_url or "",
                "can_view": parent_can_view,
            }
            for doc in documents
        ]
    else:
        documents_data = []

    return {
        "code": 200,
        "parent": {
            "id": parent_cat.id,
            "category_name": parent_cat.category_name,
            "category_code": parent_cat.category_code,
            "can_view": parent_can_view,
        },
        "children": children_data,
        "documents": documents_data,
    }


# ─── 文件详情 ───────────────────────────────────────────────────────────────────

@router.get("/documents/{doc_id}", summary="根据文件ID查看文件详情")
async def get_document_detail(
    doc_id: int,
    emp_no: Optional[str] = Query(None, description="员工工号，传入后进行权限校验"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    根据文件ID查询文件详情：
    - 返回 file_url、file_name、file_path 等文件信息
    - 返回 title、description、author_name 等元信息
    - 自动增加浏览次数 +1
    - 传入 emp_no 时，返回 can_view 标记
    """
    doc = db.query(KnowledgeDocument).options(
        joinedload(KnowledgeDocument.author_employee),
        joinedload(KnowledgeDocument.category),
    ).filter(
        KnowledgeDocument.id == doc_id,
    ).first()

    if not doc:
        raise HTTPException(status_code=404, detail="文件不存在")

    # ── 权限计算（含级联） ──
    can_view = True
    if emp_no:
        emp = db.query(Employee).filter(Employee.emp_no == emp_no).first()
        user_dept_id = emp.dept_id if emp else None
        user_level_name = (emp.level_name or "") if emp else ""

        def _check(cat) -> bool:
            if user_dept_id is None:
                return cat.permission is None
            perm = cat.permission
            if perm is None:
                return True
            if perm == '0':
                return user_level_name.startswith("高层") or user_level_name.startswith("中层")
            allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
            return user_dept_id in allowed_ids

        # 级联检查：从文档所在分类向上逐级检查
        can_view = True
        cat_id = doc.category_id
        while cat_id is not None:
            cat = db.query(CategoryConfig).filter(
                CategoryConfig.id == cat_id,
                CategoryConfig.status == 1
            ).first()
            if not cat:
                break
            if not _check(cat):
                can_view = False
                break
            cat_id = cat.parent_id

    # 浏览次数 +1
    doc.view_count = (doc.view_count or 0) + 1
    db.commit()

    return {
        "id": doc.id,
        "title": doc.title,
        "file_name": doc.file_name,
        "file_path": doc.file_path,
        "file_url": doc.file_url or "",
        "file_size": doc.file_size,
        "doc_type": doc.doc_type,
        "description": doc.description,
        "author_id": doc.author_id,
        "author_name": doc.author_employee.emp_name if doc.author_employee else "",
        "category_id": doc.category_id,
        "category_name": doc.category.category_name if doc.category else "",
        "status": doc.status.value if doc.status else "",
        "coins_earned": doc.coins_earned,
        "view_count": doc.view_count,
        "download_count": doc.download_count,
        "created_at": doc.created_at.isoformat() if doc.created_at else "",
        "updated_at": doc.updated_at.isoformat() if doc.updated_at else "",
        "can_view": can_view,
    }


# ─── 文档列表 ───────────────────────────────────────────────────────────────────

@router.get("/documents", summary="获取文档列表")
async def get_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category_id: Optional[int] = Query(None, description="分类ID"),
    status: Optional[str] = Query(None, description="状态：pending/approved/rejected"),
    search: Optional[str] = Query(None, description="搜索关键词"),
    tab: Optional[str] = Query("all", description="all/mine/review"),
    emp_no: Optional[str] = Query(None, description="员工工号，传入后进行权限校验"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user_from_db),
):
    """
    获取知识文档列表
    - 支持分类筛选、状态筛选、搜索
    - 前端展示：文档名称、上传人、日期、状态等
    - 传入 emp_no 时，每个文档返回 can_view 标记
    """
    # ── 权限预计算 ──
    user_dept_id = None
    user_level_name = None
    if emp_no:
        emp = db.query(Employee).filter(Employee.emp_no == emp_no).first()
        if emp:
            user_dept_id = emp.dept_id
            user_level_name = emp.level_name or ""

    def check_can_view(cat) -> bool:
        if user_dept_id is None:
            return cat.permission is None
        perm = cat.permission
        if perm is None:
            return True
        if perm == '0':
            return user_level_name.startswith("高层") or user_level_name.startswith("中层")
        allowed_ids = {int(x.strip()) for x in perm.split(',') if x.strip().isdigit()}
        return user_dept_id in allowed_ids

    # 预加载所有分类用于级联检查
    all_cats = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
    cat_map = {c.id: c for c in all_cats}

    def check_doc_can_view(category_id) -> bool:
        """级联检查文档所在目录及所有父级目录的权限"""
        cat_id = category_id
        while cat_id is not None:
            cat = cat_map.get(cat_id)
            if not cat:
                break
            if not check_can_view(cat):
                return False
            cat_id = cat.parent_id
        return True

    query = db.query(KnowledgeDocument).options(
        joinedload(KnowledgeDocument.author_employee),
        joinedload(KnowledgeDocument.category),
    )

    # Tab 筛选
    if tab == "mine":
        emp_id = current_user.get("emp_id")
        if emp_id:
            query = query.filter(KnowledgeDocument.author_id == emp_id)
    elif tab == "review":
        query = query.filter(KnowledgeDocument.status == DocStatus.PENDING)

    # 分类筛选
    if category_id:
        query = query.filter(KnowledgeDocument.category_id == category_id)

    # 状态筛选
    if status:
        query = query.filter(KnowledgeDocument.status == status)

    # 搜索
    if search:
        query = query.filter(
            (KnowledgeDocument.title.contains(search)) |
            (KnowledgeDocument.doc_type.contains(search))
        )

    total = query.count()
    docs = query.order_by(KnowledgeDocument.created_at.desc()) \
        .offset((page - 1) * page_size).limit(page_size).all()

    return {
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "category_name": d.category.category_name if d.category else "",
                "doc_type": d.doc_type,
                "file_name": d.file_name,
                "file_size": d.file_size,
                "author_name": d.author_employee.emp_name if d.author_employee else "",
                "author_avatar": d.author_employee.emp_name[0] if d.author_employee else "",
                "description": d.description,
                "status": d.status.value if d.status else "",
                "coins_earned": d.coins_earned,
                "view_count": d.view_count,
                "created_at": d.created_at.isoformat() if d.created_at else "",
                "file_url": d.file_url or "",
                "can_view": check_doc_can_view(d.category_id) if emp_no else True,
            }
            for d in docs
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


# ─── 文档检索 ───────────────────────────────────────────────────────────────────

@router.get("/documents/search", summary="文件检索", include_in_schema=False)
async def search_documents(
    keyword: Optional[str] = Query(None, description="搜索关键词（标题、描述、文件名）"),
    category_id: Optional[int] = Query(None, description="分类ID（支持子分类递归查询）"),
    doc_type: Optional[str] = Query(None, description="文档类型"),
    author_name: Optional[str] = Query(None, description="上传人姓名"),
    date_from: Optional[str] = Query(None, description="开始日期 YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="结束日期 YYYY-MM-DD"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user_from_db),
):
    """
    文件检索接口
    - 支持关键词搜索（标题、描述、文件名）
    - 支持分类筛选（包含子分类）
    - 支持文档类型、上传人、日期范围筛选
    """
    query = db.query(KnowledgeDocument).options(
        joinedload(KnowledgeDocument.author_employee),
        joinedload(KnowledgeDocument.category),
    ).filter(KnowledgeDocument.status == DocStatus.APPROVED)

    # 关键词搜索（标题、描述、文件名）
    if keyword:
        query = query.filter(
            (KnowledgeDocument.title.contains(keyword)) |
            (KnowledgeDocument.description.contains(keyword)) |
            (KnowledgeDocument.file_name.contains(keyword))
        )

    # 分类筛选（包含所有子分类）
    if category_id:
        # 递归获取所有子分类ID
        def get_all_category_ids(cat_id):
            ids = [cat_id]
            children = db.query(CategoryConfig).filter(
                CategoryConfig.parent_id == cat_id,
                CategoryConfig.status == 1
            ).all()
            for child in children:
                ids.extend(get_all_category_ids(child.id))
            return ids
        
        category_ids = get_all_category_ids(category_id)
        query = query.filter(KnowledgeDocument.category_id.in_(category_ids))

    # 文档类型筛选
    if doc_type:
        query = query.filter(KnowledgeDocument.doc_type == doc_type)

    # 上传人姓名筛选
    if author_name:
        query = query.join(Employee, KnowledgeDocument.author_id == Employee.id)
        query = query.filter(Employee.emp_name.contains(author_name))

    # 日期范围筛选
    if date_from:
        try:
            from_date = datetime.strptime(date_from, "%Y-%m-%d")
            query = query.filter(KnowledgeDocument.created_at >= from_date)
        except ValueError:
            pass

    if date_to:
        try:
            to_date = datetime.strptime(date_to, "%Y-%m-%d")
            # 包含结束日期当天
            to_date = to_date.replace(hour=23, minute=59, second=59)
            query = query.filter(KnowledgeDocument.created_at <= to_date)
        except ValueError:
            pass

    total = query.count()
    docs = query.order_by(KnowledgeDocument.created_at.desc()) \
        .offset((page - 1) * page_size).limit(page_size).all()

    return {
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "category_id": d.category_id,
                "category_name": d.category.category_name if d.category else "",
                "doc_type": d.doc_type,
                "file_name": d.file_name,
                "file_size": d.file_size,
                "author_id": d.author_id,
                "author_name": d.author_employee.emp_name if d.author_employee else "",
                "description": d.description,
                "coins_earned": d.coins_earned,
                "view_count": d.view_count,
                "download_count": d.download_count,
                "created_at": d.created_at.isoformat() if d.created_at else "",
                "updated_at": d.updated_at.isoformat() if d.updated_at else "",
            }
            for d in docs
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


# ─── 文档上传 ───────────────────────────────────────────────────────────────────

@router.post("/documents/upload", summary="上传知识文档")
async def upload_document(
    file: UploadFile = File(..., description="上传的文件"),
    title: str = Form(..., description="文档标题"),
    category_id: int = Form(..., description="分类ID"),
    doc_type: Optional[str] = Form(None, description="文档类型"),
    description: Optional[str] = Form(None, description="文档描述"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user_from_db),
):
    """
    上传知识文档（支持真实文件上传，multipart/form-data）
    
    - file: 上传的文件（PDF/Word/Excel/PPT）
    - title: 文档标题
    - category_id: 知识分类ID
    - doc_type: 文档类型（影响积分奖励）
    - description: 文档描述（选填）
    
    上传后进入待审核状态，审核通过后根据分类配置自动发放拓拓币
    """
    emp_id = current_user.get("emp_id")
    if not emp_id:
        raise HTTPException(status_code=400, detail="用户信息异常")

    # 验证文件类型
    allowed_extensions = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".txt", ".md"}
    file_ext = os.path.splitext(file.filename or "")[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file_ext}")

    # 读取文件内容并验证大小 (50MB)
    file_content = await file.read()
    file_size = len(file_content)
    if file_size > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件大小不能超过 50MB")

    # 生成唯一文件名并保存
    unique_filename = f"{uuid.uuid4().hex}{file_ext}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)
    with open(file_path, "wb") as f:
        f.write(file_content)

    # 获取分类的积分规则
    category = db.query(CategoryConfig).filter(CategoryConfig.id == category_id).first()
    # coins_reward = category.coins_reward if category and category.coins_reward else 5

    category_name = category.category_name if category else None
    category_coins = category.coins_reward if category else None

    # 根据分类名称计算拓拓币（覆盖数据库配置）
    coins_reward = calculate_coins_by_category(category_name, category_coins)

    # 格式化文件大小
    if file_size < 1024:
        file_size_str = f"{file_size} B"
    elif file_size < 1024 * 1024:
        file_size_str = f"{file_size / 1024:.1f} KB"
    else:
        file_size_str = f"{file_size / (1024 * 1024):.1f} MB"

    doc = KnowledgeDocument(
        title=title,
        category_id=category_id,
        doc_type=doc_type,
        file_name=file.filename,
        file_size=file_size_str,
        file_path=file_path,
        file_unique_key=f"{file_path}{file.filename}",
        author_id=emp_id,
        description=description,
        status=DocStatus.PENDING,
        coins_earned=coins_reward,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    return {
        "message": "文档上传成功，等待审核",
        "document_id": doc.id,
        "expected_coins": coins_reward,
        "file_name": file.filename,
        "file_size": file_size_str,
    }


# ─── 文档审核 ───────────────────────────────────────────────────────────────────

@router.post("/documents/review", summary="审核文档")
async def review_document(
    body: ReviewDocumentRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_admin_or_knowledge_admin),
):
    """
    审核文档
    - approved: 通过，自动发放拓拓币
    - rejected: 驳回
    """
    doc_id = body.doc_id
    action = body.action
    note = body.note
    doc = db.query(KnowledgeDocument).filter(KnowledgeDocument.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    if doc.status != DocStatus.PENDING:
        raise HTTPException(status_code=400, detail="该文档已审核")

    reviewer_id = current_user.get("emp_id")
    if not reviewer_id:
        raise HTTPException(status_code=400, detail="审核人信息异常")

    # 更新文档状态
    doc.status = DocStatus.APPROVED if action == "approved" else DocStatus.REJECTED
    doc.updated_at = datetime.now()

    # 创建审核记录
    review = DocumentReviewRecord(
        doc_id=doc_id,
        reviewer_id=reviewer_id,
        action=DocStatus.APPROVED if action == "approved" else DocStatus.REJECTED,
        note=note,
    )
    db.add(review)

    # 审核通过时发放积分
    if action == "approved" and doc.coins_earned > 0:
        from services.coin_service import CoinService
        try:
            CoinService.reward_for_upload(db, doc.author_id, doc.coins_earned, doc.title, doc.id)
        except ValueError as e:
            pass  # 积分发放失败不阻塞审核流程

    db.commit()

    action_text = "通过" if action == "approved" else "驳回"
    return {"message": f"文档已{action_text}", "doc_id": doc_id}


# ─── 待审核数量 ─────────────────────────────────────────────────────────────────

@router.get("/documents/pending/count", summary="获取待审核文档数量")
async def get_pending_count(db: Session = Depends(get_db)):
    """获取待审核文档数量"""
    count = db.query(KnowledgeDocument).filter(KnowledgeDocument.status == DocStatus.PENDING).count()
    return {"count": count}


# ─── 知识统计 ───────────────────────────────────────────────────────────────────

@router.get("/stats", summary="获取知识统计信息")
async def get_stats(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_admin_or_knowledge_admin),
):
    """获取知识库统计信息"""
    total = db.query(KnowledgeDocument).count()
    pending = db.query(KnowledgeDocument).filter(KnowledgeDocument.status == DocStatus.PENDING).count()
    approved = db.query(KnowledgeDocument).filter(KnowledgeDocument.status == DocStatus.APPROVED).count()
    rejected = db.query(KnowledgeDocument).filter(KnowledgeDocument.status == DocStatus.REJECTED).count()

    # 分类统计（统计所有等级目录的文档数目）
    all_categories = db.query(CategoryConfig).filter(CategoryConfig.status == 1).all()
    category_stats = []
    for cat in all_categories:
        count = db.query(KnowledgeDocument).filter(KnowledgeDocument.category_id == cat.id).count()
        category_stats.append({
            "id": cat.id,
            "name": cat.category_name,
            "level": cat.level,
            "parent_id": cat.parent_id,
            "count": count
        })

    return {
        "total_docs": total,
        "pending_count": pending,
        "approved_count": approved,
        "rejected_count": rejected,
        "category_stats": category_stats,
    }


# ─── 上传文件同步 ───────────────────────────────────────────────────────────────

class FileSyncItem(BaseModel):
    """单个文件项 - 知识中心推送格式"""
    fileApprovalId: str       # 文件审批ID（UUID）
    fileName: str             # 原始文件名
    filePath: str             # 知识库中的文件完整路径
    uploadDir: str            # 上传目录路径
    uploadType: str           # 知识分类
    createUserCode: str       # 创建人工号
    createUserName: str       # 创建人姓名
    createUserGroup: str = "" # 创建人部门
    fileUrl: Optional[str] = ""  # 文件URL地址
    fileUniqueKey: Optional[str] = ""  # 文件唯一标识(file_path+file_name)


class UploadSyncRequest(BaseModel):
    """上传文件同步请求 - 知识中心推送报文格式"""
    fileList: List[FileSyncItem]


def sync_files_to_knowledge(db: Session, file_list: list) -> dict:
    """
    将文件信息同步到 knowledge_document 表（可复用方法）
    
    - 根据 file_unique_key (file_path + file_name) 避免重复插入
    - 支持保存 file_url 字段
    - 从 filePath 提取最后一个目录名作为 category_id
    
    Args:
        db: 数据库会话
        file_list: 文件列表，每项需包含 filePath, fileName, uploadType, createUserCode, fileUrl 等字段
    
    Returns:
        dict: {total, success, skipped, failed, details}
    """
    results = []
    
    for file_item in file_list:
        try:
            file_path = file_item.filePath
            file_name = file_item.fileName
            file_url = getattr(file_item, 'fileUrl', '') or ''
            
            # 检查唯一键是否已存在（优先使用传入的 fileUniqueKey，否则拼接 filePath + fileName）
            file_unique_key = getattr(file_item, 'fileUniqueKey', '') or ''
            if not file_unique_key:
                file_unique_key = f"{file_path}/{file_name}"
            existing_doc = db.query(KnowledgeDocument).filter(
                KnowledgeDocument.file_unique_key == file_unique_key
            ).first()
            
            if existing_doc:
                # 如果已存在，更新 file_url（如果有新值）
                if file_url and existing_doc.file_url != file_url:
                    existing_doc.file_url = file_url
                    existing_doc.updated_at = datetime.now()
                results.append({
                    "fileApprovalId": file_item.fileApprovalId,
                    "status": "skipped",
                    "document_id": existing_doc.id,
                    "message": f"文档已存在（唯一键：{file_unique_key}）"
                })
                continue
            
            # 从 filePath 中提取最后一个目录名
            path_parts = file_path.strip('/').split('/')
            if len(path_parts) >= 2:
                last_dir_name = path_parts[-2]
            else:
                last_dir_name = None
            
            # 根据目录名查找 category_id
            category_id = None
            if last_dir_name:
                category = db.query(CategoryConfig).filter(
                    CategoryConfig.category_name == last_dir_name
                ).first()
                if category:
                    category_id = category.id
            
            # 根据 createUserCode 查找员工 ID
            author_id = None
            if file_item.createUserCode:
                employee = db.query(Employee).filter(
                    Employee.emp_no == file_item.createUserCode
                ).first()
                if employee:
                    author_id = employee.id
            
            if not author_id:
                results.append({
                    "fileApprovalId": file_item.fileApprovalId,
                    "status": "error",
                    "message": f"找不到工号 {file_item.createUserCode} 对应的员工"
                })
                continue
            
            # 创建知识文档记录
            doc = KnowledgeDocument(
                title=file_name,
                category_id=category_id,
                doc_type=file_item.uploadType,
                file_name=file_name,
                file_path=file_path,
                file_unique_key=file_unique_key,
                file_url=file_url,
                author_id=author_id,
                status=DocStatus.APPROVED,
                coins_earned=calculate_coins_by_category(last_dir_name, 0),
            )
            db.add(doc)
            db.flush()
            
            results.append({
                "fileApprovalId": file_item.fileApprovalId,
                "status": "success",
                "document_id": doc.id,
                "category_id": category_id,
                "category_name": last_dir_name,
                "file_path": file_path,
                "file_url": file_url
            })
            
        except Exception as e:
            results.append({
                "fileApprovalId": file_item.fileApprovalId,
                "status": "error",
                "message": str(e)
            })
    
    db.commit()
    
    success_count = sum(1 for r in results if r["status"] == "success")
    skipped_count = sum(1 for r in results if r["status"] == "skipped")
    fail_count = len(results) - success_count - skipped_count
    
    return {
        "total": len(results),
        "success": success_count,
        "skipped": skipped_count,
        "failed": fail_count,
        "details": results
    }


@router.post("/upload_sync", summary="上传文件同步到知识库文档表")
async def upload_sync_to_knowledge(
    request: UploadSyncRequest,
    db: Session = Depends(get_db),
):
    """
    上传文件同步接口：将文件信息同步到 knowledge_document 表
    
    - filePath 格式：/品种报告/农产品/豆粕/fileName.pdf
    - category_id 取 filePath 中文件名前最后一个目录名称对应的 category_id（如：豆粕）
    - file_path 存完整路径
    - 根据 file_unique_key (file_path + file_name) 避免重复插入
    """
    result = sync_files_to_knowledge(db, request.fileList)
    
    code = 0 if result["failed"] == 0 else -1
    return {
        "code": code,
        "message": f"同步完成，成功 {result['success']} 条，跳过 {result['skipped']} 条，失败 {result['failed']} 条",
        "data": result["details"]
    }


# ─── 更新文件URL ───────────────────────────────────────────────────────────────

class UpdateFileUrlRequest(BaseModel):
    """更新文件URL请求"""
    file_path: str   # 文件存储路径
    file_name: str   # 文件名
    file_url: str    # 新的文件URL地址


@router.put("/documents/up-file-url", summary="根据文件路径和文件名更新文件URL")
async def update_document_file_url(
    request: UpdateFileUrlRequest,
    db: Session = Depends(get_db),
):
    """
    根据唯一键 file_unique_key（file_path + file_name 拼接）更新 knowledge_document 表中的 file_url 字段

    - file_path: 文件存储路径
    - file_name: 文件名
    - file_url: 新的文件URL地址
    """
    file_unique_key = f"{request.file_path}/{request.file_name}"
    doc = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_unique_key == file_unique_key,
    ).first()

    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"未找到 file_unique_key={file_unique_key} 对应的文档"
        )

    doc.file_url = request.file_url
    doc.updated_at = datetime.now()
    db.commit()
    db.refresh(doc)

    return {
        "code": 0,
        "message": "文件URL更新成功",
        "data": {
            "id": doc.id,
            "file_path": doc.file_path,
            "file_name": doc.file_name,
            "file_unique_key": doc.file_unique_key,
            "file_url": doc.file_url,
        }
    }


# ─── 批量更新文件URL ──────────────────────────────────────────────────────────

class BatchUpdateFileUrlItem(BaseModel):
    """批量更新文件URL - 单条记录"""
    file_path: str   # 文件存储路径
    file_name: str   # 文件名
    file_url: str    # 新的文件URL地址


class BatchUpdateFileUrlRequest(BaseModel):
    """批量更新文件URL请求"""
    fileList: List[BatchUpdateFileUrlItem]


@router.put("/documents/batch-up-file-url", summary="批量更新文件URL")
async def batch_update_document_file_url(
    request: BatchUpdateFileUrlRequest,
    db: Session = Depends(get_db),
):
    """
    批量更新 knowledge_document 表中的 file_url 字段

    - 根据 file_path + file_name 拼接唯一键匹配文档
    - 支持一次更新上千条记录
    - 每 500 条批量提交一次事务，避免长事务锁表
    - file_url 为空的记录自动跳过

    请求体：
    ```json
    {
      "fileList": [
        {"file_path": "/路径/", "file_name": "文件.pdf", "file_url": "https://..."},
        ...
      ]
    }
    ```
    """
    if not request.fileList:
        return {"code": 0, "message": "文件列表为空，无需更新", "data": {"total": 0, "updated": 0, "not_found": 0}}

    # 1. 构建 unique_key -> file_url 映射
    url_map = {}
    for item in request.fileList:
        if not item.file_url:
            continue
        unique_key = f"{item.file_path}/{item.file_name}"
        url_map[unique_key] = item.file_url

    total = len(url_map)
    if total == 0:
        return {"code": 0, "message": "所有记录 file_url 均为空，无需更新", "data": {"total": 0, "updated": 0, "not_found": 0}}

    # 2. 批量查询所有匹配的文档（一次 SQL 查出）
    unique_keys = list(url_map.keys())
    existing_docs = db.query(KnowledgeDocument).filter(
        KnowledgeDocument.file_unique_key.in_(unique_keys)
    ).all()

    # 3. 构建 unique_key -> doc 映射
    doc_map = {doc.file_unique_key: doc for doc in existing_docs}

    # 4. 批量更新
    updated = 0
    not_found_keys = []
    now = datetime.now()

    for unique_key, new_url in url_map.items():
        doc = doc_map.get(unique_key)
        if not doc:
            not_found_keys.append(unique_key)
            continue
        if doc.file_url != new_url:
            doc.file_url = new_url
            doc.updated_at = now
            updated += 1

    # 5. 分批提交（每 500 条 flush 一次，避免大事务）
    BATCH_SIZE = 500
    if updated > 0:
        for i in range(0, len(existing_docs), BATCH_SIZE):
            db.flush()
        db.commit()

    return {
        "code": 0,
        "message": f"批量更新完成，成功 {updated} 条，未找到 {len(not_found_keys)} 条",
        "data": {
            "total": total,
            "updated": updated,
            "not_found": len(not_found_keys),
            "not_found_keys": not_found_keys[:20] if not_found_keys else [],
        }
    }
