"""
知识中台 - 种子数据初始化
"""
from datetime import date, datetime
from sqlalchemy.orm import Session
from db.models import (
    Department, Employee, CoinAccount, CategoryConfig,
    EmployeeLevel, DocStatus
)
from config.settings import settings


def seed_departments(db: Session):
    """初始化部门数据"""
    if db.query(Department).count() > 0:
        return

    departments = [
        {"dept_code": "D001", "dept_name": "数字科技部", "sort_order": 1},
        {"dept_code": "D002", "dept_name": "油脂油料事业部", "sort_order": 2},
        {"dept_code": "D003", "dept_name": "粮食事业部", "sort_order": 3},
        {"dept_code": "D004", "dept_name": "研究中心", "sort_order": 4},
        {"dept_code": "D005", "dept_name": "风险管理部", "sort_order": 5},
        {"dept_code": "D006", "dept_name": "物流仓储部", "sort_order": 6},
        {"dept_code": "D007", "dept_name": "法务合规部", "sort_order": 7},
        {"dept_code": "D008", "dept_name": "市场部", "sort_order": 8},
        {"dept_code": "D009", "dept_name": "国际贸易部", "sort_order": 9},
        {"dept_code": "D010", "dept_name": "采购部", "sort_order": 10},
        {"dept_code": "D011", "dept_name": "品质管理部", "sort_order": 11},
        {"dept_code": "D012", "dept_name": "期货部", "sort_order": 12},
        {"dept_code": "D013", "dept_name": "人力资源部", "sort_order": 13},
        {"dept_code": "D014", "dept_name": "财务部", "sort_order": 14},
        {"dept_code": "D015", "dept_name": "战略发展部", "sort_order": 15},
    ]

    for dept_data in departments:
        dept = Department(**dept_data)
        db.add(dept)

    db.commit()
    print(f"[种子数据] 已创建 {len(departments)} 个部门")


def seed_employees(db: Session):
    """初始化员工数据"""
    if db.query(Employee).count() > 0:
        return

    # 获取部门映射
    depts = {d.dept_name: d for d in db.query(Department).all()}

    employees = [
        # 管理员
        {"emp_no": "EMP001", "emp_name": "王建平", "level": EmployeeLevel.MIDDLE, "title": "数字化总监", "dept_id": depts["数字科技部"].id},
        # 知识管理员
        {"emp_no": "EMP002", "emp_name": "陈思雨", "level": EmployeeLevel.NORMAL, "title": "研究员", "dept_id": depts["研究中心"].id},
        # 普通用户
        {"emp_no": "EMP003", "emp_name": "刘建国", "level": EmployeeLevel.NORMAL, "title": "高级交易员", "dept_id": depts["油脂油料事业部"].id},
        # 其他员工
        {"emp_no": "EMP004", "emp_name": "赵磊", "level": EmployeeLevel.NORMAL, "title": "业务经理", "dept_id": depts["粮食事业部"].id},
        {"emp_no": "EMP005", "emp_name": "孙志远", "level": EmployeeLevel.MIDDLE, "title": "风控经理", "dept_id": depts["风险管理部"].id},
        {"emp_no": "EMP006", "emp_name": "张海涛", "level": EmployeeLevel.NORMAL, "title": "物流专员", "dept_id": depts["物流仓储部"].id},
        {"emp_no": "EMP007", "emp_name": "李法务", "level": EmployeeLevel.NORMAL, "title": "法务专员", "dept_id": depts["法务合规部"].id},
        {"emp_no": "EMP008", "emp_name": "叶明", "level": EmployeeLevel.NORMAL, "title": "市场专员", "dept_id": depts["市场部"].id},
        {"emp_no": "EMP009", "emp_name": "王斌宇", "level": EmployeeLevel.NORMAL, "title": "贸易专员", "dept_id": depts["国际贸易部"].id},
        {"emp_no": "EMP010", "emp_name": "廖桂", "level": EmployeeLevel.MIDDLE, "title": "市场经理", "dept_id": depts["市场部"].id},
        {"emp_no": "EMP011", "emp_name": "郭勇", "level": EmployeeLevel.NORMAL, "title": "采购专员", "dept_id": depts["采购部"].id},
        {"emp_no": "EMP012", "emp_name": "冯静", "level": EmployeeLevel.HIGH, "title": "副总经理", "dept_id": depts["油脂油料事业部"].id},
        {"emp_no": "EMP013", "emp_name": "袁兰雪", "level": EmployeeLevel.NORMAL, "title": "业务专员", "dept_id": depts["油脂油料事业部"].id},
        {"emp_no": "EMP014", "emp_name": "许浩强", "level": EmployeeLevel.MIDDLE, "title": "品质经理", "dept_id": depts["品质管理部"].id},
        {"emp_no": "EMP015", "emp_name": "卢英玉", "level": EmployeeLevel.HIGH, "title": "品质总监", "dept_id": depts["品质管理部"].id},
    ]

    for emp_data in employees:
        emp = Employee(**emp_data)
        db.add(emp)
        db.flush()

        # 创建对应的拓拓币账户
        quota = settings.QUOTA_NORMAL
        if emp_data["level"] == EmployeeLevel.MIDDLE:
            quota = settings.QUOTA_MIDDLE
        elif emp_data["level"] == EmployeeLevel.HIGH:
            quota = settings.QUOTA_HIGH

        account = CoinAccount(
            emp_id=emp.id,
            balance=quota,  # 初始余额为月配额
            monthly_quota=quota,
            total_income=quota,
            last_grant_date=date.today()
        )
        db.add(account)

    db.commit()
    print(f"[种子数据] 已创建 {len(employees)} 个员工及其拓拓币账户")


def seed_categories(db: Session):
    """初始化知识分类配置 - 按《知识中台虚拟三级目录_v2》"""
    if db.query(CategoryConfig).filter(CategoryConfig.status == 1).count() > 0:
        return

    # 完整三级目录结构 (code, name, level, sort, coins_reward, children)
    structure = [
        ("cat_01", "规章制度", 1, 1, None, [
            ("cat_01_01", "客户管理类", 2, 1, 0, []),
            ("cat_01_02", "安全管理类", 2, 2, 0, []),
            ("cat_01_03", "信息管理类", 2, 3, 0, []),
            ("cat_01_04", "纪检审计类", 2, 4, 0, []),
            ("cat_01_05", "党建群团类", 2, 5, 0, []),
            ("cat_01_06", "经营管理类", 2, 6, 0, []),
            ("cat_01_07", "法人治理类", 2, 7, 0, []),
            ("cat_01_08", "综合管理类", 2, 8, 0, []),
            ("cat_01_09", "风控法务类", 2, 9, 0, []),
            ("cat_01_10", "人力资源类", 2, 10, 0, []),
            ("cat_01_11", "财务管理类", 2, 11, 0, [("cat_01_11_01", "报销规范", 3, 1, 0, [])]),
            ("cat_01_12", "物流管理类", 2, 12, 0, []),
            ("cat_01_13", "投资管理类", 2, 13, 0, []),
            ("cat_01_14", "信息披露类", 2, 14, 0, []),
            ("cat_01_15", "资金管理类", 2, 15, 0, []),
            ("cat_01_16", "招采管理类", 2, 16, 0, [("cat_01_16_01", "招采规范", 3, 1, 0, [])]),
        ]),
        ("cat_02", "会议纪要", 1, 2, None, [
            ("cat_02_01", "公司纪要", 2, 1, 0, []),
            ("cat_02_02", "创新主题纪要", 2, 2, 0, []),
            ("cat_02_03", "战略主题纪要", 2, 3, 0, []),
            ("cat_02_04", "经营主题纪要", 2, 4, 0, []),
            ("cat_02_05", "风控主题纪要", 2, 5, 0, []),
        ]),
        ("cat_03", "品种报告", 1, 3, None, [
            ("cat_03_01", "黑色", 2, 1, 10, [("cat_03_01_01", "螺纹钢", 3, 1, 10, []), ("cat_03_01_02", "钢坯", 3, 2, 10, []), ("cat_03_01_03", "焦煤", 3, 3, 10, []), ("cat_03_01_04", "焦炭", 3, 4, 10, []), ("cat_03_01_05", "动力煤", 3, 5, 10, []), ("cat_03_01_06", "铁矿石", 3, 6, 10, [])]),
            ("cat_03_02", "有色金属", 2, 2, 10, [("cat_03_02_01", "铜", 3, 1, 10, []), ("cat_03_02_02", "铝", 3, 2, 10, []), ("cat_03_02_03", "氧化铝", 3, 3, 10, []), ("cat_03_02_04", "锌", 3, 4, 10, []), ("cat_03_02_05", "铅", 3, 5, 10, []), ("cat_03_02_06", "镍", 3, 6, 10, []), ("cat_03_02_07", "锡", 3, 7, 10, []), ("cat_03_02_08", "工业硅", 3, 8, 10, []), ("cat_03_02_09", "稀土", 3, 9, 10, [])]),
            ("cat_03_03", "能源化工", 2, 3, 10, [("cat_03_03_01", "原油", 3, 1, 10, []), ("cat_03_03_02", "成品油", 3, 2, 10, []), ("cat_03_03_03", "天然气", 3, 3, 10, []), ("cat_03_03_04", "LNG", 3, 4, 10, []), ("cat_03_03_05", "甲醇", 3, 5, 10, []), ("cat_03_03_06", "丙烯", 3, 6, 10, []), ("cat_03_03_07", "橡胶", 3, 7, 10, [])]),
            ("cat_03_04", "农产品", 2, 4, 10, [("cat_03_04_01", "豆粕", 3, 1, 10, []), ("cat_03_04_02", "豆油", 3, 2, 10, []), ("cat_03_04_03", "棕榈油", 3, 3, 10, [])]),
            ("cat_03_05", "再生资源", 2, 5, 10, [("cat_03_05_01", "废钢", 3, 1, 10, []), ("cat_03_05_02", "废铜", 3, 2, 10, []), ("cat_03_05_03", "废铝", 3, 3, 10, [])]),
            ("cat_03_06", "新能源", 2, 6, 10, [("cat_03_06_01", "锂", 3, 1, 10, []), ("cat_03_06_02", "正极材料", 3, 2, 10, []), ("cat_03_06_03", "负极材料", 3, 3, 10, []), ("cat_03_06_04", "电池材料", 3, 4, 10, [])]),
            ("cat_03_07", "综合研究", 2, 7, 10, []),
        ]),
        ("cat_04", "研究资料", 1, 4, None, [
            ("cat_04_01", "市场调研", 2, 1, 10, []),
            ("cat_04_02", "行业研究", 2, 2, 10, []),
            ("cat_04_03", "研究资料", 2, 3, 10, []),
            ("cat_04_04", "企业案例", 2, 4, 10, []),
            ("cat_04_05", "业务模式", 2, 5, 10, []),
            ("cat_04_06", "区域市场", 2, 6, 10, []),
        ]),
        ("cat_05", "市场情报", 1, 5, None, [
            ("cat_05_01", "价格行情", 2, 1, 8, []),
            ("cat_05_02", "产区动态", 2, 2, 8, []),
            ("cat_05_03", "港口库存", 2, 3, 8, []),
            ("cat_05_04", "船期货盘", 2, 4, 8, []),
            ("cat_05_05", "政策动态", 2, 5, 8, []),
            ("cat_05_06", "行业研究", 2, 6, 8, []),
            ("cat_05_07", "市场调研", 2, 7, 8, []),
            ("cat_05_08", "竞争分析", 2, 8, 8, []),
        ]),
        ("cat_06", "客户资料", 1, 6, None, [
            ("cat_06_01", "客户档案", 2, 1, 8, []),
            ("cat_06_02", "客户画像", 2, 2, 8, []),
            ("cat_06_03", "供应商评估", 2, 3, 8, []),
            ("cat_06_04", "合作记录", 2, 4, 8, []),
        ]),
        ("cat_07", "合同模板", 1, 7, None, [
            ("cat_07_01", "合同模板", 2, 1, 0, []),
            ("cat_07_02", "商务条款", 2, 2, 0, []),
            ("cat_07_03", "谈判资料", 2, 3, 0, []),
            ("cat_07_04", "合同审查规则", 2, 4, 0, []),
        ]),
        ("cat_08", "风险合规", 1, 8, None, [
            ("cat_08_01", "法律法规", 2, 1, 0, [("cat_08_01_01", "宪法", 3, 1, 0, []), ("cat_08_01_02", "立法解释", 3, 2, 0, []), ("cat_08_01_03", "法律", 3, 3, 0, []), ("cat_08_01_04", "行政法规", 3, 4, 0, []), ("cat_08_01_05", "监察法规", 3, 5, 0, []), ("cat_08_01_06", "批准条约的决定", 3, 6, 0, []), ("cat_08_01_07", "两高司法解释", 3, 7, 0, []), ("cat_08_01_08", "两高司法文件", 3, 8, 0, []), ("cat_08_01_09", "指导性案例", 3, 9, 0, [])]),
            ("cat_08_02", "政策前沿", 2, 2, 0, [("cat_08_02_01", "最新政策", 3, 1, 0, []), ("cat_08_02_02", "行业动态", 3, 2, 0, [])]),
            ("cat_08_03", "风险案例", 2, 3, 0, []),
            ("cat_08_04", "两张清单", 2, 4, 0, []),
        ]),
        ("cat_09", "物流仓储资料", 1, 9, None, [
            ("cat_09_01", "供应商资料", 2, 1, 0, []),
            ("cat_09_02", "仓储资源", 2, 2, 0, []),
            ("cat_09_03", "运力与路线", 2, 3, 0, []),
            ("cat_09_04", "物流案例", 2, 4, 0, []),
        ]),
        ("cat_10", "企业文化", 1, 10, None, []),
        ("cat_11", "人力资源", 1, 11, None, [
            ("cat_11_01", "培训资料", 2, 1, 0, [("cat_11_01_01", "事业部任职资格", 3, 1, 0, [])]),
        ]),
        ("cat_12", "数字化支持", 1, 12, None, [
            ("cat_12_01", "系统操作手册", 2, 1, 0, [("cat_12_01_01", "办公系统（门户、OA）", 3, 1, 0, []), ("cat_12_01_02", "数字化供应链运营平台（DSCM）", 3, 2, 0, []), ("cat_12_01_03", "客户管理系统（CRM）", 3, 3, 0, []), ("cat_12_01_04", "价格风险管理系统（PRM）", 3, 4, 0, []), ("cat_12_01_05", "人力资源系统（HR）", 3, 5, 0, []), ("cat_12_01_06", "物流金融平台（FMS）", 3, 6, 0, []), ("cat_12_01_07", "主数据管理系统（MDM）", 3, 7, 0, []), ("cat_12_01_08", "司库系统（ATS）", 3, 8, 0, []), ("cat_12_01_09", "报销系统", 3, 9, 0, []), ("cat_12_01_10", "风险管理系统", 3, 10, 0, [])]),
            ("cat_12_02", "系统 FAQ", 2, 2, 0, []),
        ]),
    ]

    def insert_node(node, parent_id=None):
        code, name, level, sort, coins, children = node
        cat = CategoryConfig(
            category_code=code, category_name=name, level=level,
            sort_order=sort, coins_reward=coins, parent_id=parent_id, status=1
        )
        db.add(cat)
        db.flush()
        for child in children:
            insert_node(child, cat.id)

    for node in structure:
        insert_node(node)

    db.commit()
    total = db.query(CategoryConfig).filter(CategoryConfig.status == 1).count()
    print(f"[种子数据] 已创建知识分类配置（129条三级目录结构）")


def seed_all(db: Session):
    """执行所有种子数据初始化"""
    seed_departments(db)
    seed_employees(db)
    seed_categories(db)
    print("[种子数据] 初始化完成！")
