"""
知识中台 - 拓拓币服务
处理积分发放、消耗、查询等业务逻辑
"""
import logging
from datetime import datetime, date
from typing import Optional, List, Tuple
from sqlalchemy.orm import Session
from db.models import (
    CoinAccount, CoinTransaction, CoinGrantRecord, Employee, Department,
    TransactionType, TransactionSource, EmployeeLevel, SpecialQuotaRequest,
    RequestStatus, KnowledgeDocument
)
from config.settings import settings

logger = logging.getLogger(__name__)


class CoinService:
    """拓拓币业务服务"""

    @staticmethod
    def get_account_by_emp_id(db: Session, emp_id: int) -> Optional[CoinAccount]:
        """根据员工ID获取拓拓币账户"""
        return db.query(CoinAccount).filter(CoinAccount.emp_id == emp_id).first()

    @staticmethod
    def get_balance(db: Session, emp_id: int) -> dict:
        """获取积分余额概览"""
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account:
            return {"balance": 0, "monthly_quota": 0, "total_income": 0, "total_expense": 0}

        # 计算下次发放日期
        today = date.today()
        next_month_first = today.replace(day=1, month=today.month % 12 + 1, year=today.year + (1 if today.month == 12 else 0))
        next_grant_date = next_month_first.strftime("%Y年%m月%d日")

        # 本月收入/支出
        month_start = today.replace(day=1)
        month_income = db.query(CoinTransaction).filter(
            CoinTransaction.account_id == account.id,
            CoinTransaction.type == TransactionType.INCOME,
            CoinTransaction.source != TransactionSource.MONTHLY_QUOTA,
            CoinTransaction.created_at >= month_start
        ).with_entities(CoinTransaction.amount).all()
        month_income_total = sum(t[0] for t in month_income)

        month_expense = db.query(CoinTransaction).filter(
            CoinTransaction.account_id == account.id,
            CoinTransaction.type == TransactionType.EXPENSE,
            CoinTransaction.created_at >= month_start
        ).with_entities(CoinTransaction.amount).all()
        month_expense_total = sum(t[0] for t in month_expense)

        return {
            "balance": account.balance,
            "monthly_quota": account.monthly_quota,
            "total_income": account.total_income,
            "total_expense": account.total_expense,
            "month_income": month_income_total,
            "month_expense": month_expense_total,
            "last_grant_date": account.last_grant_date,
            "next_grant_date": next_grant_date,
        }

    @staticmethod
    def get_balance_by_emp_id(db: Session, emp_id: int) -> dict:
        """根据员工ID获取积分余额概览（管理员调用）"""
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account:
            return {
                "balance": 0,
                "monthly_quota": 0,
                "total_income": 0,
                "total_expense": 0,
                "month_income": 0,
                "month_expense": 0,
                "last_grant_date": None,
                "next_grant_date": None,
            }

        today = date.today()
        # 下次发放日期：下月1日
        next_month_first = today.replace(day=1, month=today.month % 12 + 1, year=today.year + (1 if today.month == 12 else 0))
        next_grant_date = next_month_first.strftime("%Y年%m月%d日")

        # 本月收入/支出
        month_start = today.replace(day=1)
        month_income_total = sum(
            t[0] for t in db.query(CoinTransaction).filter(
                CoinTransaction.account_id == account.id,
                CoinTransaction.type == TransactionType.INCOME,
                CoinTransaction.source != TransactionSource.MONTHLY_QUOTA,
                CoinTransaction.created_at >= month_start
            ).with_entities(CoinTransaction.amount).all()
        )
        month_expense_total = sum(
            t[0] for t in db.query(CoinTransaction).filter(
                CoinTransaction.account_id == account.id,
                CoinTransaction.type == TransactionType.EXPENSE,
                CoinTransaction.created_at >= month_start
            ).with_entities(CoinTransaction.amount).all()
        )

        return {
            "balance": account.balance,
            "monthly_quota": account.monthly_quota,
            "total_income": account.total_income,
            "total_expense": account.total_expense,
            "month_income": month_income_total,
            "month_expense": month_expense_total,
            "last_grant_date": account.last_grant_date.isoformat() if account.last_grant_date else None,
            "next_grant_date": next_grant_date,
        }

    @staticmethod
    def get_transactions(db: Session, emp_id: int,
                         tx_type: Optional[str] = None) -> list:
        """获取交易流水（不分页，返回全部），直接用 emp_id 查询"""
        query = db.query(CoinTransaction).filter(CoinTransaction.emp_id == emp_id)
        if tx_type:
            query = query.filter(CoinTransaction.type == tx_type)

        items = query.order_by(CoinTransaction.created_at.desc()).all()
        return items

    @staticmethod
    def grant_coins(db: Session, grantee_id: int, granter_id: int, amount: int,
                    reason: str = "管理员手动补发", grant_type: str = "manual") -> dict:
        """
        手动发放拓拓币
        - 更新账户余额
        - 创建交易流水
        - 创建发放记录
        """
        account = CoinService.get_account_by_emp_id(db, grantee_id)
        if not account:
            raise ValueError("该员工尚未开通拓拓币账户")

        # 更新账户
        account.balance += amount
        account.total_income += amount
        account.updated_at = datetime.now()

        # 创建交易流水
        tx = CoinTransaction(
            account_id=account.id,
            emp_id=grantee_id,
            type=TransactionType.INCOME,
            source=TransactionSource.MANUAL_GRANT if grant_type == "manual" else TransactionSource.SPECIAL_GRANT,
            amount=amount,
            balance_after=account.balance,
            description=reason,
            operator_id=granter_id,
        )
        db.add(tx)

        # 创建发放记录
        record = CoinGrantRecord(
            grantee_id=grantee_id,
            granter_id=granter_id,
            amount=amount,
            reason=reason,
            grant_type=grant_type,
        )
        db.add(record)
        db.commit()

        return {"account": account, "transaction": tx, "record": record}

    @staticmethod
    def consume_coins(db: Session, emp_id: int, amount: int, description: str,
                      ref_type: str = None, ref_id: int = None) -> dict:
        """
        消耗拓拓币（调用智能应用时）
        - 检查余额
        - 扣减余额
        - 创建交易流水
        """
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account:
            raise ValueError("账户不存在")
        if account.balance < amount:
            raise ValueError(f"余额不足，当前余额 {account.balance}，需要 {amount}")

        # 扣减
        account.balance -= amount
        account.total_expense += amount
        account.updated_at = datetime.now()

        # 交易流水
        tx = CoinTransaction(
            account_id=account.id,
            emp_id=emp_id,
            type=TransactionType.EXPENSE,
            source=TransactionSource.APP_CONSUME,
            amount=amount,
            balance_after=account.balance,
            description=description,
            ref_type=ref_type,
            ref_id=ref_id,
        )
        db.add(tx)
        db.commit()

        return {"account": account, "transaction": tx}

    @staticmethod
    def get_account_by_emp_no(db: Session, user_id: str) -> Optional[CoinAccount]:
        """根据user_id(emp_no工号)获取拓拓币账户，先按emp_no查找，再按emp_id查找"""
        logger.info(f"[get_account_by_emp_no] 开始查找用户, user_id={user_id}++++++++++++++++++++++++++++++++++++++++")
        
        # 先作为emp_no(工号)查找
        emp = db.query(Employee).filter(Employee.emp_no == user_id).first()
        logger.info(f"[get_account_by_emp_no] 按emp_no查找: emp={emp.id if emp else None}, emp_no={emp.emp_no if emp else None} ++++++++++++++++++++++++++++++++++++++++++")
        
        if emp:
            account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
            logger.info(f"[get_account_by_emp_no] 按emp_id查找账户: emp_id={emp.id}, account={account.id if account else None}, balance={account.balance if account else None}+++++++++++++++++++++++++++++++++")
            if account:
                logger.info(f"[get_account_by_emp_no] 找到账户(通过emp_no), user_id={user_id}, account_id={account.id}++++++++++++++++++++++++++++++++++++")
                return account
        else:
            logger.info(f"[get_account_by_emp_no] 按emp_no未找到员工: user_id={user_id}")
        
        # 再尝试作为emp_id(数字ID)查找
        try:
            emp_id = int(user_id)
            logger.info(f"[get_account_by_emp_no] 尝试作为emp_id查找: emp_id={emp_id} ++++++++++++++++++++++++++++++++++++++++++")
            account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp_id).first()
            if account:
                logger.info(f"[get_account_by_emp_no] 找到账户(通过emp_id), user_id={user_id}, account_id={account.id} ++++++++++++++++++++++++++++++++++++++++++")
                return account
            else:
                logger.info(f"[get_account_by_emp_no] 按emp_id未找到账户: emp_id={emp_id} ++++++++++++++++++++++++++++++++++++++++++")
        except (ValueError, TypeError) as e:
            logger.info(f"[get_account_by_emp_no] user_id无法转为int: user_id={user_id}, error={e}")
            pass
        
        logger.warning(f"[get_account_by_emp_no] 未找到任何账户, user_id={user_id} ++++++++++++++++++++++++++++++++++++++++++")
        return None

    @staticmethod
    def consume_for_intel_report(db: Session, user_id: str, report_name: str,
                                  cost: int = None) -> dict:
        """
        生成智能情报报告扣除拓拓币
        
        Args:
            user_id: 用户工号（如 "zhangsan"）
            report_name: 报告名称
            cost: 消耗额度（由调用方传入，即请求中的 amount）
        """
        from config.settings import settings
        
        # 如果未指定cost，使用配置的默认值
        if cost is None:
            cost = settings.COST_INTEL_REPORT  # 默认20分
        
        account = CoinService.get_account_by_emp_no(db, user_id)
        if not account:
            raise ValueError(f"用户 {user_id} 账户不存在")
        if account.balance < cost:
            raise ValueError(f"余额不足，当前余额 {account.balance}，需要 {cost}")

        # 扣减
        account.balance -= cost
        account.total_expense += cost
        account.updated_at = datetime.now()

        # 交易流水
        tx = CoinTransaction(
            account_id=account.id,
            emp_id=account.emp_id,
            type=TransactionType.EXPENSE,
            source=TransactionSource.INTEL_REPORT,
            amount=cost,
            balance_after=account.balance,
            description=f"生成智能情报《{report_name}》，扣除{cost}拓拓币",
            ref_type="intel_report",
            ref_id=None,
        )
        db.add(tx)
        db.commit()

        return {
            "message": f"成功扣除{cost}拓拓币",
            "coins": cost,
            "balance": account.balance,
            "account": account,
            "transaction": tx
        }

    @staticmethod
    def reward_for_upload(db: Session, emp_id: int, coins: int, doc_title: str, doc_id: int) -> dict:
        """上传文档审核通过后的积分奖励"""
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account:
            raise ValueError("账户不存在")

        account.balance += coins
        account.total_income += coins
        account.updated_at = datetime.now()

        tx = CoinTransaction(
            account_id=account.id,
            emp_id=emp_id,
            type=TransactionType.INCOME,
            source=TransactionSource.UPLOAD_REWARD,
            amount=coins,
            balance_after=account.balance,
            description=f"上传《{doc_title}》审核通过",
            ref_type="document",
            ref_id=doc_id,
        )
        db.add(tx)
        db.commit()

        return {"account": account, "transaction": tx}

    @staticmethod
    def reward_for_doc_category(db: Session, emp_id: int, category_name: str, 
                                 doc_title: str, doc_id: int) -> dict:
        """
        根据文件分类给予拓拓币奖励
        仅对以下三类给予奖励：
        - 研究资料：10分/份（品种研究发掘）
        - 行业信息：8分/份（市场情报、产区动态、港口库存、船期货盘、价格行情）
        - 市场和客户资料：8分/份（客商管理、客户资质档案、供应商评估、合作记录）
        """
        # 定义有奖励的分类及对应分数
        reward_map = {
            # 研究资料类
            "品种研究": settings.COINS_REPORT_ORIGINAL,      # 10分
            # 行业信息类
            "市场情报": settings.COINS_INTEL,                    # 8分
            "产区动态": settings.COINS_INTEL,                    # 8分
            "港口库存": settings.COINS_INTEL,                    # 8分
            "船期货盘": settings.COINS_INTEL,                    # 8分
            "价格行情": settings.COINS_INTEL,                    # 8分
            # 市场和客户资料类
            "客商管理": settings.COINS_INTEL,                    # 8分
            "客户资质档案": settings.COINS_INTEL,                # 8分
            "供应商评估": settings.COINS_INTEL,                  # 8分
            "合作记录": settings.COINS_INTEL,                    # 8分
        }
        
        coins = reward_map.get(category_name, 0)
        if coins == 0:
            return {"message": f"分类'{category_name}'无拓拓币奖励", "coins": 0}
        
        account = CoinService.get_account_by_emp_id(db, emp_id)
        if not account:
            raise ValueError("账户不存在")

        account.balance += coins
        account.total_income += coins
        account.updated_at = datetime.now()

        tx = CoinTransaction(
            account_id=account.id,
            emp_id=emp_id,
            type=TransactionType.INCOME,
            source=TransactionSource.UPLOAD_REWARD,
            amount=coins,
            balance_after=account.balance,
            description=f"上传《{doc_title}》（{category_name}）审核通过，奖励{coins}拓拓币",
            ref_type="document",
            ref_id=doc_id,
        )
        db.add(tx)
        db.commit()

        return {"message": f"成功奖励{coins}拓拓币", "coins": coins, "account": account, "transaction": tx}

    @staticmethod
    def reward_for_file_list(db: Session, file_list: list) -> dict:
        """
        根据文件列表批量给予拓拓币奖励（知识中心推送调用）
        
        每个文件项包含 uploadType（知识分类）和 createUserCode（创建人工号）
        仅对以下分类给予奖励：
        - 研究资料（品种研究发掘）：10分/份
        - 行业信息（市场情报/产区动态/港口库存/船期货盘/价格行情）：8分/份
        - 市场和客户资料（客商管理/客户资质档案/供应商评估/合作记录）：8分/份
        """
        # 定义有奖励的分类及对应分数（使用主分类名称）
        reward_map = {
            "研究资料": settings.COINS_REPORT_ORIGINAL,      # 10分
            "行业信息": settings.COINS_INTEL,                # 8分
            "市场和客户资料": settings.COINS_INTEL,          # 8分
            # 研究资料类
            "品种研究": settings.COINS_REPORT_ORIGINAL,      # 10分
            # 行业信息类
            "市场情报": settings.COINS_INTEL,                    # 8分
            "产区动态": settings.COINS_INTEL,                    # 8分
            "港口库存": settings.COINS_INTEL,                    # 8分
            "船期货盘": settings.COINS_INTEL,                    # 8分
            "价格行情": settings.COINS_INTEL,                    # 8分
            # 市场和客户资料类
            "客商管理": settings.COINS_INTEL,                    # 8分
            "客户资质档案": settings.COINS_INTEL,                # 8分
            "供应商评估": settings.COINS_INTEL,                  # 8分
            "合作记录": settings.COINS_INTEL,                    # 8分
        }

        total_rewarded = 0
        total_files = len(file_list)
        rewarded_files = 0
        skipped_files = 0
        details = []

        for file_item in file_list:
            upload_type = file_item.uploadType
            user_code = file_item.createUserCode
            file_name = file_item.fileName

            coins = reward_map.get(upload_type, 0)
            if coins == 0:
                skipped_files += 1
                details.append({
                    "fileApprovalId": file_item.fileApprovalId,
                    "fileName": file_name,
                    "uploadType": upload_type,
                    "reward": 0,
                    "status": "skipped",
                    "reason": f"分类'{upload_type}'无奖励"
                })
                continue

            # 根据工号查找员工账户
            account = CoinService.get_account_by_emp_no(db, user_code)
            #增加一个 日志 显示 user_code 和 account
            logger.info(f"用户 {user_code} 的账户是 {account}")
            if not account:
                skipped_files += 1
                details.append({
                    "fileApprovalId": file_item.fileApprovalId,
                    "fileName": file_name,
                    "uploadType": upload_type,
                    "reward": 0,
                    "status": "failed",
                    "reason": f"用户 {user_code} 账户不存在"
                })
                continue

            # 更新账户余额
            account.balance += coins
            account.total_income += coins
            account.updated_at = datetime.now()

            # 创建交易流水
            tx = CoinTransaction(
                account_id=account.id,
                emp_id=account.emp_id,
                type=TransactionType.INCOME,
                source=TransactionSource.UPLOAD_REWARD,
                amount=coins,
                balance_after=account.balance,
                description=f"上传《{file_name}》（{upload_type}）奖励{coins}拓拓币",
                ref_type="document",
                ref_id=None,
            )
            db.add(tx)
            total_rewarded += coins
            rewarded_files += 1
            details.append({
                "fileApprovalId": file_item.fileApprovalId,
                "fileName": file_name,
                "uploadType": upload_type,
                "reward": coins,
                "status": "success",
                "balanceAfter": account.balance
            })

        db.commit()

        return {
            "totalFiles": total_files,
            "rewardedFiles": rewarded_files,
            "skippedFiles": skipped_files,
            "totalCoins": total_rewarded,
            "details": details
        }

    @staticmethod
    def monthly_grant_all(db: Session) -> dict:
        """
        月度批量发放（定时任务调用）
        为所有在职员工发放月度配额
        - 高层/中层（level_name前缀包含高层/中层）：发放1000币
        - 普通员工：发放500币
        """
        employees = db.query(Employee).filter(Employee.status == 1).all()
        success = 0
        fail = 0
        today = date.today()

        for emp in employees:
            try:
                # 根据 level_name 判断发放额度
                quota = settings.QUOTA_NORMAL  # 默认500
                if emp.level_name:
                    if emp.level_name.startswith("高层") or emp.level_name.startswith("中层"):
                        quota = settings.QUOTA_HIGH_MIDDLE  # 1000

                # 获取或创建账户
                account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
                if not account:
                    account = CoinAccount(emp_id=emp.id, balance=0, monthly_quota=quota, status=1)
                    db.add(account)
                    db.flush()

                # 更新账户
                # 月初发放时，将上月累计收入和已消耗清零，重新开始统计
                account.total_income = 0
                account.total_expense = 0
                account.balance += quota
                account.monthly_quota = quota
                account.last_grant_date = today
                account.updated_at = datetime.now()

                # 创建交易流水
                tx = CoinTransaction(
                    account_id=account.id,
                    emp_id=emp.id,
                    type=TransactionType.INCOME,
                    source=TransactionSource.MONTHLY_QUOTA,
                    amount=quota,
                    balance_after=account.balance,
                    description=f"{today.strftime('%Y年%m月')}固定配额发放",
                )
                db.add(tx)

                # 创建发放记录（系统发放，granter_id使用员工自己）
                record = CoinGrantRecord(
                    grantee_id=emp.id,
                    granter_id=emp.id,  # 系统自动发放
                    amount=quota,
                    reason=f"{today.strftime('%Y年%m月')}月度配额",
                    grant_type="monthly",
                )
                db.add(record)

                success += 1
            except Exception as e:
                fail += 1
                logger.error(f"员工{emp.emp_no}发放失败: {str(e)}")

        db.commit()
        return {"total": len(employees), "success": success, "fail": fail}

    @staticmethod
    def monthly_reset_all(db: Session) -> dict:
        """
        月度复位发放（定时任务调用，每月1号00:00执行）
        逻辑：
        1. 先将所有账户余额清零，total_income、total_expense 复位为 0
        2. 再按配额发放：
           - 高层/中层：发放1000
           - 普通员工：发放500
        两步分别记录交易流水
        """
        employees = db.query(Employee).filter(Employee.status == 1).all()
        success = 0
        fail = 0
        today = date.today()
        month_str = today.strftime('%Y年%m月')

        for emp in employees:
            try:
                # 根据 level_name 判断配额
                quota = settings.QUOTA_NORMAL  # 默认500
                if emp.level_name:
                    if emp.level_name.startswith("高层") or emp.level_name.startswith("中层"):
                        quota = settings.QUOTA_HIGH_MIDDLE  # 1000

                # 获取或创建账户
                account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
                if not account:
                    account = CoinAccount(emp_id=emp.id, balance=0, monthly_quota=quota, status=1)
                    db.add(account)
                    db.flush()

                old_balance = account.balance

                # ── 第一步：清零余额 ────────────────────────────────────────
                if old_balance != 0:
                    clear_tx = CoinTransaction(
                        account_id=account.id,
                        emp_id=emp.id,
                        type=TransactionType.EXPENSE if old_balance > 0 else TransactionType.INCOME,
                        source=TransactionSource.MONTH_END_CLEAR,
                        amount=abs(old_balance),
                        balance_after=0,
                        description=f"{month_str}月度复位清零（余额{old_balance}→0）",
                    )
                    db.add(clear_tx)

                # 复位收支统计
                account.total_income = 0
                account.total_expense = 0
                account.balance = 0
                account.last_clear_date = today
                account.updated_at = datetime.now()

                # ── 第二步：发放月度配额 ────────────────────────────────────
                account.balance = quota
                account.monthly_quota = quota
                account.last_grant_date = today
                account.updated_at = datetime.now()

                grant_tx = CoinTransaction(
                    account_id=account.id,
                    emp_id=emp.id,
                    type=TransactionType.INCOME,
                    source=TransactionSource.MONTHLY_QUOTA,
                    amount=quota,
                    balance_after=quota,
                    description=f"{month_str}月度配额发放",
                )
                db.add(grant_tx)

                # 创建发放记录
                record = CoinGrantRecord(
                    grantee_id=emp.id,
                    granter_id=emp.id,
                    amount=quota,
                    reason=f"{month_str}月度配额发放",
                    grant_type="monthly",
                )
                db.add(record)

                success += 1
            except Exception as e:
                fail += 1
                logger.error(f"员工{emp.emp_no}月度复位失败: {str(e)}")

        db.commit()
        return {"total": len(employees), "success": success, "fail": fail}

    @staticmethod
    def month_end_clear_all(db: Session) -> dict:
        """
        月底清零（定时任务调用）
        将所有用户的拓拓币余额清零
        """
        accounts = db.query(CoinAccount).filter(CoinAccount.status == 1, CoinAccount.balance > 0).all()
        success = 0
        today = date.today()

        for account in accounts:
            try:
                clear_amount = account.balance

                # 更新账户（不修改total_expense，月初清零不算消耗）
                account.balance = 0
                account.last_clear_date = today
                account.updated_at = datetime.now()

                # 创建交易流水
                tx = CoinTransaction(
                    account_id=account.id,
                    emp_id=account.emp_id,
                    type=TransactionType.EXPENSE,
                    source=TransactionSource.MONTH_END_CLEAR,
                    amount=clear_amount,
                    balance_after=0,
                    description="月底拓拓币清零",
                )
                db.add(tx)
                success += 1
            except Exception as e:
                logger.error(f"账户{account.id}清零失败: {str(e)}")

        db.commit()
        return {"total": len(accounts), "success": success, "message": f"处理{len(accounts)}个账户，成功{success}个"}

    @staticmethod
    def get_grant_history(db: Session, page: int = 1, page_size: int = 20) -> Tuple[list, int]:
        """获取发放历史"""
        query = db.query(CoinGrantRecord)
        total = query.count()
        items = query.order_by(CoinGrantRecord.created_at.desc()) \
            .offset((page - 1) * page_size).limit(page_size).all()
        return items, total

    @staticmethod
    def get_coin_rules() -> dict:
        """获取积分规则配置"""
        return {
            "grant_rules": [
                {"level": "中层及以上管理人员", "quota": f"{settings.QUOTA_MIDDLE:,} 币/月"},
                {"level": "其他在岗员工", "quota": f"{settings.QUOTA_NORMAL:,} 币/月"},
            ],
            "grant_note": "每月初系统自动发放。特殊业务岗位可申请额外配额，经审批后获得。",
            "contribution_rewards": [
                {"action": "上传原创有效行业报告、业务分析报告", "reward": f"+{settings.COINS_REPORT_ORIGINAL} 币/份"},
                {"action": "上传优质行业信息、市场动态、客户/竞品信息", "reward": f"+{settings.COINS_INTEL} 币/份"},
                {"action": "完善知识库目录、纠错旧资料、补充历史数据", "reward": f"+{settings.COINS_KNOWLEDGE_BASE}~10 币/项"},
                {"action": "反馈AI应用bug或优化建议（采纳后）", "reward": f"+{settings.COINS_BUG_FEEDBACK} 币/条"},
                {"action": "配合AI模型训练、标注训练数据", "reward": f"+{settings.COINS_DATA_ANNOTATION}~10 币/项"},
            ],
            "consumption_rules": [
                {"task": "知识库检索、文档比对、智能合同录入与审查", "cost": "免费", "isFree": True},
                {"task": "情报速递中心及情报解读、普通翻译", "cost": "免费", "isFree": True},
                {"task": "调用大模型翻译外文贸易文件", "cost": f"{settings.COST_TRANSLATE} 币/份", "isFree": False},
                {"task": "生成智能客商分析报告", "cost": f"{settings.COST_CUSTOMER_ANALYSIS} 币/份", "isFree": False},
                {"task": "生成品种情报或智能研报", "cost": f"{settings.COST_INTEL_REPORT} 币/份", "isFree": False},
            ]
        }

    @staticmethod
    def get_employee_quota_list(
        db: Session, page: int = 1, page_size: int = 20,
        search: str = None, dept_id: int = None, level: str = None
    ) -> Tuple[list, int]:
        """
        获取员工配额管理列表（管理员用）
        返回员工信息 + 拓拓币账户信息（余额、配额、已消耗、上传数）
        """
        query = db.query(Employee).outerjoin(Employee.department).filter(Employee.status == 1)

        if search:
            query = query.filter(
                (Employee.emp_name.contains(search)) |
                (Department.dept_name.contains(search))
            )
        if dept_id:
            query = query.filter(Employee.dept_id == dept_id)
        if level:
            # 根据 level_name 前缀判断：高层/中层/普通
            if level == "高层":
                query = query.filter(Employee.level_name.like("高层%"))
            elif level == "中层":
                query = query.filter(Employee.level_name.like("中层%"))
            elif level == "普通":
                query = query.filter(
                    (Employee.level_name == None) |
                    ((Employee.level_name.notlike("高层%")) & (Employee.level_name.notlike("中层%")))
                )

        total = query.count()
        employees = query.order_by(Employee.id) \
            .offset((page - 1) * page_size).limit(page_size).all()

        result = []
        for emp in employees:
            account = db.query(CoinAccount).filter(CoinAccount.emp_id == emp.id).first()
            upload_count = db.query(KnowledgeDocument).filter(
                KnowledgeDocument.author_id == emp.id,
                KnowledgeDocument.status == "approved"
            ).count()

            # 计算已消耗 = 累计支出
            total_expense = account.total_expense if account else 0

            # 级别文本：根据 level_name 前缀判断
            level_text = "普通"
            if emp.level_name:
                if emp.level_name.startswith("高层"):
                    level_text = "高层"
                elif emp.level_name.startswith("中层"):
                    level_text = "中层"

            result.append({
                "id": emp.id,
                "emp_no": emp.emp_no,
                "name": emp.emp_name,
                "dept": emp.department.dept_name if emp.department else (emp.dept_name or ""),
                "level": level_text,
                "quota": account.monthly_quota if account else 0,
                "balance": account.balance if account else 0,
                "used": total_expense,
                "uploads": upload_count,
            })

        return result, total

    @staticmethod
    def get_coin_mgmt_stats(db: Session) -> dict:
        """
        获取拓拓币管理统计数据（管理员用）
        - 用户总数
        - 月配额总计
        - 本月已发放
        - 待审特殊申请数
        """
        from datetime import date
        today = date.today()
        month_start = today.replace(day=1)

        # 在职员工总数
        total_employees = db.query(Employee).filter(Employee.status == 1).count()

        # 月配额总计 & 当前总余额
        accounts = db.query(CoinAccount).all()
        total_quota = sum(a.monthly_quota for a in accounts)
        total_balance = sum(a.balance for a in accounts)

        # 本月已发放（本月所有收入类交易总额）
        month_granted = db.query(CoinTransaction).filter(
            CoinTransaction.type == TransactionType.INCOME,
            CoinTransaction.created_at >= month_start
        ).with_entities(CoinTransaction.amount).all()
        month_granted_total = sum(t[0] for t in month_granted)

        # 昨日发放
        from datetime import timedelta
        yesterday = today - timedelta(days=1)
        yesterday_granted = db.query(CoinTransaction).filter(
            CoinTransaction.type == TransactionType.INCOME,
            CoinTransaction.created_at >= yesterday,
            CoinTransaction.created_at < today.replace(day=today.day)  # 今天0点
        ).with_entities(CoinTransaction.amount).all()
        yesterday_total = sum(t[0] for t in yesterday_granted)

        # 待审特殊申请
        pending_requests = db.query(SpecialQuotaRequest).filter(
            SpecialQuotaRequest.status == RequestStatus.PENDING
        ).count()

        return {
            "total_employees": total_employees,
            "total_quota": total_quota,
            "total_balance": total_balance,
            "month_granted": month_granted_total,
            "yesterday_granted": yesterday_total,
            "pending_requests": pending_requests,
        }
