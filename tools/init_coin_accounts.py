"""
批量开通拓拓币账户脚本
- 为所有没有账户的员工创建拓拓币账户
- 高层/中层：余额1000，月配额1000
- 其他：余额500，月配额500
"""
import sys
sys.path.insert(0, '.')

from database import SessionLocal, engine
from db.models import Employee, CoinAccount, CoinTransaction, TransactionType, TransactionSource
from datetime import datetime, date

def init_coin_accounts():
    db = SessionLocal()
    try:
        # 查询所有没有拓拓币账户的员工
        employees_without_account = db.query(Employee).filter(
            Employee.status == 1,  # 在职员工
            ~Employee.id.in_(db.query(CoinAccount.emp_id))
        ).all()
        
        print(f"找到 {len(employees_without_account)} 个未开通账户的员工")
        print("-" * 60)
        
        created_count = 0
        high_middle_count = 0
        normal_count = 0
        
        for emp in employees_without_account:
            # 判断是否为高层或中层
            level_name = emp.level_name or ""
            is_high_middle = level_name.startswith("高层") or level_name.startswith("中层")
            
            if is_high_middle:
                balance = 1000
                monthly_quota = 1000
                high_middle_count += 1
                level_type = "高层/中层"
            else:
                balance = 500
                monthly_quota = 500
                normal_count += 1
                level_type = "普通"
            
            # 创建账户
            account = CoinAccount(
                emp_id=emp.id,
                balance=balance,
                monthly_quota=monthly_quota,
                total_income=0,
                total_expense=0,
                status=1,
                created_at=datetime.now(),
                updated_at=datetime.now()
            )
            db.add(account)
            db.flush()

            # 创建月初配额交易流水
            today = date.today()
            tx = CoinTransaction(
                account_id=account.id,
                emp_id=emp.id,
                type=TransactionType.INCOME,
                source=TransactionSource.MONTHLY_QUOTA,
                amount=balance,
                balance_after=balance,
                description=f"{today.strftime('%Y年%m月')}账户初始化配额发放",
            )
            db.add(tx)
            created_count += 1
            
            print(f"[{created_count}] 员工: {emp.emp_no} {emp.emp_name} | 职级: {level_name}({level_type}) | 余额: {balance} | 月配额: {monthly_quota}")
        
        db.commit()
        
        print("-" * 60)
        print(f"创建完成！共创建 {created_count} 个账户")
        print(f"  - 高层/中层: {high_middle_count} 人 (余额1000, 月配额1000)")
        print(f"  - 其他: {normal_count} 人 (余额500, 月配额500)")
        
    except Exception as e:
        db.rollback()
        print(f"错误: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    init_coin_accounts()
