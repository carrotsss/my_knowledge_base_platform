"""
知识中台 - 定时任务
包含：
1. 每月1号00:00 月度复位发放（余额复位为配额值，累计收入/支出清零）

使用 APScheduler 实现
"""
import logging
import os
import sys
from datetime import datetime

# 确保能导入 backend 下的模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from database import SessionLocal
from db.models import SchedulerLog, SchedulerTaskType
from services.coin_service import CoinService
from config.settings import settings

logger = logging.getLogger(__name__)

# 创建调度器
scheduler = BackgroundScheduler()


def monthly_coin_grant():
    """
    月度拓拓币发放任务
    - 每月1日 08:00 执行
    - 为所有在职员工发放月度配额
    """
    task_name = "月度拓拓币发放"
    started_at = datetime.now()
    logger.info(f"[定时任务] {task_name} 开始执行...")

    db = SessionLocal()
    try:
        # 创建任务日志
        log = SchedulerLog(
            task_type=SchedulerTaskType.MONTHLY_GRANT,
            task_name=task_name,
            status="running",
            started_at=started_at,
        )
        db.add(log)
        db.commit()
        db.refresh(log)

        # 执行发放
        result = CoinService.monthly_grant_all(db)

        # 更新日志
        log.status = "success" if result["fail"] == 0 else "partial"
        log.total_count = result["total"]
        log.success_count = result["success"]
        log.fail_count = result["fail"]
        log.detail = f"总计{result['total']}人，成功{result['success']}人，失败{result['fail']}人"
        log.finished_at = datetime.now()
        db.commit()

        logger.info(f"[定时任务] {task_name} 执行完成: {log.detail}")

    except Exception as e:
        logger.error(f"[定时任务] {task_name} 执行异常: {str(e)}")
        try:
            log.status = "failed"
            log.detail = str(e)
            log.finished_at = datetime.now()
            db.commit()
        except:
            pass
    finally:
        db.close()


def month_end_coin_clear():
    """
    月底拓拓币清零任务
    - 每月28日 23:00 执行
    - 根据配置决定是否清零及保留比例
    """
    task_name = "月底拓拓币清零"

    if not settings.MONTH_END_CLEAR_ENABLED:
        logger.info(f"[定时任务] {task_name} 未启用，跳过")
        return

    started_at = datetime.now()
    logger.info(f"[定时任务] {task_name} 开始执行...")

    db = SessionLocal()
    try:
        # 创建任务日志
        log = SchedulerLog(
            task_type=SchedulerTaskType.MONTH_END_CLEAR,
            task_name=task_name,
            status="running",
            started_at=started_at,
        )
        db.add(log)
        db.commit()
        db.refresh(log)

        # 执行清零
        result = CoinService.month_end_clear_all(db)

        # 更新日志
        log.status = "success"
        log.total_count = result.get("total", 0)
        log.success_count = result.get("success", 0)
        log.detail = result.get("message", f"处理{result.get('total', 0)}个账户，成功{result.get('success', 0)}个")
        log.finished_at = datetime.now()
        db.commit()

        logger.info(f"[定时任务] {task_name} 执行完成: {log.detail}")

    except Exception as e:
        logger.error(f"[定时任务] {task_name} 执行异常: {str(e)}")
        try:
            log.status = "failed"
            log.detail = str(e)
            log.finished_at = datetime.now()
            db.commit()
        except:
            pass
    finally:
        db.close()


def monthly_coin_reset():
    """
    月度复位发放任务
    - 每月1日 00:00 执行
    - 高层/中层余额复位为1000，普通员工复位为500
    - total_income、total_expense 清零
    """
    task_name = "月度拓拓币复位发放"
    started_at = datetime.now()
    logger.info(f"[定时任务] {task_name} 开始执行...")

    db = SessionLocal()
    try:
        # 创建任务日志
        log = SchedulerLog(
            task_type=SchedulerTaskType.MONTHLY_RESET,
            task_name=task_name,
            status="running",
            started_at=started_at,
        )
        db.add(log)
        db.commit()
        db.refresh(log)

        # 执行复位发放
        result = CoinService.monthly_reset_all(db)

        # 更新日志
        log.status = "success" if result["fail"] == 0 else "partial"
        log.total_count = result["total"]
        log.success_count = result["success"]
        log.fail_count = result["fail"]
        log.detail = f"总计{result['total']}人，成功{result['success']}人，失败{result['fail']}人"
        log.finished_at = datetime.now()
        db.commit()

        logger.info(f"[定时任务] {task_name} 执行完成: {log.detail}")

    except Exception as e:
        logger.error(f"[定时任务] {task_name} 执行异常: {str(e)}")
        try:
            log.status = "failed"
            log.detail = str(e)
            log.finished_at = datetime.now()
            db.commit()
        except:
            pass
    finally:
        db.close()


def init_scheduler():
    """
    初始化定时任务调度器
    - 月度复位发放：每月1日 00:00（已关闭）
    """
    # [已关闭] 月度复位发放（每月1日 00:00）
    # scheduler.add_job(
    #     monthly_coin_reset,
    #     CronTrigger(day=1, hour=0, minute=0),
    #     id="monthly_coin_reset",
    #     name="月度拓拓币复位发放",
    #     replace_existing=True,
    #     misfire_grace_time=3600,
    # )

    scheduler.start()
    logger.info("[定时任务] 调度器已启动（所有任务已关闭）")


def shutdown_scheduler():
    """关闭调度器"""
    if scheduler.running:
        scheduler.shutdown()
        logger.info("[定时任务] 调度器已关闭")


if __name__ == "__main__":
    monthly_coin_reset()
