"""
后台任务管理器

提供异步非阻塞的长耗时任务处理：
  1. 提交任务 → 立即返回 task_id
  2. 后台线程执行
  3. 通过 task_id 查询进度/结果

用法：
    from services.task_manager import task_manager

    # 提交
    task_id = task_manager.submit("parse_file", my_func, arg1, arg2)

    # 查询
    info = task_manager.get_task(task_id)
    # {"task_id": "xxx", "type": "parse_file", "status": "running", "progress": 50, ...}
"""

import time
import uuid
import logging
import threading
from typing import Callable, Any, Optional, Dict
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# 任务状态
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"


class TaskInfo:
    """单个任务的信息"""

    def __init__(self, task_id: str, task_type: str):
        self.task_id = task_id
        self.task_type = task_type
        self.status = STATUS_PENDING
        self.progress = 0           # 0-100
        self.message = ""           # 当前阶段描述
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None

    def to_dict(self) -> dict:
        d = {
            "task_id": self.task_id,
            "type": self.task_type,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
        }
        if self.started_at:
            d["started_at"] = self.started_at
            d["elapsed_seconds"] = round(time.time() - self.started_at, 1)
        if self.finished_at:
            d["finished_at"] = self.finished_at
            d["total_seconds"] = round(self.finished_at - self.created_at, 1)
        if self.result:
            d["result"] = self.result
        if self.error:
            d["error"] = self.error
        return d


class TaskManager:
    """
    后台任务管理器

    - 线程池执行耗时任务
    - 内存保存任务状态（进程重启后丢失）
    - 自动清理已完成超过 MAX_AGE 秒的任务
    """

    def __init__(self, max_workers: int = 4, max_age: int = 3600):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="task")
        self._tasks: Dict[str, TaskInfo] = {}
        self._lock = threading.Lock()
        self._max_age = max_age

    def submit(self, task_type: str, fn: Callable, *args, **kwargs) -> str:
        """
        提交后台任务

        Args:
            task_type: 任务类型标识（如 "parse_file", "mineru_import"）
            fn: 要执行的函数
            *args, **kwargs: 传给 fn 的参数

        Returns:
            task_id: 任务 ID
        """
        task_id = uuid.uuid4().hex[:12]
        task_info = TaskInfo(task_id, task_type)

        with self._lock:
            self._tasks[task_id] = task_info
            self._cleanup_old_tasks()

        def _wrapper():
            task_info.status = STATUS_RUNNING
            task_info.started_at = time.time()
            msg = f"[TaskManager] 任务开始: {task_id} ({task_type})"
            logger.info(msg)
            print(msg, flush=True)
            try:
                result = fn(*args, **kwargs)
                task_info.status = STATUS_COMPLETED
                task_info.progress = 100
                task_info.result = result if isinstance(result, dict) else {"output": result}
                task_info.message = "处理完成"
                task_info.finished_at = time.time()
                msg2 = f"[TaskManager] 任务完成: {task_id} ({task_type}), 耗时 {task_info.finished_at - task_info.started_at:.1f}s"
                logger.info(msg2)
                print(msg2, flush=True)
            except Exception as e:
                task_info.status = STATUS_FAILED
                task_info.error = str(e)
                task_info.message = f"处理失败: {e}"
                task_info.finished_at = time.time()
                msg3 = f"[TaskManager] 任务失败: {task_id} ({task_type}): {e}"
                logger.error(msg3, exc_info=True)
                print(msg3, flush=True)

        self._executor.submit(_wrapper)
        logger.info(f"[TaskManager] 任务已提交: {task_id} ({task_type})")
        return task_id

    def get_task(self, task_id: str) -> Optional[dict]:
        """查询任务状态"""
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            return None
        return task.to_dict()

    def list_tasks(self, task_type: str = None, status: str = None) -> list:
        """列出任务（可按类型/状态过滤）"""
        with self._lock:
            tasks = list(self._tasks.values())
        if task_type:
            tasks = [t for t in tasks if t.task_type == task_type]
        if status:
            tasks = [t for t in tasks if t.status == status]
        return [t.to_dict() for t in tasks]

    def update_progress(self, task_id: str, progress: int = None, message: str = None):
        """更新任务进度（供任务内部调用）"""
        with self._lock:
            task = self._tasks.get(task_id)
        if task:
            if progress is not None:
                task.progress = progress
            if message is not None:
                task.message = message

    def _cleanup_old_tasks(self):
        """清理已完成超过 MAX_AGE 秒的任务"""
        now = time.time()
        to_remove = [
            tid for tid, t in self._tasks.items()
            if t.finished_at and (now - t.finished_at) > self._max_age
        ]
        for tid in to_remove:
            del self._tasks[tid]
        if to_remove:
            logger.info(f"[TaskManager] 清理 {len(to_remove)} 个过期任务")


# 全局单例
task_manager = TaskManager(max_workers=4)
