"""
文档上传任务管理器
================
管理异步上传任务的状态、进度和结果。

功能：
- 创建/更新/查询任务状态
- 支持任务进度追踪（各阶段耗时）
- 自动清理过期任务（默认24小时）
"""

import time
import logging
import threading
from typing import Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"           # 等待处理
    RUNNING = "running"           # 处理中
    DEEPDOC_RUNNING = "deepdoc_running"      # deepdoc 解析中
    MINERU_RUNNING = "mineru_running"        # mineru 解析中
    GRAPH_RUNNING = "graph_running"          # 知识图谱索引中
    ES_IMPORTING = "es_importing"            # ES 导入中
    COMPLETED = "completed"       # 已完成
    FAILED = "failed"             # 失败
    PARTIAL = "partial"           # 部分成功


@dataclass
class TaskStage:
    """任务阶段耗时记录"""
    name: str
    started_at: float = 0
    finished_at: float = 0
    status: str = "pending"  # pending / running / completed / failed / skipped
    message: str = ""
    
    @property
    def elapsed(self) -> float:
        if self.started_at and self.finished_at:
            return round(self.finished_at - self.started_at, 2)
        return 0
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "elapsed_seconds": self.elapsed,
            "message": self.message,
        }


@dataclass
class UploadTask:
    """上传任务"""
    task_id: str
    filename: str
    target: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float = 0
    
    # 各阶段记录
    stages: Dict[str, TaskStage] = field(default_factory=dict)
    
    # 最终结果
    result: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    
    # 进度信息
    progress: int = 0  # 0-100
    progress_message: str = ""
    
    def start_stage(self, stage_name: str):
        """开始一个阶段"""
        self.stages[stage_name] = TaskStage(
            name=stage_name,
            started_at=time.time(),
            status="running"
        )
        self.status = TaskStatus.RUNNING
        self.updated_at = time.time()
        self.progress_message = f"正在执行: {stage_name}"
    
    def complete_stage(self, stage_name: str, message: str = "", success: bool = True):
        """完成一个阶段"""
        if stage_name in self.stages:
            stage = self.stages[stage_name]
            stage.finished_at = time.time()
            stage.status = "completed" if success else "failed"
            stage.message = message
        self.updated_at = time.time()
    
    def fail_stage(self, stage_name: str, error: str):
        """阶段失败"""
        if stage_name in self.stages:
            stage = self.stages[stage_name]
            stage.finished_at = time.time()
            stage.status = "failed"
            stage.message = error
        self.updated_at = time.time()
    
    def skip_stage(self, stage_name: str, reason: str = ""):
        """跳过阶段"""
        self.stages[stage_name] = TaskStage(
            name=stage_name,
            status="skipped",
            message=reason
        )
        self.updated_at = time.time()
    
    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "filename": self.filename,
            "target": self.target,
            "status": self.status.value,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "total_elapsed_seconds": round(self.finished_at - self.created_at, 2) if self.finished_at else round(time.time() - self.created_at, 2),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "result": self.result,
            "error": self.error,
        }


class UploadTaskManager:
    """上传任务管理器（单例）"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._tasks: Dict[str, UploadTask] = {}
                    cls._instance._tasks_lock = threading.Lock()
        return cls._instance
    
    def create_task(self, task_id: str, filename: str, target: str) -> UploadTask:
        """创建新任务"""
        task = UploadTask(
            task_id=task_id,
            filename=filename,
            target=target,
        )
        with self._tasks_lock:
            self._tasks[task_id] = task
        logger.info(f"[任务管理] 创建任务: {task_id}, 文件: {filename}")
        return task
    
    def get_task(self, task_id: str) -> Optional[UploadTask]:
        """获取任务"""
        with self._tasks_lock:
            return self._tasks.get(task_id)
    
    def update_task_status(self, task_id: str, status: TaskStatus, 
                          progress: int = None, progress_message: str = None):
        """更新任务状态"""
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = status
                task.updated_at = time.time()
                if progress is not None:
                    task.progress = progress
                if progress_message is not None:
                    task.progress_message = progress_message
    
    def complete_task(self, task_id: str, result: dict):
        """完成任务"""
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.COMPLETED
                task.result = result
                task.finished_at = time.time()
                task.updated_at = time.time()
                task.progress = 100
                task.progress_message = "处理完成"
        logger.info(f"[任务管理] 任务完成: {task_id}, 耗时: {round(task.finished_at - task.created_at, 2)}s")
    
    def fail_task(self, task_id: str, error: str, result: dict = None):
        """标记任务失败"""
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.FAILED
                task.error = error
                task.finished_at = time.time()
                task.updated_at = time.time()
                if result:
                    task.result = result
        logger.error(f"[任务管理] 任务失败: {task_id}, 错误: {error}")
    
    def partial_task(self, task_id: str, result: dict, error: str = ""):
        """标记任务部分完成"""
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task:
                task.status = TaskStatus.PARTIAL
                task.result = result
                task.error = error
                task.finished_at = time.time()
                task.updated_at = time.time()
                task.progress = 100
                task.progress_message = "部分处理完成"
    
    def append_task_result(self, task_id: str, result_update: dict):
        """追加后台任务结果（mineru 等后台流程完成后调用）
        
        如果任务已完成/部分完成，将新结果合并到 result 中，
        并更新状态（如后台流程失败则降级为 partial）。
        """
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            # 合并结果
            if task.result:
                task.result.update(result_update)
            else:
                task.result = result_update
            task.updated_at = time.time()
            # 如果后台流程失败，且主任务已完成 → 降级为 partial
            status = result_update.get("status", "")
            if status == "error" and task.status == TaskStatus.COMPLETED:
                task.status = TaskStatus.PARTIAL
                task.error = f"后台流程失败: {result_update.get('error', '未知错误')}"
                task.progress_message = "主流程完成，后台流程失败"
        logger.info(f"[任务管理] 追加后台结果: {task_id}, keys={list(result_update.keys())}")

    def list_tasks(self, limit: int = 50) -> list:
        """列出最近任务"""
        with self._tasks_lock:
            tasks = list(self._tasks.values())
        # 按创建时间倒序
        tasks.sort(key=lambda t: t.created_at, reverse=True)
        return [t.to_dict() for t in tasks[:limit]]
    
    def cleanup_old_tasks(self, max_age_seconds: int = 86400):
        """清理过期任务（默认24小时）"""
        now = time.time()
        removed = 0
        with self._tasks_lock:
            expired_ids = [
                tid for tid, task in self._tasks.items()
                if now - task.created_at > max_age_seconds
            ]
            for tid in expired_ids:
                del self._tasks[tid]
                removed += 1
        if removed > 0:
            logger.info(f"[任务管理] 清理 {removed} 个过期任务")
        return removed


# 全局实例
task_manager = UploadTaskManager()
