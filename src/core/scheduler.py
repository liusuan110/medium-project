"""定时任务调度器：管理"N 秒后执行某条 Command"的待办列表。

纯逻辑实现，以外部传入的 ``now``（单调秒）驱动，便于用模拟时间做单元测试。
真正的执行由 UI 层的 QTimer 周期性调用 ``due()`` 取出到期任务并走标准控制链路。
"""
from __future__ import annotations

from dataclasses import dataclass

from core.models import Command


@dataclass
class ScheduledTask:
    task_id: int
    label: str          # 人类可读，如"关闭灯光"
    command: Command
    fire_at: float      # 触发时刻（单调秒）


class Scheduler:
    def __init__(self) -> None:
        self._tasks: dict[int, ScheduledTask] = {}
        self._next_id = 1

    def add(self, command: Command, delay_seconds: float, now: float, label: str) -> ScheduledTask:
        task_id = self._next_id
        self._next_id += 1
        task = ScheduledTask(task_id, label, command, now + max(0.0, float(delay_seconds)))
        self._tasks[task_id] = task
        return task

    def cancel(self, task_id: int) -> bool:
        return self._tasks.pop(task_id, None) is not None

    def due(self, now: float) -> list[ScheduledTask]:
        """返回并移除所有到期任务（按触发时刻升序）。"""
        fired = [t for t in self._tasks.values() if t.fire_at <= now]
        fired.sort(key=lambda t: t.fire_at)
        for t in fired:
            self._tasks.pop(t.task_id, None)
        return fired

    def pending(self, now: float) -> list[tuple[ScheduledTask, float]]:
        """返回未到期任务及其剩余秒数（按剩余时间升序）。"""
        items = [(t, max(0.0, t.fire_at - now)) for t in self._tasks.values()]
        items.sort(key=lambda x: x[1])
        return items

    def clear(self) -> None:
        self._tasks.clear()

    def __len__(self) -> int:
        return len(self._tasks)
