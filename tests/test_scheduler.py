"""Scheduler 单元测试（模拟时间驱动）。"""
from __future__ import annotations

from core.models import Command
from core.scheduler import Scheduler


def _cmd(text: str = "关闭灯光") -> Command:
    return Command(raw_text=text, type="device_control", device="light", action="turn_off", source="manual")


def test_add_and_pending_remaining():
    sch = Scheduler()
    sch.add(_cmd(), delay_seconds=60, now=100.0, label="关灯")

    pending = sch.pending(now=100.0)
    assert len(pending) == 1
    task, remaining = pending[0]
    assert task.label == "关灯"
    assert abs(remaining - 60.0) < 1e-6


def test_not_due_before_fire_time():
    sch = Scheduler()
    sch.add(_cmd(), delay_seconds=60, now=0.0, label="关灯")

    assert sch.due(now=59.9) == []
    assert len(sch) == 1


def test_due_returns_and_removes_task():
    sch = Scheduler()
    sch.add(_cmd(), delay_seconds=10, now=0.0, label="关灯")

    fired = sch.due(now=10.0)
    assert len(fired) == 1
    assert fired[0].label == "关灯"
    # 取出后即移除，不会重复触发
    assert sch.due(now=20.0) == []
    assert len(sch) == 0


def test_cancel_removes_pending_task():
    sch = Scheduler()
    task = sch.add(_cmd(), delay_seconds=30, now=0.0, label="关灯")

    assert sch.cancel(task.task_id) is True
    assert len(sch) == 0
    # 已取消的任务永不触发
    assert sch.due(now=100.0) == []
    # 再次取消返回 False
    assert sch.cancel(task.task_id) is False


def test_multiple_tasks_fire_in_order():
    sch = Scheduler()
    sch.add(_cmd("A"), delay_seconds=30, now=0.0, label="A")
    sch.add(_cmd("B"), delay_seconds=10, now=0.0, label="B")
    sch.add(_cmd("C"), delay_seconds=20, now=0.0, label="C")

    # 到 t=25 时 B(10) 和 C(20) 到期，A(30) 未到
    fired = sch.due(now=25.0)
    assert [t.label for t in fired] == ["B", "C"]
    assert len(sch) == 1
    assert sch.pending(now=25.0)[0][0].label == "A"


def test_pending_sorted_by_remaining():
    sch = Scheduler()
    sch.add(_cmd(), delay_seconds=30, now=0.0, label="晚")
    sch.add(_cmd(), delay_seconds=5, now=0.0, label="早")

    labels = [t.label for t, _ in sch.pending(now=0.0)]
    assert labels == ["早", "晚"]


def test_each_task_gets_unique_id():
    sch = Scheduler()
    t1 = sch.add(_cmd(), 10, 0.0, "a")
    t2 = sch.add(_cmd(), 10, 0.0, "b")
    assert t1.task_id != t2.task_id
