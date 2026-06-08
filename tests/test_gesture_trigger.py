"""GestureGate 触发门单元测试（用模拟时间驱动）。"""
from __future__ import annotations

from gesture.trigger import GestureGate


def test_requires_hold_before_firing():
    """保持不足 hold_seconds 不触发，达到才触发。"""
    gate = GestureGate(hold_seconds=0.7, cooldown_seconds=2.0)

    assert gate.update("thumb_up", 0.0) is None      # 刚出现
    assert gate.update("thumb_up", 0.4) is None      # 还没够 0.7s
    assert gate.update("thumb_up", 0.7) == "thumb_up"  # 达到 → 触发


def test_holding_same_gesture_fires_only_once():
    """握着同一手势不放，只触发一次。"""
    gate = GestureGate(hold_seconds=0.5, cooldown_seconds=1.0)

    assert gate.update("finger_5", 0.0) is None
    assert gate.update("finger_5", 0.5) == "finger_5"  # 首次触发
    # 继续保持，即使过了 cooldown 也不再触发（需先松手）
    assert gate.update("finger_5", 1.0) is None
    assert gate.update("finger_5", 2.0) is None
    assert gate.update("finger_5", 5.0) is None


def test_release_then_show_again_refires():
    """松手后再次摆出同一手势可再次触发。"""
    gate = GestureGate(hold_seconds=0.5, cooldown_seconds=1.0)

    assert gate.update("fist", 0.0) is None
    assert gate.update("fist", 0.5) == "fist"
    # 松手（无手势）→ 重新武装
    assert gate.update(None, 0.6) is None
    # 再摆出，保持够时间 + 冷却已过
    assert gate.update("fist", 2.0) is None
    assert gate.update("fist", 2.5) == "fist"


def test_cooldown_blocks_rapid_different_gestures():
    """冷却期内即使切换不同手势也不触发。"""
    gate = GestureGate(hold_seconds=0.2, cooldown_seconds=2.0)

    assert gate.update("thumb_up", 0.0) is None
    assert gate.update("thumb_up", 0.2) == "thumb_up"  # t=0.2 触发
    # 立刻换 victory 并保持 0.2s，但冷却未过（距上次仅 0.3s）
    assert gate.update("victory", 0.3) is None
    assert gate.update("victory", 0.5) is None
    # 冷却过后（距上次 ≥ 2s）才触发
    assert gate.update("victory", 2.3) == "victory"


def test_different_gesture_after_cooldown_fires_without_release():
    """切到不同手势，只要冷却过了，不需要松手也能触发。"""
    gate = GestureGate(hold_seconds=0.3, cooldown_seconds=1.0)

    assert gate.update("finger_1", 0.3) is None
    assert gate.update("finger_1", 0.6) == "finger_1"
    # 直接切到 finger_2（不松手），保持 0.3s 且冷却已过
    assert gate.update("finger_2", 1.6) is None      # 候选刚切换，计时重置
    assert gate.update("finger_2", 1.95) == "finger_2"


def test_hold_progress_increases_then_resets_after_fire():
    gate = GestureGate(hold_seconds=1.0, cooldown_seconds=2.0)

    gate.update("rock", 0.0)
    assert gate.hold_progress("rock", 0.0) == 0.0
    assert abs(gate.hold_progress("rock", 0.5) - 0.5) < 1e-6
    assert gate.hold_progress("rock", 1.0) == 1.0
    gate.update("rock", 1.0)  # 触发
    # 触发后保持不放 → 进度回 0（不再显示）
    assert gate.hold_progress("rock", 1.2) == 0.0


def test_switching_candidate_resets_hold_timer():
    """候选手势切换时确认计时归零。"""
    gate = GestureGate(hold_seconds=0.5, cooldown_seconds=0.0)

    gate.update("thumb_up", 0.0)
    gate.update("victory", 0.4)   # 切换 → 重新计时
    assert gate.update("victory", 0.6) is None        # 距 victory 起始仅 0.2s
    assert gate.update("victory", 0.9) == "victory"   # 够 0.5s
