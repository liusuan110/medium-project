"""手势触发门 GestureGate：把"稳定手势"转化为"确认触发"，加入缓冲与防抖。

三道关卡，全部满足才触发：

1. **保持确认（hold）**：同一稳定标签需连续保持 ``hold_seconds`` 秒才确认，
   过滤手部移动过程中的瞬时姿态，避免"一闪而过就触发"。
2. **边沿触发（release gate）**：触发后必须先"松手"（无稳定手势）或切换到
   *不同* 手势，才能再次触发 *同一* 手势——握着不放不会连发。
3. **冷却下限（cooldown）**：任意两次触发间至少间隔 ``cooldown_seconds`` 秒，
   即使快速切换不同手势也不会过快连发。

纯逻辑、以 ``now`` 作为时间入参，便于用模拟时间做单元测试。
"""
from __future__ import annotations


class GestureGate:
    def __init__(self, hold_seconds: float = 0.7, cooldown_seconds: float = 2.0) -> None:
        self.hold_seconds = max(0.0, hold_seconds)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._candidate: str | None = None
        self._candidate_since = 0.0
        self._last_fired: str | None = None
        self._last_fire_time = -1e9
        self._armed = True

    def update(self, label: str | None, now: float) -> str | None:
        """喂入当前稳定手势标签（None 表示无）；返回应触发的标签，或 None。"""
        # 候选切换则重新计时
        if label != self._candidate:
            self._candidate = label
            self._candidate_since = now

        # 无手势：重新武装，允许下次触发
        if label is None:
            self._armed = True
            return None

        held = (now - self._candidate_since) >= self.hold_seconds
        cooldown_ok = (now - self._last_fire_time) >= self.cooldown_seconds
        is_new = label != self._last_fired

        if held and cooldown_ok and (self._armed or is_new):
            self._last_fired = label
            self._last_fire_time = now
            self._armed = False
            return label
        return None

    def hold_progress(self, label: str | None, now: float) -> float:
        """当前候选手势的确认进度 0..1，用于 UI 显示"确认中"。

        已触发但未松手时返回 0（不再显示进度，避免误导）。
        """
        if label is None or label != self._candidate:
            return 0.0
        if not self._armed and label == self._last_fired:
            return 0.0
        if self.hold_seconds <= 0:
            return 1.0
        return min(1.0, (now - self._candidate_since) / self.hold_seconds)

    def reset(self) -> None:
        self._candidate = None
        self._candidate_since = 0.0
        self._last_fired = None
        self._last_fire_time = -1e9
        self._armed = True
