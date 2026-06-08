from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from config.runtime import RuntimeSettings, load_runtime_settings
from gesture.backends import create_gesture_backend
from gesture.gesture_mapper import GestureMapper
from gesture.hand_classifier import GestureResult
from gesture.stabilizer import GestureStabilizer
from gesture.trigger import GestureGate


class GestureWorker(QThread):
    command_detected = Signal(object)
    frame_ready = Signal(object)
    recognized = Signal(str)
    log = Signal(str)

    def __init__(
        self,
        camera_index: int | None = None,
        backend_name: str | None = None,
        settings: RuntimeSettings | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings or load_runtime_settings()
        self.camera_index = self.settings.camera_index if camera_index is None else camera_index
        self.backend_name = backend_name or self.settings.gesture_backend
        self._running = False
        self._mapper = GestureMapper()
        self._stabilizer = GestureStabilizer(
            window_size=self.settings.gesture_stable_frames,
            min_votes=self.settings.gesture_min_votes,
        )
        # 触发门：稳定手势需保持 hold 秒确认 + 触发后须松手 + 冷却下限
        self._gate = GestureGate(
            hold_seconds=self.settings.gesture_hold_seconds,
            cooldown_seconds=self.settings.gesture_cooldown_seconds,
        )

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        try:
            import cv2
        except Exception as exc:
            self.log.emit(f"OpenCV 未安装或不可用：{exc}")
            return

        backend = create_gesture_backend(self.backend_name, self.settings)
        backend_error = ""
        status = backend.status()
        if not status.ok and backend.name != "rule":
            self.log.emit(f"{status.message}，已回退到规则分类器")
            backend = create_gesture_backend("rule", self.settings)
            status = backend.status()
        if not status.ok:
            backend_error = status.message
            self.log.emit(status.message)
            backend = None

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.log.emit("摄像头打开失败，请检查权限或设备占用；手动输入仍可演示")
            return

        self._running = True
        self._gate.reset()
        if backend is not None:
            self.log.emit(f"手势监听已启动：{backend.display_name}")
            self.log.emit(
                f"手势稳定策略：最近 {self.settings.gesture_stable_frames} 帧内至少 "
                f"{self.settings.gesture_min_votes} 次一致；再保持 {self.settings.gesture_hold_seconds:.1f}s "
                f"确认才触发；触发后需松手才能再次触发同一手势"
            )
            self.log.emit(
                "手势对照表：\n"
                "  拳头 → 全部关闭\n"
                "  1 指 → 打开灯光     2 指(食+中并拢) → 关闭灯光     3 指 → 打开风扇\n"
                "  4 指 → 关闭空调     5 指 → 回家模式\n"
                "  👍 拇指 → 调高亮度   👎 拇指下 → 调低亮度（仅 MediaPipe 后端）\n"
                "  ✌️ 比耶(食+中张开成V) → 打开窗帘   🤙 六 → 打开电视\n"
                "  🤘 摇滚 → 影院模式   🤟 ILY → 睡眠模式\n"
                "  提示：两指【并拢】=关灯，两指【张开V】=开窗帘"
            )
            try:
                backend.start()
            except Exception as exc:
                backend_error = f"手势后端启动失败：{exc}"
                self.log.emit(backend_error)
                backend = None
        if backend is None:
            self.log.emit("摄像头预览已启动，但手势识别未启用")
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self.log.emit("摄像头读取失败")
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                raw_gesture = backend.recognize(rgb) if backend is not None else None
                gesture = self._stabilizer.push(raw_gesture)
                if backend is not None:
                    rgb = backend.annotate(rgb, raw_gesture)

                now = time.time()
                stable_label = gesture.label if gesture else None
                # 触发门：保持确认 + 边沿触发 + 冷却
                fire_label = self._gate.update(stable_label, now) if backend is not None else None
                hold_progress = self._gate.hold_progress(stable_label, now) if backend is not None else 0.0

                _draw_status_overlay(
                    cv2,
                    rgb,
                    raw_gesture,
                    gesture,
                    backend.display_name if backend is not None else "摄像头预览",
                    backend_error,
                    hold_progress,
                )

                if fire_label is not None and gesture is not None:
                    command = self._mapper.to_command(fire_label, gesture.confidence)
                    if command:
                        self.recognized.emit(fire_label)
                        self.command_detected.emit(command)
                        self.log.emit(
                            f"识别手势：{fire_label}（{backend.display_name}，置信度 {gesture.confidence:.2f}）"
                        )
                self.frame_ready.emit(rgb)
                self.msleep(30)
        finally:
            self._stabilizer.clear()
            self._gate.reset()
            if backend is not None:
                backend.stop()
            cap.release()
            self.log.emit("手势监听已停止")


def _draw_status_overlay(
    cv2,
    rgb_frame,
    raw: GestureResult | None,
    stable: GestureResult | None,
    backend_name: str,
    error: str = "",
    hold_progress: float = 0.0,
) -> None:
    """画面顶部叠加调试信息。

    第 1 行：后端名 + 当前状态（waiting / raw label / stable label + 置信度）。
    第 2 行（rule 后端有 fingers 数据时）：T/I/M/R/P 各根手指的实时判定（1/0）。
    第 3 行：确认进度条 —— 保持手势时填充，满格即触发，给用户"再坚持一下"的反馈。
    """
    color = (34, 197, 94) if stable else (251, 191, 36)
    status = "waiting"
    if error:
        status = "backend unavailable"
        color = (248, 113, 113)
    if raw is not None:
        status = f"raw {raw.label} {raw.confidence:.2f}"
    if stable is not None:
        status = f"stable {stable.label} {stable.confidence:.2f}"
    text = f"{backend_name}: {status}"

    width = rgb_frame.shape[1]
    panel_right = min(520, width - 8)
    fingers = (raw or stable).fingers if (raw or stable) else ()
    show_progress = hold_progress > 0.0
    panel_height = 42
    if fingers:
        panel_height = 72
    if show_progress:
        panel_height = max(panel_height, 92)

    cv2.rectangle(rgb_frame, (8, 8), (panel_right, panel_height), (15, 23, 42), -1)
    cv2.putText(rgb_frame, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    if fingers:
        labels = ("T", "I", "M", "R", "P")
        x = 16
        for char, ext in zip(labels, fingers):
            finger_color = (34, 197, 94) if ext else (148, 163, 184)
            cv2.putText(
                rgb_frame, f"{char}:{1 if ext else 0}", (x, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, finger_color, 2, cv2.LINE_AA,
            )
            x += 70

    if show_progress:
        bar_x, bar_y = 16, panel_height - 16
        bar_w = panel_right - 32
        cv2.rectangle(rgb_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (51, 65, 85), -1)
        fill = int(bar_w * min(1.0, hold_progress))
        # 进度满了用绿色（即将触发），否则琥珀
        bar_color = (34, 197, 94) if hold_progress >= 0.999 else (245, 158, 11)
        cv2.rectangle(rgb_frame, (bar_x, bar_y), (bar_x + fill, bar_y + 8), bar_color, -1)
        cv2.putText(
            rgb_frame, "confirming", (bar_x, bar_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (203, 213, 225), 1, cv2.LINE_AA,
        )
