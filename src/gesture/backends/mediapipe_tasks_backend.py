from __future__ import annotations

from pathlib import Path

from config.runtime import RuntimeSettings
from core.backend_status import BackendStatus
from gesture.hand_classifier import GestureResult


class MediaPipeTasksGestureBackend:
    name = "mediapipe"
    display_name = "MediaPipe Gesture Recognizer"

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self._recognizer = None
        self._mp = None

    def status(self) -> BackendStatus:
        if not self.settings.gesture_allow_tasks:
            return BackendStatus(
                False,
                "MediaPipe Tasks 手势后端默认关闭；当前稳定路线是规则分类器。"
                "如需实验官方 .task 后端，请设置 GESTURE_ALLOW_TASKS=true",
            )
        model_path = _gesture_model_path(self.settings)
        if not model_path.exists():
            return BackendStatus(
                False,
                "MediaPipe 手势模型不存在。请运行 scripts/download_gesture_models.py "
                f"或设置 GESTURE_MODEL_PATH。当前查找：{model_path}",
            )
        try:
            import mediapipe  # noqa: F401
            from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: F401
            from mediapipe.tasks.python.vision.gesture_recognizer import GestureRecognizer  # noqa: F401
        except Exception as exc:
            return BackendStatus(False, f"MediaPipe Tasks 不可用：{exc}")
        return BackendStatus(True, "MediaPipe Gesture Recognizer 已就绪")

    def start(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.gesture_recognizer import GestureRecognizer, GestureRecognizerOptions

        base_options = BaseOptions(
            model_asset_path=str(_gesture_model_path(self.settings)),
            delegate=BaseOptions.Delegate.CPU,
        )
        options = GestureRecognizerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=self.settings.gesture_confidence_threshold,
            min_hand_presence_confidence=self.settings.gesture_confidence_threshold,
            min_tracking_confidence=self.settings.gesture_confidence_threshold,
        )
        self._mp = mp
        self._recognizer = GestureRecognizer.create_from_options(options)

    def stop(self) -> None:
        if self._recognizer is not None:
            self._recognizer.close()
            self._recognizer = None

    def recognize(self, rgb_frame) -> GestureResult | None:
        if self._recognizer is None:
            self.start()
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._recognizer.recognize(image)
        if not result.gestures or not result.gestures[0]:
            return None
        category = result.gestures[0][0]
        label = _normalize_label(category.category_name)
        confidence = float(category.score)
        if not label or confidence < self.settings.gesture_confidence_threshold:
            return None
        return GestureResult(label=label, confidence=confidence, source=self.name)

    def annotate(self, rgb_frame, result: GestureResult | None):
        return rgb_frame


def _normalize_label(label: str) -> str:
    """官方 GestureRecognizer 的 7 类 canned 标签 → 本项目内部标签。

    映射策略与 ``HandGestureClassifier`` 的输出对齐：
    - Open_Palm → finger_5（同样代表"5 根都伸"）
    - Closed_Fist → fist
    - Pointing_Up → finger_1
    - Victory / Thumb_Up / Thumb_Down / ILoveYou → 各自的特定模式标签
    """
    normalized = label.strip().lower()
    return {
        "open_palm":   "finger_5",
        "closed_fist": "fist",
        "pointing_up": "finger_1",
        "victory":     "victory",
        "thumb_up":    "thumb_up",
        "thumb_down":  "thumb_down",
        "iloveyou":    "i_love_you",
    }.get(normalized, "")


def _gesture_model_path(settings: RuntimeSettings) -> Path:
    if settings.gesture_model_path:
        return Path(settings.gesture_model_path).expanduser()
    return Path(__file__).resolve().parents[3] / "models" / "gesture_recognizer.task"
