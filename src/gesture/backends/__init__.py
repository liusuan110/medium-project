from __future__ import annotations

from config.runtime import RuntimeSettings
from gesture.backends.base import GestureBackend
from gesture.backends.mediapipe_tasks_backend import MediaPipeTasksGestureBackend
from gesture.backends.rule_backend import RuleGestureBackend


def create_gesture_backend(name: str, settings: RuntimeSettings) -> GestureBackend:
    normalized = (name or settings.gesture_backend).strip().lower()
    if normalized in {"mediapipe", "mediapipe_tasks", "tasks"}:
        return MediaPipeTasksGestureBackend(settings)
    return RuleGestureBackend(settings)


def available_gesture_backends() -> dict[str, str]:
    return {
        "rule": "规则分类器",
        "mediapipe": "MediaPipe Gesture Recognizer",
    }
