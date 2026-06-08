from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from config.runtime import RuntimeSettings
from core.backend_status import BackendStatus
from gesture.hand_classifier import GestureResult, HandGestureClassifier

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class RuleGestureBackend:
    name = "rule"
    display_name = "规则分类器"

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self._classifier = HandGestureClassifier()
        self._hands = None
        self._mp = None
        self._mode = ""
        self._last_hand_landmarks = None
        self._last_points = None

    def status(self) -> BackendStatus:
        try:
            import mediapipe as mp
        except Exception as exc:
            return BackendStatus(False, f"MediaPipe 未安装或不可用：{exc}")
        if hasattr(mp, "solutions"):
            return BackendStatus(True, "规则分类器已就绪（MediaPipe Solutions）")

        model_path = _landmarker_model_path(self.settings)
        if not model_path.exists():
            return BackendStatus(
                False,
                "当前 MediaPipe 版本没有 solutions API；规则分类器需要 hand_landmarker.task。"
                f"请运行 scripts/download_gesture_models.py 或设置 GESTURE_LANDMARKER_MODEL_PATH。当前查找：{model_path}",
            )
        try:
            from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker  # noqa: F401
        except Exception as exc:
            return BackendStatus(False, f"MediaPipe HandLandmarker 不可用：{exc}")
        return BackendStatus(True, "规则分类器已就绪")

    def start(self) -> None:
        import mediapipe as mp

        self._mp = mp
        if hasattr(mp, "solutions"):
            self._mode = "solutions"
            self._hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.65)
            return

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions

        model_path = _landmarker_model_path(self.settings)
        base_options = BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU)
        options = HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=self.settings.gesture_confidence_threshold,
            min_hand_presence_confidence=self.settings.gesture_confidence_threshold,
            min_tracking_confidence=self.settings.gesture_confidence_threshold,
        )
        self._mode = "tasks"
        self._hands = HandLandmarker.create_from_options(options)

    def stop(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        self._last_hand_landmarks = None
        self._last_points = None

    def recognize(self, rgb_frame) -> GestureResult | None:
        if self._hands is None:
            self.start()
        if self._mode == "solutions":
            gesture = self._recognize_with_solutions(rgb_frame)
        else:
            gesture = self._recognize_with_tasks(rgb_frame)
        if gesture is None:
            return None
        if gesture.confidence < self.settings.gesture_confidence_threshold:
            return None
        return gesture

    def _recognize_with_solutions(self, rgb_frame) -> GestureResult | None:
        results = self._hands.process(rgb_frame)
        if not results.multi_hand_landmarks:
            self._last_hand_landmarks = None
            self._last_points = None
            return None
        self._last_hand_landmarks = results.multi_hand_landmarks[0]
        self._last_points = self._last_hand_landmarks.landmark
        handedness = _solutions_handedness_label(results)
        return self._classifier.classify(self._last_hand_landmarks, handedness)

    def _recognize_with_tasks(self, rgb_frame) -> GestureResult | None:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._hands.detect(image)
        if not result.hand_landmarks:
            self._last_hand_landmarks = None
            self._last_points = None
            return None
        points = result.hand_landmarks[0]
        self._last_points = points
        landmarks = SimpleNamespace(landmark=points)
        self._last_hand_landmarks = landmarks
        handedness = _tasks_handedness_label(result)
        return self._classifier.classify(landmarks, handedness)

    def annotate(self, rgb_frame, result: GestureResult | None):
        if self._mp is not None and self._mode == "solutions" and self._last_hand_landmarks is not None and hasattr(self._mp, "solutions"):
            self._mp.solutions.drawing_utils.draw_landmarks(
                rgb_frame,
                self._last_hand_landmarks,
                self._mp.solutions.hands.HAND_CONNECTIONS,
            )
        elif self._last_points:
            _draw_landmarks(rgb_frame, self._last_points)
        return rgb_frame


def _solutions_handedness_label(results) -> str | None:
    if not getattr(results, "multi_handedness", None):
        return None
    classifications = getattr(results.multi_handedness[0], "classification", [])
    if not classifications:
        return None
    return getattr(classifications[0], "label", None)


def _tasks_handedness_label(result) -> str | None:
    if not getattr(result, "handedness", None) or not result.handedness[0]:
        return None
    return getattr(result.handedness[0][0], "category_name", None)


def _draw_landmarks(rgb_frame, points) -> None:
    try:
        import cv2
    except Exception:
        return

    height, width = rgb_frame.shape[:2]
    xy = [(int(point.x * width), int(point.y * height)) for point in points]
    for start, end in HAND_CONNECTIONS:
        cv2.line(rgb_frame, xy[start], xy[end], (99, 230, 190), 2, cv2.LINE_AA)
    for point in xy:
        cv2.circle(rgb_frame, point, 4, (255, 209, 102), -1, cv2.LINE_AA)


def _landmarker_model_path(settings: RuntimeSettings) -> Path:
    if settings.gesture_landmarker_model_path:
        return Path(settings.gesture_landmarker_model_path).expanduser()
    return Path(__file__).resolve().parents[3] / "models" / "hand_landmarker.task"
