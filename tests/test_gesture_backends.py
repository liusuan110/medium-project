from __future__ import annotations

from config.runtime import RuntimeSettings
from gesture.backends import create_gesture_backend
from gesture.backends.mediapipe_tasks_backend import _normalize_label
from gesture.backends.rule_backend import RuleGestureBackend
from gesture.hand_classifier import GestureResult
from gesture.stabilizer import GestureStabilizer


class FakeLandmarks:
    landmark = []


class FakeHands:
    def process(self, frame):
        return type("Result", (), {"multi_hand_landmarks": [FakeLandmarks()]})()


def test_create_rule_backend_by_default():
    backend = create_gesture_backend("rule", RuntimeSettings())

    assert backend.name == "rule"


def test_rule_backend_filters_low_confidence_result(monkeypatch):
    backend = RuleGestureBackend(RuntimeSettings(gesture_confidence_threshold=0.9))
    backend._hands = FakeHands()
    backend._mode = "solutions"
    monkeypatch.setattr(backend._classifier, "classify", lambda landmarks, handedness=None: GestureResult("palm", 0.5))

    assert backend.recognize(object()) is None


def test_rule_backend_returns_unified_result(monkeypatch):
    backend = RuleGestureBackend(RuntimeSettings(gesture_confidence_threshold=0.5))
    backend._hands = FakeHands()
    backend._mode = "solutions"
    monkeypatch.setattr(backend._classifier, "classify", lambda landmarks, handedness=None: GestureResult("fist", 0.91))

    result = backend.recognize(object())

    assert result == GestureResult("fist", 0.91, "rule")


def test_mediapipe_label_mapping_matches_local_gestures():
    assert _normalize_label("Open_Palm") == "finger_5"
    assert _normalize_label("Closed_Fist") == "fist"
    assert _normalize_label("Pointing_Up") == "finger_1"
    # 新增：原本被映射到 finger_2 的 Victory 现在使用专属标签
    assert _normalize_label("Victory") == "victory"
    assert _normalize_label("Thumb_Up") == "thumb_up"
    assert _normalize_label("Thumb_Down") == "thumb_down"
    assert _normalize_label("ILoveYou") == "i_love_you"
    # 未知标签仍返回空串
    assert _normalize_label("Unknown_Pose") == ""


def test_stabilizer_waits_for_enough_votes():
    stabilizer = GestureStabilizer(window_size=5, min_votes=3)

    assert stabilizer.push(GestureResult("finger_5", 0.7)) is None
    assert stabilizer.push(GestureResult("fist", 0.9)) is None
    assert stabilizer.push(GestureResult("finger_5", 0.8)) is None
    stable = stabilizer.push(GestureResult("finger_5", 0.9))

    assert stable == GestureResult("finger_5", 0.8, "rule")
