from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class RuntimeSettings:
    asr_backend: str = "baidu"
    gesture_backend: str = "rule"
    vosk_model_path: str = ""
    camera_index: int = 0
    record_seconds: float = 3.0
    sample_rate: int = 16000
    denoise_enabled: bool = True
    gesture_cooldown_seconds: float = 2.0
    gesture_hold_seconds: float = 0.7
    gesture_model_path: str = ""
    gesture_landmarker_model_path: str = ""
    gesture_confidence_threshold: float = 0.5
    gesture_stable_frames: int = 5
    gesture_min_votes: int = 3
    gesture_allow_tasks: bool = False
    show_camera_preview: bool = False
    voiceprint_dir: str = "models/voiceprint"
    voiceprint_user: str = "default"
    voiceprint_threshold: float = 0.4
    voiceprint_enabled: bool = False
    voiceprint_enroll_samples: int = 5
    voiceprint_backend: str = "auto"          # auto / embedding / mfcc
    voiceprint_embed_threshold: float = 0.75  # d-vector 余弦阈值


def load_runtime_settings() -> RuntimeSettings:
    if load_dotenv:
        load_dotenv()
    return RuntimeSettings(
        asr_backend=os.getenv("ASR_BACKEND", "baidu").strip().lower() or "baidu",
        gesture_backend=os.getenv("GESTURE_BACKEND", "rule").strip().lower() or "rule",
        vosk_model_path=os.getenv("VOSK_MODEL_PATH", "").strip(),
        camera_index=_env_int("CAMERA_INDEX", 0),
        record_seconds=_env_float("RECORD_SECONDS", 3.0),
        sample_rate=_env_int("SAMPLE_RATE", 16000),
        denoise_enabled=os.getenv("DENOISE_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
        gesture_cooldown_seconds=_env_float("GESTURE_COOLDOWN_SECONDS", 2.0),
        gesture_hold_seconds=_env_float("GESTURE_HOLD_SECONDS", 0.7),
        gesture_model_path=os.getenv("GESTURE_MODEL_PATH", "").strip(),
        gesture_landmarker_model_path=os.getenv("GESTURE_LANDMARKER_MODEL_PATH", "").strip(),
        gesture_confidence_threshold=_env_float("GESTURE_CONFIDENCE_THRESHOLD", 0.5),
        gesture_stable_frames=_env_int("GESTURE_STABLE_FRAMES", 5),
        gesture_min_votes=_env_int("GESTURE_MIN_VOTES", 3),
        gesture_allow_tasks=os.getenv("GESTURE_ALLOW_TASKS", "").strip().lower() in {"1", "true", "yes", "on"},
        show_camera_preview=os.getenv("SHOW_CAMERA_PREVIEW", "").strip().lower() in {"1", "true", "yes", "on"},
        voiceprint_dir=os.getenv("VOICEPRINT_DIR", "models/voiceprint").strip() or "models/voiceprint",
        voiceprint_user=os.getenv("VOICEPRINT_USER", "default").strip() or "default",
        voiceprint_threshold=_env_float("VOICEPRINT_THRESHOLD", 0.4),
        voiceprint_enroll_samples=_env_int("VOICEPRINT_ENROLL_SAMPLES", 5),
        voiceprint_enabled=os.getenv("VOICEPRINT_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"},
        voiceprint_backend=os.getenv("VOICEPRINT_BACKEND", "auto").strip().lower() or "auto",
        voiceprint_embed_threshold=_env_float("VOICEPRINT_EMBED_THRESHOLD", 0.75),
    )
