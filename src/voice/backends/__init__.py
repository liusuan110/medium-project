from __future__ import annotations

from config.runtime import RuntimeSettings
from voice.backends.baidu_backend import BaiduAsrBackend
from voice.backends.base import AsrBackend
from voice.backends.vosk_backend import VoskAsrBackend


def create_asr_backend(name: str, settings: RuntimeSettings) -> AsrBackend:
    normalized = (name or settings.asr_backend).strip().lower()
    if normalized == "vosk":
        return VoskAsrBackend(settings)
    return BaiduAsrBackend(settings)


def available_asr_backends() -> dict[str, str]:
    return {
        "baidu": "百度云短语音",
        "vosk": "Vosk 离线识别",
    }
