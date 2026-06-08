from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from core.backend_status import BackendStatus
from voice.audio_recorder import AudioRecorder, FrameCallback


class AsrBackend(Protocol):
    name: str
    display_name: str

    def status(self) -> BackendStatus:
        ...

    def recognize(
        self,
        recorder: AudioRecorder,
        on_partial: Callable[[str], None] | None = None,
        on_frame: FrameCallback | None = None,
    ) -> str:
        """录一句话并返回识别文本。

        - ``on_partial``：流式后端（Vosk）边识别边把"目前听到的片段"通过该回调
          推出，可立刻在 UI 显示；不支持流式的后端（百度短语音）可忽略。
        - ``on_frame``：录音帧级回调，转给 ``AudioRecorder`` 用于驱动 UI
          状态灯与电平表。
        """
        ...
