from __future__ import annotations

from collections.abc import Callable

from config.runtime import RuntimeSettings
from core.backend_status import BackendStatus
from voice.audio_recorder import AudioRecorder, FrameCallback
from voice.baidu_asr import BaiduAsrClient
from voice.settings import load_baidu_settings


class BaiduAsrBackend:
    name = "baidu"
    display_name = "百度云短语音"

    def __init__(self, settings: RuntimeSettings) -> None:
        self.runtime_settings = settings
        self.baidu_settings = load_baidu_settings()
        self._client: BaiduAsrClient | None = None

    def status(self) -> BackendStatus:
        if not self.baidu_settings.configured:
            return BackendStatus(False, "百度语音配置缺失，请先填写 .env；手动输入仍可演示")
        return BackendStatus(True, "百度语音配置已就绪")

    def recognize(
        self,
        recorder: AudioRecorder,
        on_partial: Callable[[str], None] | None = None,
        on_frame: FrameCallback | None = None,
    ) -> str:
        status = self.status()
        if not status.ok:
            raise RuntimeError(status.message)
        if self._client is None:
            self._client = BaiduAsrClient(self.baidu_settings)
        # 百度短语音非流式，``on_partial`` 无视。``on_frame`` 转给 recorder。
        pcm = recorder.record_pcm(on_frame=on_frame)
        if not pcm:
            return ""
        return self._client.recognize_pcm(pcm, sample_rate=recorder.sample_rate)
