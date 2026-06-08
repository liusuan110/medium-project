"""声纹注册 QThread：顺序采集 N 段 VAD 录音后建立模板。

不直接复用 VoiceWorker，因为后者是一个长循环监听 + ASR 调用；注册场景需要的是
"录一段就停 / 提示再录一段"。两者隔离更易测试也更易理解。
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QThread, Signal

from voice.audio_recorder import AudioRecorder


class VoiceprintEnrollmentWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(object)   # VoiceprintTemplate / EmbeddingTemplate
    finished_error = Signal(str)

    def __init__(
        self,
        authorizer: Any,  # VoiceprintAuthorizer 或 ResemblyzerAuthorizer（鸭子类型，接口一致）
        user_id: str,
        sample_count: int = 5,
        sample_rate: int = 16000,
        max_seconds: float = 4.0,
        denoise: bool = True,
    ) -> None:
        super().__init__()
        self.authorizer = authorizer
        self.user_id = user_id
        self.sample_count = max(1, sample_count)
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        # 与验证路径保持一致的降噪开关：enroll 与 verify 必须同样处理才匹配
        self.denoise = denoise
        self._abort = False

    def stop(self) -> None:
        self._abort = True

    def run(self) -> None:
        recorder = AudioRecorder(
            sample_rate=self.sample_rate, max_seconds=self.max_seconds, denoise=self.denoise
        )
        samples: list[bytes] = []
        try:
            for idx in range(1, self.sample_count + 1):
                if self._abort:
                    self.finished_error.emit("注册已取消")
                    return
                self.progress.emit(
                    f"请朗读第 {idx}/{self.sample_count} 段（建议 2 秒内的同一短语，如“打开灯光”）"
                )
                pcm = recorder.record_pcm()
                if not pcm:
                    self.progress.emit("未检测到语音，跳过本段，请再试一次")
                    continue
                samples.append(pcm)
                self.progress.emit(f"已采集第 {idx} 段（{len(pcm)} 字节 PCM）")

            if not samples:
                self.finished_error.emit("未采集到任何有效语音，注册失败")
                return

            template = self.authorizer.enroll(self.user_id, samples)
            self.progress.emit(
                f"声纹模板已落盘：{self.user_id}（采集 {template.sample_count} 段语音）"
            )
            self.finished_ok.emit(template)
        except Exception as exc:
            self.finished_error.emit(f"声纹注册异常：{exc}")
