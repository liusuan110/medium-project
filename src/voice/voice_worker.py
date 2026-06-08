from __future__ import annotations

import time
from collections.abc import Iterator

from PySide6.QtCore import QThread, Signal

from auth.voiceprint import VoiceprintAuthorizer
from config.runtime import RuntimeSettings, load_runtime_settings
from core.command_parser import CommandParser
from voice.audio_recorder import AudioRecorder, FrameTelemetry
from voice.backends import create_asr_backend


class _BufferedRecorder:
    """把已录好的 PCM 包装成一个"假的录音器"，让 ASR 后端无须改接口即可复用。

    保留 sample_rate 字段与 record_pcm / record_chunks 接口，行为与 AudioRecorder 一致；
    用于声纹校验通过后，把同一段语音再交给 ASR 后端做识别。
    """

    def __init__(self, pcm: bytes, sample_rate: int) -> None:
        self._pcm = pcm
        self.sample_rate = sample_rate

    def record_pcm(self, on_frame=None) -> bytes:
        return self._pcm

    def record_chunks(self, frames_per_buffer: int = 1024, on_frame=None) -> Iterator[bytes]:
        bytes_per_chunk = frames_per_buffer * 2  # 16-bit mono
        for i in range(0, len(self._pcm), bytes_per_chunk):
            yield self._pcm[i : i + bytes_per_chunk]


class VoiceWorker(QThread):
    command_detected = Signal(object)
    recognized = Signal(str)
    partial_recognized = Signal(str)        # G4：Vosk 等流式后端的中途识别片段
    log = Signal(str)
    state_changed = Signal(str)             # G1：idle / calibrating / listening / speech / recognizing / error
    audio_level = Signal(float)             # G2：0..1 归一化的麦克风电平
    spectrum_ready = Signal(object)         # K：实时频谱，list[float]，每个频带 0..1

    # 电平上报最小间隔（秒），避免信号刷屏
    _LEVEL_THROTTLE_S = 0.05
    # RMS 上限基准，超过即取 1.0；普通讲话 RMS 多在 1500-6000，留些 headroom
    _LEVEL_RMS_FULLSCALE = 8000.0
    # 频谱上报最小间隔（秒）与频带数
    _SPECTRUM_THROTTLE_S = 0.033
    _SPECTRUM_BANDS = 28

    def __init__(
        self,
        backend_name: str | None = None,
        settings: RuntimeSettings | None = None,
        voiceprint_authorizer: VoiceprintAuthorizer | None = None,
        voiceprint_user: str | None = None,
    ) -> None:
        super().__init__()
        self._running = False
        self._parser = CommandParser()
        self._settings = settings or load_runtime_settings()
        self._backend_name = backend_name or self._settings.asr_backend
        self._voiceprint = voiceprint_authorizer
        self._voiceprint_user = voiceprint_user
        self._last_level_ts = 0.0
        self._last_spectrum_ts = 0.0
        self._last_state = ""

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------ thread main
    def run(self) -> None:
        self._emit_state("idle")
        backend = create_asr_backend(self._backend_name, self._settings)
        status = backend.status()
        if not status.ok:
            self.log.emit(status.message)
            self._emit_state("error")
            return

        voiceprint_enabled = bool(
            self._voiceprint
            and self._voiceprint_user
            and self._voiceprint.has_template(self._voiceprint_user)
        )
        if self._voiceprint and self._voiceprint_user and not voiceprint_enabled:
            self.log.emit(
                f"声纹校验已开启但用户 {self._voiceprint_user} 尚未录入模板，将跳过校验"
            )

        recorder = AudioRecorder(
            sample_rate=self._settings.sample_rate,
            max_seconds=max(self._settings.record_seconds + 2.0, 4.0),
            denoise=self._settings.denoise_enabled,
        )
        self._running = True
        if voiceprint_enabled:
            self.log.emit(
                f"语音监听已启动：{backend.display_name}（声纹校验：{self._voiceprint_user}）"
            )
        else:
            self.log.emit(f"语音监听已启动：{backend.display_name}")
        self.log.emit(
            "录音流程：① 黄灯校准 0.3s（保持安静） ② 蓝灯聆听（等你开口） "
            "③ 绿灯录音（自动跟随）④ 静音 0.6s 自动结束 → 橙灯识别 → 蓝灯等下一句"
        )
        self.log.emit(
            "请正对麦克风正常说话，太轻可能触发不了 VAD；如长时间无反应，看右侧电平表确认是否在收音"
        )
        self._noise_rms_seen = 0.0
        self._last_speech_time = time.monotonic()

        while self._running:
            try:
                if voiceprint_enabled:
                    text = self._recognize_with_voiceprint(backend, recorder)
                else:
                    text = backend.recognize(
                        recorder,
                        on_partial=self._on_partial,
                        on_frame=self._on_frame,
                    )
                if text is None:
                    continue
                if not text:
                    self._handle_empty_recognition()
                    continue
                self._last_speech_time = time.monotonic()
                self.recognized.emit(text)
                command = self._parser.parse(text, source="voice", confidence=0.92)
                if command:
                    self.command_detected.emit(command)
                else:
                    self.log.emit(f"语音内容未匹配指令：{text}")
                self._emit_state("listening")
            except Exception as exc:
                self.log.emit(self._format_error(exc))
                self._emit_state("error")
                self.msleep(1200)
        self.log.emit("语音监听已停止")
        self._emit_state("idle")

    # ------------------------------------------------------------------ voiceprint path
    def _recognize_with_voiceprint(self, backend, recorder: AudioRecorder) -> str | None:
        pcm = recorder.record_pcm(on_frame=self._on_frame)
        if not pcm:
            return ""
        self._emit_state("recognizing")
        ok, score = self._voiceprint.verify(pcm, self._voiceprint_user)  # type: ignore[union-attr]
        if not ok:
            self.log.emit(
                f"声纹校验未通过（相似度 {score:.2f} < {self._voiceprint.threshold:.2f}），拒绝执行"  # type: ignore[union-attr]
            )
            return None
        self.log.emit(f"声纹校验通过（相似度 {score:.2f}）")
        buffered = _BufferedRecorder(pcm, recorder.sample_rate)
        return backend.recognize(buffered, on_partial=self._on_partial)

    # ------------------------------------------------------------------ frame / partial callbacks
    def _on_frame(self, telemetry: FrameTelemetry) -> None:
        # 状态切换：把 recorder 的状态映射到对外状态机
        if telemetry.state == "calibrating":
            self._emit_state("calibrating")
        elif telemetry.in_speech:
            self._emit_state("speech")
        elif telemetry.state == "ended":
            self._emit_state("recognizing")
        else:
            self._emit_state("listening")

        # 记录最近一次估计的环境噪声（用于 VAD 超时诊断）
        if telemetry.noise_rms > 0:
            self._noise_rms_seen = telemetry.noise_rms

        # 频谱节流上报（独立于电平节流）
        now = time.monotonic()
        if telemetry.pcm and now - self._last_spectrum_ts >= self._SPECTRUM_THROTTLE_S:
            self._last_spectrum_ts = now
            try:
                from voice.spectrum import compute_spectrum_bands

                bands = compute_spectrum_bands(
                    telemetry.pcm,
                    sample_rate=self._settings.sample_rate,
                    n_bands=self._SPECTRUM_BANDS,
                )
                self.spectrum_ready.emit(bands)
            except Exception:
                pass

        # 电平节流上报
        if now - self._last_level_ts < self._LEVEL_THROTTLE_S:
            return
        self._last_level_ts = now
        level = min(1.0, telemetry.rms / self._LEVEL_RMS_FULLSCALE)
        self.audio_level.emit(level)

    # ------------------------------------------------------------------ 空识别诊断
    def _handle_empty_recognition(self) -> None:
        """ASR 返回空字符串：可能 VAD 没检测到说话，也可能录到了但 ASR 解码失败。

        前者属于"麦克风/环境/距离"问题，后者属于"识别后端"问题。两种情况给不同提示。
        """
        self._emit_state("listening")
        # 估算"系统这次又等了多久没说话" —— 用噪声水平推算大概的触发阈值
        thr = max(self._noise_rms_seen * 1.8, 40.0) if self._noise_rms_seen > 0 else 40.0
        elapsed = time.monotonic() - self._last_speech_time
        if elapsed > 8.0:
            # 长时间没听到说话，给出诊断信息（避免一直 spam）
            self.log.emit(
                f"长时间未检测到说话：环境噪声 RMS≈{self._noise_rms_seen:.0f}，"
                f"触发阈值≈{thr:.0f}。请说话更接近麦克风或更大声；"
                "或确认系统设置 → 隐私 → 麦克风 已授权 Python"
            )
            self._last_speech_time = time.monotonic()  # 重置避免重复刷屏
        else:
            self.log.emit("未识别到有效语音")

    def _on_partial(self, text: str) -> None:
        if text:
            self.partial_recognized.emit(text)

    # ------------------------------------------------------------------ helpers
    def _emit_state(self, state: str) -> None:
        if state != self._last_state:
            self._last_state = state
            self.state_changed.emit(state)

    def _format_error(self, exc: Exception) -> str:
        """根据具体异常类型给出中文化提示。"""
        try:
            from voice.baidu_asr import (
                BaiduAudioError,
                BaiduAuthError,
                BaiduNetworkError,
            )
        except Exception:
            BaiduAudioError = BaiduAuthError = BaiduNetworkError = type("_", (), {})  # type: ignore[assignment]

        if isinstance(exc, BaiduAuthError):  # type: ignore[arg-type]
            return f"语音监听异常（认证失败）：{exc}；请检查 BAIDU_API_KEY/SECRET_KEY"
        if isinstance(exc, BaiduNetworkError):  # type: ignore[arg-type]
            return f"语音监听异常（网络）：{exc}；将在 1.2 秒后重试"
        if isinstance(exc, BaiduAudioError):  # type: ignore[arg-type]
            return f"语音监听异常（音频不合规）：{exc}；请尝试重新说话"
        return f"语音监听异常：{exc}"
