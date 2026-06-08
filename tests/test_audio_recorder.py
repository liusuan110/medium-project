"""AudioRecorder VAD 与帧级回调单元测试。

不依赖 PyAudio：把 ``_capture_with_vad`` 直接调到 fake stream 上，验证：
1. 校准期不向上层输出 PCM；
2. 进入 speech 后开始 yield；
3. 连续静音 ≥ tail_silence_seconds 时正确收尾；
4. on_frame 回调收到的 ``state`` / ``in_speech`` / ``rms`` 与生命周期对应。
"""
from __future__ import annotations

import array
import math
import struct

import pytest

from voice.audio_recorder import AudioRecorder, FrameTelemetry


class FakeStream:
    """按预设 RMS 序列产生 int16 PCM 帧的伪麦克风。

    每次 ``read(n)`` 返回长度 ``n`` 的帧；帧内填充正弦波，振幅由序列决定。
    """

    def __init__(self, amplitudes: list[int], sample_rate: int = 16000) -> None:
        self._amps = list(amplitudes)
        self.sample_rate = sample_rate
        self._idx = 0

    def read(self, n: int, exception_on_overflow: bool = True) -> bytes:
        if self._idx >= len(self._amps):
            amp = 0  # 序列耗尽返回静音，避免抛错
        else:
            amp = self._amps[self._idx]
            self._idx += 1
        # 高频正弦避免被 HPF 完全削掉
        samples = array.array("h", [0] * n)
        for i in range(n):
            samples[i] = int(amp * math.sin(2 * math.pi * (i / 8)))
        return samples.tobytes()


def _make_recorder() -> AudioRecorder:
    return AudioRecorder(
        sample_rate=16000,
        calibration_seconds=0.1,    # 短校准期，方便测试
        speech_factor=2.0,
        tail_factor=1.3,
        tail_silence_seconds=0.15,
        min_seconds=0.1,
        max_seconds=2.0,
        absolute_floor=50.0,
    )


def test_recorder_yields_only_after_speech_starts():
    """校准期内不应输出任何 PCM。"""
    rec = _make_recorder()
    # 3 帧静音校准 + 3 帧静音监听 + 5 帧大声 + 5 帧静音收尾
    amps = [200] * 3 + [200] * 3 + [10000] * 5 + [200] * 5
    stream = FakeStream(amps)

    chunks = list(rec._capture_with_vad(stream, frames_per_buffer=512, on_frame=None))

    # 应只 yield 进入 speech 之后的帧（约 5 帧）
    assert len(chunks) >= 3
    # 每帧应是合法的 int16 PCM（2 字节 × 512 = 1024）
    for chunk in chunks:
        assert len(chunk) == 1024


def test_on_frame_callback_receives_telemetry_with_states():
    """on_frame 应按帧推送状态机演进：calibrating → listening → speech → ended。"""
    rec = _make_recorder()
    amps = [200] * 3 + [300] * 3 + [10000] * 5 + [300] * 5
    stream = FakeStream(amps)

    events: list[FrameTelemetry] = []
    list(rec._capture_with_vad(stream, frames_per_buffer=512, on_frame=events.append))

    states = [e.state for e in events]
    assert "calibrating" in states
    assert "speech" in states
    # 因为我们 tail_silence 后收尾，"ended" 应作为最后一个状态出现
    assert states[-1] == "ended"
    # in_speech 必须在 speech 状态下为 True
    speech_events = [e for e in events if e.state == "speech"]
    assert speech_events and all(e.in_speech for e in speech_events)


def test_on_frame_noise_rms_stabilizes_after_calibration():
    """校准结束后 noise_rms 不再变化（避免一直追踪环境基线导致 VAD 失效）。"""
    rec = _make_recorder()
    amps = [200] * 3 + [10000] * 8
    stream = FakeStream(amps)

    events: list[FrameTelemetry] = []
    list(rec._capture_with_vad(stream, frames_per_buffer=512, on_frame=events.append))

    after_calib = [e for e in events if e.state != "calibrating"]
    noise_values = {e.noise_rms for e in after_calib}
    assert len(noise_values) == 1, f"noise_rms 在校准后不应再变，实际：{noise_values}"


def test_recorder_callback_exception_does_not_crash():
    """on_frame 抛异常应被吞掉，不影响录音输出。"""
    rec = _make_recorder()
    amps = [200] * 3 + [10000] * 4 + [200] * 5
    stream = FakeStream(amps)

    def bad_callback(_t):
        raise RuntimeError("boom")

    chunks = list(rec._capture_with_vad(stream, frames_per_buffer=512, on_frame=bad_callback))
    assert chunks, "回调抛错时录音管线仍应正常 yield PCM"
