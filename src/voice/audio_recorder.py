"""麦克风采集 + DC/高通降噪 + 能量门限 VAD + 帧级回调。

录音逻辑（每次调用 record_pcm/record_chunks 走完整流程一次）：

1. 启动麦克风流；每 ``frames_per_buffer`` 个采样组成一帧。
2. 对每帧依次做：
   - 去直流（减帧均值）；
   - 一阶高通 y[n] = a*(y[n-1] + x[n] - x[n-1])，压制 50/60Hz 嗡声与桌面震动；
3. 前 ``calibration_seconds`` 用作环境噪声 RMS 估计，不向上层输出。
4. 进入语音监听：当帧 RMS > noise * ``speech_factor`` 视为说话开始；
   说话开始后若连续 ``tail_silence_seconds`` 帧低于 noise * ``tail_factor``，视为说话结束。
5. 整段语音不超过 ``max_seconds``；若一直没检测到语音，约 ``calibration + max_seconds``
   后退出，返回空 PCM。

回调机制（G1/G2）：调用 ``record_chunks(on_frame=...)`` 或 ``record_pcm(on_frame=...)``
可注入帧级观察者，参数为 ``FrameTelemetry``（包含 rms / noise_rms / state / in_speech 等），
供 UI 实时显示电平条与状态灯。回调必须非阻塞，否则会影响实时录音。

为了在没有 numpy 的环境也能工作，全部使用 stdlib ``array`` 与 Python 浮点运算；
单帧 512 采样的 Python 循环对 16kHz 实时录音绰绰有余。
"""
from __future__ import annotations

import array
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

# 录音生命周期状态（同时是 VoiceWorker.state_changed 信号的取值集合）
RecorderState = Literal["calibrating", "listening", "speech", "ended"]


@dataclass(frozen=True)
class FrameTelemetry:
    """单帧统计量；on_frame 回调的入参。"""

    frame_idx: int
    rms: float                # 当前帧能量（清洁 PCM 的 RMS）
    noise_rms: float          # 校准期估计的环境底噪
    state: RecorderState      # 当前生命周期阶段
    in_speech: bool           # 是否处于"已检测到说话"状态
    pcm: bytes = b""          # 当前帧降噪后的 int16 PCM，供上层做 FFT 频谱可视化


FrameCallback = Callable[[FrameTelemetry], None]


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        seconds: float = 3.0,
        min_seconds: float = 0.4,
        max_seconds: float | None = None,
        calibration_seconds: float = 0.5,
        speech_factor: float = 1.8,
        tail_factor: float = 1.3,
        tail_silence_seconds: float = 0.6,
        hpf_alpha: float = 0.97,
        absolute_floor: float = 40.0,
        onset_frames: int = 2,
        denoise: bool = True,
        agc: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        # seconds 作为"目标语句时长"保留为旧 API 别名；max_seconds 未显式给出时由 seconds 推导
        self.seconds = seconds
        self.min_seconds = max(0.1, min_seconds)
        self.max_seconds = max(self.min_seconds + 0.5, max_seconds if max_seconds is not None else seconds + 3.0)
        self.calibration_seconds = max(0.05, calibration_seconds)
        self.speech_factor = speech_factor
        self.tail_factor = tail_factor
        self.tail_silence_seconds = tail_silence_seconds
        self.hpf_alpha = hpf_alpha
        # 即使环境极静，也要求 RMS 大于该绝对下限才算"语音"，避免量化噪声触发
        self.absolute_floor = absolute_floor
        # 起始帧门限：需连续 onset_frames 帧超阈值才判"开口"，拒绝瞬时咔哒声
        self.onset_frames = max(1, onset_frames)
        self.denoise = denoise
        self.agc = agc
        # 校准期估计的噪声幅度谱（供谱减法使用）；每次录音重置
        self._noise_mag = None

    def record_pcm(self, on_frame: FrameCallback | None = None) -> bytes:
        pcm = b"".join(self.record_chunks(on_frame=on_frame))
        if not pcm:
            return pcm
        # 环境降噪（谱减）+ 自动增益，让识别引擎拿到更干净、电平稳定的语音
        try:
            from voice.denoise import normalize_rms, spectral_subtraction

            if self.denoise:
                pcm = spectral_subtraction(pcm, self._noise_mag)
            if self.agc:
                pcm = normalize_rms(pcm)
        except Exception:
            pass  # 降噪失败不影响原始录音可用
        return pcm

    def record_chunks(
        self,
        frames_per_buffer: int = 512,
        on_frame: FrameCallback | None = None,
    ) -> Iterator[bytes]:
        try:
            import pyaudio
        except Exception as exc:  # pragma: no cover - 仅在缺包环境触发
            raise RuntimeError(f"PyAudio 未安装或不可用：{exc}") from exc

        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=frames_per_buffer,
            )
            yield from self._capture_with_vad(stream, frames_per_buffer, on_frame)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"麦克风录音失败：{exc}") from exc
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    # ------------------------------------------------------------------ VAD
    def _capture_with_vad(
        self,
        stream,
        frames_per_buffer: int,
        on_frame: FrameCallback | None,
    ) -> Iterator[bytes]:
        frame_seconds = frames_per_buffer / float(self.sample_rate)
        calibration_frames = max(2, int(self.calibration_seconds / frame_seconds))
        tail_silence_frames = max(2, int(self.tail_silence_seconds / frame_seconds))
        min_voice_frames = max(1, int(self.min_seconds / frame_seconds))
        max_voice_frames = max(min_voice_frames + 1, int(self.max_seconds / frame_seconds))
        # 还需要给"等用户开口"留出时间窗：calibration + max_voice 之外再额外等 max_seconds
        max_total_frames = calibration_frames + max_voice_frames + int(self.max_seconds / frame_seconds)

        hpf_y = 0.0
        x_prev_dc = 0.0
        noise_rms = 0.0
        noise_samples = 0
        in_speech = False
        voiced_frames = 0
        silence_run = 0
        onset_run = 0  # 连续超阈值帧计数，用于起始门限
        self._noise_mag = None
        noise_mag_acc = None
        noise_mag_cnt = 0

        def _emit(idx: int, rms: float, state: RecorderState, speech: bool, pcm: bytes = b"") -> None:
            if on_frame is None:
                return
            try:
                on_frame(FrameTelemetry(idx, rms, noise_rms, state, speech, pcm))
            except Exception:
                # 回调出错不影响录音本身
                pass

        for frame_idx in range(max_total_frames):
            try:
                raw = stream.read(frames_per_buffer, exception_on_overflow=False)
            except Exception as exc:
                raise RuntimeError(f"麦克风读取失败：{exc}") from exc

            samples = array.array("h")
            samples.frombytes(raw)
            if not samples:
                continue

            cleaned_bytes, hpf_y, x_prev_dc, rms = _process_frame(samples, hpf_y, x_prev_dc, self.hpf_alpha)

            # 噪声基线（校准阶段）：同时累计 RMS 与噪声幅度谱
            if frame_idx < calibration_frames:
                noise_rms = (noise_rms * noise_samples + rms) / (noise_samples + 1)
                noise_samples += 1
                mag = _frame_mag(cleaned_bytes, frames_per_buffer)
                if mag is not None:
                    noise_mag_acc = mag if noise_mag_acc is None else noise_mag_acc + mag
                    noise_mag_cnt += 1
                _emit(frame_idx, rms, "calibrating", False, cleaned_bytes)
                continue

            if noise_mag_acc is not None and self._noise_mag is None and noise_mag_cnt > 0:
                self._noise_mag = noise_mag_acc / noise_mag_cnt

            speech_thr = max(noise_rms * self.speech_factor, self.absolute_floor)
            tail_thr = max(noise_rms * self.tail_factor, self.absolute_floor * 0.6)

            if not in_speech:
                if rms > speech_thr:
                    onset_run += 1
                    # 起始门限：需连续 onset_frames 帧超阈值才确认"开口"
                    if onset_run >= self.onset_frames:
                        in_speech = True
                        silence_run = 0
                        voiced_frames = onset_run
                        _emit(frame_idx, rms, "speech", True, cleaned_bytes)
                        yield cleaned_bytes
                    else:
                        _emit(frame_idx, rms, "listening", False, cleaned_bytes)
                else:
                    onset_run = 0
                    # 自适应噪声基线：未说话时缓慢跟踪背景，应对环境变化
                    noise_rms = 0.95 * noise_rms + 0.05 * rms
                    _emit(frame_idx, rms, "listening", False, cleaned_bytes)
                continue

            # 已进入语音段
            voiced_frames += 1
            _emit(frame_idx, rms, "speech", True, cleaned_bytes)
            yield cleaned_bytes
            silence_run = silence_run + 1 if rms < tail_thr else 0

            if voiced_frames >= min_voice_frames and silence_run >= tail_silence_frames:
                _emit(frame_idx, rms, "ended", False, cleaned_bytes)
                return
            if voiced_frames >= max_voice_frames:
                _emit(frame_idx, rms, "ended", False, cleaned_bytes)
                return


def _frame_mag(cleaned_bytes: bytes, n_fft: int):
    """对一帧清洁 PCM 求加汉宁窗的 rfft 幅度谱（噪声谱估计用）；失败返回 None。"""
    try:
        import numpy as np

        x = np.frombuffer(cleaned_bytes, dtype=np.int16).astype(np.float64)
        if x.size < n_fft:
            return None
        return np.abs(np.fft.rfft(x[:n_fft] * np.hanning(n_fft)))
    except Exception:
        return None


def _process_frame(
    samples: array.array,
    hpf_y: float,
    x_prev_dc: float,
    alpha: float,
) -> tuple[bytes, float, float, float]:
    """对一帧 int16 PCM 做 去直流 + 一阶高通；返回 (清洁 PCM, hpf 状态, 上一去直流采样, 帧 RMS)。"""
    n = len(samples)
    mean = sum(samples) / n
    cleaned = array.array("h", [0] * n)
    y = hpf_y
    x_prev = x_prev_dc
    energy_sum = 0.0
    for i, x in enumerate(samples):
        x_dc = x - mean
        y = alpha * (y + x_dc - x_prev)
        x_prev = x_dc
        v = int(y)
        if v > 32767:
            v = 32767
        elif v < -32768:
            v = -32768
        cleaned[i] = v
        energy_sum += v * v
    rms = math.sqrt(energy_sum / n)
    return cleaned.tobytes(), y, x_prev, rms
