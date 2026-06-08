"""单通道环境降噪：谱减法（spectral subtraction）+ 自动增益（AGC）。

谱减法原理：假设噪声是准稳态的，先在"无语音"时段估计噪声的幅度谱 N(f)，再对含噪
语音的每帧幅度谱 |Y(f)| 减去 α·N(f)，保留相位，反变换回时域：

    |X̂(f)| = max( |Y(f)| − α·N(f),  β·|Y(f)| )

- α（over_sub）：过减因子，>1 减得更狠；
- β（floor_gain）：谱底，避免减过头产生"音乐噪声"，给每个频点保留一点能量。

对风扇、空调、电流嗡声等稳态噪声效果明显。纯 numpy 实现，便于单元测试。
"""
from __future__ import annotations

import numpy as np

_N_FFT = 512
_HOP = 256


def estimate_noise_mag(pcm_int16: bytes, n_fft: int = _N_FFT, hop: int = _HOP) -> np.ndarray | None:
    """从一段（应为无语音的）PCM 估计平均幅度谱，作为噪声基准。"""
    x = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float64)
    if x.size < n_fft:
        return None
    window = np.hanning(n_fft)
    mags = []
    for start in range(0, x.size - n_fft + 1, hop):
        frame = x[start:start + n_fft] * window
        mags.append(np.abs(np.fft.rfft(frame)))
    if not mags:
        return None
    return np.mean(mags, axis=0)


def spectral_subtraction(
    pcm_int16: bytes,
    noise_mag: np.ndarray | None,
    n_fft: int = _N_FFT,
    hop: int = _HOP,
    over_sub: float = 1.5,
    floor_gain: float = 0.12,
) -> bytes:
    """对含噪 PCM 做谱减法降噪；噪声谱缺失或音频过短时原样返回。"""
    if noise_mag is None:
        return pcm_int16
    x = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float64)
    if x.size < n_fft:
        return pcm_int16

    window = np.hanning(n_fft)
    out = np.zeros(x.size, dtype=np.float64)
    wsum = np.zeros(x.size, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for start in range(0, x.size - n_fft + 1, hop):
            frame = x[start:start + n_fft] * window
            spec = np.fft.rfft(frame)
            mag = np.abs(spec)
            phase = np.angle(spec)
            clean_mag = mag - over_sub * noise_mag
            clean_mag = np.maximum(clean_mag, floor_gain * mag)  # 谱底，抑制音乐噪声
            rec = np.fft.irfft(clean_mag * np.exp(1j * phase), n=n_fft) * window
            out[start:start + n_fft] += rec
            wsum[start:start + n_fft] += window ** 2
    wsum[wsum < 1e-8] = 1e-8
    out = out / wsum
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def normalize_rms(pcm_int16: bytes, target_rms: float = 2500.0, max_gain: float = 8.0) -> bytes:
    """自动增益：把整段语音的 RMS 拉到目标值，让识别引擎拿到稳定电平。

    限制最大增益，避免把纯噪声放得很大。
    """
    x = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float64)
    if x.size == 0:
        return pcm_int16
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1.0:
        return pcm_int16
    gain = min(max_gain, target_rms / rms)
    y = np.clip(x * gain, -32768, 32767).astype(np.int16)
    return y.tobytes()
