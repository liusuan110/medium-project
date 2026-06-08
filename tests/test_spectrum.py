"""频谱分析单元测试：验证 FFT 分箱、频率排序、归一化范围。"""
from __future__ import annotations

import math

import numpy as np

from voice.spectrum import compute_spectrum_bands


SAMPLE_RATE = 16000
N_BANDS = 28


def _sine_pcm(freq: float, amplitude: int = 8000, n: int = 512, sample_rate: int = SAMPLE_RATE) -> bytes:
    """生成单频正弦波的 int16 PCM。"""
    t = np.arange(n) / sample_rate
    wave = (amplitude * np.sin(2 * math.pi * freq * t)).astype(np.int16)
    return wave.tobytes()


def test_output_length_and_range():
    """输出长度恒为 n_bands，且每个值都在 [0, 1]。"""
    bands = compute_spectrum_bands(_sine_pcm(1000), n_bands=N_BANDS)

    assert len(bands) == N_BANDS
    assert all(0.0 <= b <= 1.0 for b in bands)


def test_silence_returns_all_zero():
    """全静音 PCM → 所有频带为 0。"""
    silence = (np.zeros(512, dtype=np.int16)).tobytes()

    bands = compute_spectrum_bands(silence, n_bands=N_BANDS)

    assert all(b == 0.0 for b in bands)


def test_empty_pcm_returns_zeros():
    bands = compute_spectrum_bands(b"", n_bands=N_BANDS)

    assert bands == [0.0] * N_BANDS


def test_low_tone_peaks_at_lower_band_than_high_tone():
    """低频正弦的峰值频带索引应小于高频正弦的峰值频带索引。"""
    low = compute_spectrum_bands(_sine_pcm(300), n_bands=N_BANDS)
    high = compute_spectrum_bands(_sine_pcm(4000), n_bands=N_BANDS)

    low_peak = low.index(max(low))
    high_peak = high.index(max(high))

    assert low_peak < high_peak, f"低频峰值带 {low_peak} 应在高频峰值带 {high_peak} 之前"


def test_tone_produces_nonzero_response():
    """足够响的正弦波应至少有一个频带明显非零。"""
    bands = compute_spectrum_bands(_sine_pcm(1000, amplitude=12000), n_bands=N_BANDS)

    assert max(bands) > 0.2


def test_louder_tone_gives_higher_peak():
    """同频率下，更大振幅 → 峰值频带更高（dB 单调）。"""
    quiet = compute_spectrum_bands(_sine_pcm(1000, amplitude=2000), n_bands=N_BANDS)
    loud = compute_spectrum_bands(_sine_pcm(1000, amplitude=16000), n_bands=N_BANDS)

    assert max(loud) >= max(quiet)
