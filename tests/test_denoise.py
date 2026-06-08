"""谱减法降噪 + AGC 单元测试。"""
from __future__ import annotations

import numpy as np

from voice.denoise import estimate_noise_mag, normalize_rms, spectral_subtraction

SR = 16000


def _tone(freq: float, dur: float = 1.0, amp: float = 4000.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def _noise(dur: float = 1.0, amp: float = 1500.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(int(sr * dur))).astype(np.float64)


def _to_pcm(x: np.ndarray) -> bytes:
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def _rms(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def test_estimate_noise_mag_shape():
    mag = estimate_noise_mag(_to_pcm(_noise(0.5)))
    assert mag is not None
    assert mag.shape[0] == 512 // 2 + 1  # rfft 单边长度


def test_estimate_noise_mag_none_for_short_input():
    assert estimate_noise_mag(_to_pcm(_noise(0.001))) is None


def test_spectral_subtraction_reduces_noise_only_energy():
    """对纯噪声做谱减（用其自身噪声谱）应显著降低能量。"""
    noise = _noise(1.0, amp=1500, seed=1)
    noise_pcm = _to_pcm(noise)
    noise_mag = estimate_noise_mag(_to_pcm(_noise(0.5, amp=1500, seed=2)))

    out = spectral_subtraction(noise_pcm, noise_mag)

    assert _rms(out) < _rms(noise_pcm) * 0.7, "纯噪声能量应明显下降"


def test_spectral_subtraction_preserves_tone():
    """语音（强正弦）+ 噪声，谱减后正弦主频能量应基本保留。"""
    tone = _tone(440, 1.0, amp=5000)
    noise = _noise(1.0, amp=1200, seed=3)
    noisy_pcm = _to_pcm(tone + noise)
    noise_mag = estimate_noise_mag(_to_pcm(_noise(0.5, amp=1200, seed=4)))

    out = spectral_subtraction(noisy_pcm, noise_mag)
    x = np.frombuffer(out, dtype=np.int16).astype(np.float64)
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, 1 / SR)
    peak_freq = freqs[int(np.argmax(spec))]

    assert abs(peak_freq - 440) < 10, f"主频应保留在 440Hz 附近，实际 {peak_freq:.0f}Hz"


def test_spectral_subtraction_noop_without_profile():
    pcm = _to_pcm(_tone(300))
    assert spectral_subtraction(pcm, None) == pcm


def test_normalize_rms_amplifies_quiet_speech():
    quiet = _to_pcm(_tone(300, amp=300))  # 很轻
    out = normalize_rms(quiet, target_rms=2500.0)
    assert _rms(out) > _rms(quiet)
    assert _rms(out) > 1500  # 被拉到目标附近


def test_normalize_rms_caps_gain_on_silence():
    """近静音不应被放大到爆音（受 max_gain 限制）。"""
    near_silence = _to_pcm(_noise(0.5, amp=5, seed=9))
    out = normalize_rms(near_silence, target_rms=2500.0, max_gain=8.0)
    # 最多放大 8 倍，不会变成满量程噪声
    assert _rms(out) <= _rms(near_silence) * 8.0 + 1
