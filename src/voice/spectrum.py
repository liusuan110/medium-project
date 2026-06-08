"""实时频谱分析：对一帧 PCM 做 FFT，按对数频带分箱并归一化到 [0, 1]。

设计：
- 加汉宁窗削弱频谱泄漏；
- ``np.fft.rfft`` 得到单边幅度谱；
- 频带边界按 *对数* 间隔划分（人耳与语音能量都偏低频，对数分箱视觉更自然）；
- 每个频带取其覆盖 FFT bin 的均值幅度，归一化为满量程比例后转 dB；
- dB 线性映射到 [0, 1]，供 UI 画频谱条。

把它独立成纯函数，便于单元测试（喂正弦波，断言对应频带能量最高）。
"""
from __future__ import annotations

import numpy as np


def compute_spectrum_bands(
    pcm: bytes,
    sample_rate: int = 16000,
    n_bands: int = 28,
    fmin: float = 80.0,
    fmax: float = 8000.0,
    db_floor: float = -55.0,
    db_ceil: float = -5.0,
) -> list[float]:
    """把一帧 int16 PCM 转换为 ``n_bands`` 个 [0, 1] 的频带强度。

    返回长度恒为 ``n_bands``；输入为空或过短时返回全 0，保证 UI 拿到稳定长度。
    """
    if not pcm:
        return [0.0] * n_bands
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    n = samples.size
    if n < 8:
        return [0.0] * n_bands

    # 加窗 + FFT
    windowed = samples * np.hanning(n)
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # 满量程参考：N/2（rfft 单边）× int16 满幅 32768
    norm = (n / 2.0) * 32768.0
    fmax = min(fmax, sample_rate / 2.0)
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bands + 1)

    bands: list[float] = []
    for i in range(n_bands):
        lo, hi = edges[i], edges[i + 1]
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            mag = float(spectrum[mask].mean()) / norm
        else:
            mag = 0.0
        if mag <= 1e-9:
            bands.append(0.0)
            continue
        db = 20.0 * np.log10(mag)
        val = (db - db_floor) / (db_ceil - db_floor)
        bands.append(max(0.0, min(1.0, val)))
    return bands
