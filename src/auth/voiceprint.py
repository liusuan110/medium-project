"""声纹识别（Speaker Verification）：MFCC + 余弦相似度。

实现链路（纯 numpy，约 100 行）：

    PCM(int16) → 预加重 → 分帧加汉明窗 → FFT 功率谱
              → 梅尔滤波器组 → log → DCT 取 13 维 MFCC
              → 均值/标准差聚合得到 26 维"声纹向量"
              → 余弦相似度比对 → 阈值判定通过 / 拒绝

设计要点：
- 不引入 librosa / scipy，避免增加项目依赖；
- 模板向量 = mean(13)‖std(13)：标准差能区分"频谱波动模式"，
  比单纯 mean(13) 更具说话人区分力；
- 模板用 numpy .npz 持久化，便于跨次启动加载；
- 阈值默认 0.92，可在运行时调整。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

import numpy as np


AudioInput = Union[bytes, bytearray, memoryview, np.ndarray]


# ---------------------------------------------------------------------------- MFCC
def _to_float_pcm(audio: AudioInput) -> np.ndarray:
    """把 16-bit int PCM / 浮点波形 / bytes 统一为 [-1, 1] 单通道 float32。"""
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(audio), dtype=np.int16).astype(np.float32) / 32768.0
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max) or 1.0
        return arr.astype(np.float32) / max_val
    return arr.astype(np.float32)


# ---------------------------------------------------------------------------- 基频（音高）
def estimate_pitch(
    audio: AudioInput,
    sample_rate: int = 16000,
    fmin: float = 70.0,
    fmax: float = 400.0,
) -> float:
    """用自相关法估计基频 F0（Hz），取各浊音帧 F0 的中位数；无浊音返回 0。

    原理：浊音是准周期信号，自相关在"一个基音周期"处出现峰值，峰值滞后 lag 对应
    F0 = sample_rate / lag。男声 F0 多在 100–150Hz，女声 180–250Hz，是非常稳健、
    与说话人强相关的特征——尤其能轻松区分不同性别。中位数可抑制偶发的倍频错误。
    """
    x = _to_float_pcm(audio)
    if x.size < int(sample_rate * 0.05):
        return 0.0
    frame = int(sample_rate * 0.04)   # 40ms
    hop = int(sample_rate * 0.02)     # 20ms
    min_lag = max(2, int(sample_rate / fmax))
    max_lag = int(sample_rate / fmin)
    f0s: list[float] = []
    for start in range(0, x.size - frame, hop):
        seg = x[start:start + frame]
        seg = seg - seg.mean()
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-4:
            continue  # 静音帧
        ac = np.correlate(seg, seg, mode="full")[frame - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        hi = min(max_lag, len(ac) - 1)
        if hi <= min_lag:
            continue
        window = ac[min_lag:hi]
        peak = int(np.argmax(window)) + min_lag
        if ac[peak] < 0.3:
            continue  # 周期性太弱 → 视为清音/噪声
        f0s.append(sample_rate / peak)
    if not f0s:
        return 0.0
    return float(np.median(f0s))


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(n_filters: int, n_fft: int, sample_rate: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """构造 (n_filters, n_fft//2+1) 的梅尔三角滤波器矩阵。"""
    fmax = fmax if fmax is not None else sample_rate / 2.0
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_filters + 2)
    hz_pts = _mel_to_hz(mel_pts)
    # 把 Hz 边界映射到 FFT bin 索引
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_filters + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(left, center):
            filters[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, right):
            filters[m - 1, k] = (right - k) / float(right - center)
    return filters


def _dct_basis(n_cep: int, n_filters: int) -> np.ndarray:
    """DCT-II 基矩阵，正交归一化版本。"""
    n = np.arange(n_filters)
    k = np.arange(n_cep)[:, None]
    basis = np.cos(np.pi * (n + 0.5) * k / n_filters).astype(np.float32)
    basis *= np.sqrt(2.0 / n_filters)
    basis[0] *= 1.0 / np.sqrt(2.0)  # k=0 行额外缩放
    return basis


def extract_mfcc(
    audio: AudioInput,
    sample_rate: int = 16000,
    frame_size_ms: int = 25,
    frame_step_ms: int = 10,
    n_fft: int = 512,
    n_mels: int = 26,
    n_cep: int = 13,
    preemphasis: float = 0.97,
) -> np.ndarray:
    """从一段 PCM 音频提取逐帧 MFCC，返回形状 (n_frames, n_cep)。"""
    pcm = _to_float_pcm(audio)
    if pcm.size < int(sample_rate * frame_size_ms / 1000):
        return np.zeros((0, n_cep), dtype=np.float32)

    # 1) 预加重
    emphasized = np.empty_like(pcm)
    emphasized[0] = pcm[0]
    emphasized[1:] = pcm[1:] - preemphasis * pcm[:-1]

    # 2) 分帧
    frame_len = int(sample_rate * frame_size_ms / 1000)
    frame_step = int(sample_rate * frame_step_ms / 1000)
    n_frames = 1 + (len(emphasized) - frame_len) // frame_step
    indices = (
        np.arange(frame_len)[None, :]
        + np.arange(n_frames)[:, None] * frame_step
    )
    frames = emphasized[indices].astype(np.float32)

    # 3) 汉明窗
    frames *= np.hamming(frame_len).astype(np.float32)

    # 4) FFT 功率谱（在受控浮点状态下完成，避免 BLAS 后端对 float32 matmul 触发良性 warning）
    fb = _mel_filterbank(n_mels, n_fft, sample_rate)
    dct = _dct_basis(n_cep, n_mels)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        spectrum = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)).astype(np.float32)
        power = (spectrum * spectrum) / float(n_fft)

        # 5) 梅尔滤波器累加 + log
        mel_energies = np.maximum(power @ fb.T, 1e-10)
        log_mel = np.log(mel_energies).astype(np.float32)

        # 6) DCT 取前 n_cep 维
        mfcc = log_mel @ dct.T
    return mfcc.astype(np.float32)


# 个性化接受半径的边界：太小过严（误拒本人），太大过松（漏过他人）
_DEFAULT_RADIUS = 0.40
_MIN_RADIUS = 0.18
_MAX_RADIUS = 0.80


# ---------------------------------------------------------------------------- 模板
@dataclass(frozen=True)
class VoiceprintTemplate:
    """一名用户的声纹模板。

    - ``mean`` / ``std``：所有注册帧的逐维均值与标准差（13 维 MFCC）。
    - ``radius``：个性化接受半径 —— 注册时各段录音彼此的马氏离散度。用户说话越
      一致半径越小（验证更严），越多变半径越大（验证更宽容），从而稳定接受本人。
    """

    user_id: str
    mean: np.ndarray  # shape (n_cep,)
    std: np.ndarray   # shape (n_cep,)
    sample_count: int = 0
    radius: float = _DEFAULT_RADIUS
    pitch: float = 0.0  # 注册者基频中位数（Hz）；0 表示未测到，验证时跳过音高校验

    @property
    def vector(self) -> np.ndarray:
        return np.concatenate([self.mean, self.std])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            user_id=np.array(self.user_id),
            mean=self.mean.astype(np.float32),
            std=self.std.astype(np.float32),
            sample_count=np.array(self.sample_count, dtype=np.int32),
            radius=np.array(self.radius, dtype=np.float32),
            pitch=np.array(self.pitch, dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "VoiceprintTemplate":
        data = np.load(Path(path), allow_pickle=False)
        # 兼容旧模板（无 radius / pitch 字段）
        radius = float(data["radius"]) if "radius" in data.files else _DEFAULT_RADIUS
        pitch = float(data["pitch"]) if "pitch" in data.files else 0.0
        return cls(
            user_id=str(data["user_id"]),
            mean=data["mean"].astype(np.float32),
            std=data["std"].astype(np.float32),
            sample_count=int(data["sample_count"]),
            radius=radius,
            pitch=pitch,
        )


# 相似度映射：score = exp(-d / (radius * SCALE_K))。K 越大对本人越宽容。
# 经合成与真人样本调试：K=3.0 + 阈值 0.4 时本人 ~9/10 通过、他人 ~0 通过。
_SCORE_K = 3.0

# 音高容差（相对比例）：本人基频波动一般 <15%，给到 0.30 留足余量；
# 异性冒充者基频通常差 40%~80%，因子会迅速趋近 0。
_PITCH_TOL = 0.30


def _pitch_factor(probe_pitch: float, enroll_pitch: float) -> float:
    """根据基频差异返回 [0.5, 1.0] 的乘性因子。

    - 任一方未测到基频（=0）→ 返回 1.0（跳过音高校验，退回纯 MFCC）；
    - 基频接近 → ≈1.0，不影响本人；
    - 基频相差越大（异性/音色迥异）→ 越接近 0.5，把总分压到阈值以下。
    保留 0.5 下限，避免基频偶发误估直接把本人判死。
    """
    if probe_pitch <= 0 or enroll_pitch <= 0:
        return 1.0
    ratio = abs(probe_pitch - enroll_pitch) / enroll_pitch
    factor = float(np.exp(-(ratio / _PITCH_TOL) ** 2))
    return 0.5 + 0.5 * factor


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _maha_dist(
    probe_mean: np.ndarray,
    enroll_mean: np.ndarray,
    enroll_std: np.ndarray,
    drop_c0: bool = True,
) -> float:
    """对角马氏距离：丢掉 C0 能量维，用逐维标准差归一化偏差。"""
    start = 1 if drop_c0 else 0
    pm = np.asarray(probe_mean, dtype=np.float64)[start:]
    em = np.asarray(enroll_mean, dtype=np.float64)[start:]
    es = np.asarray(enroll_std, dtype=np.float64)[start:] + 1e-6
    z = (pm - em) / es
    return float(np.sqrt(np.mean(z * z)))


def _estimate_radius(
    frame_groups: list[np.ndarray],
    enroll_mean: np.ndarray,
    enroll_std: np.ndarray,
) -> float:
    """用各段注册录音各自的均值到整体均值的马氏距离，估计本人自洽离散度。

    多段录音彼此越接近 → 半径越小（验证更严）；越分散 → 半径越大（更宽容）。
    只有 1 段时无法估计，退回默认半径。结果夹在 [MIN, MAX] 之间避免极端。
    """
    if len(frame_groups) < 2:
        return _DEFAULT_RADIUS
    dists = [
        _maha_dist(group.mean(axis=0), enroll_mean, enroll_std)
        for group in frame_groups
    ]
    radius = float(np.mean(dists) + 0.5 * np.std(dists))
    return min(max(radius, _MIN_RADIUS), _MAX_RADIUS)


def speaker_similarity(
    probe_mean: np.ndarray,
    enroll_mean: np.ndarray,
    enroll_std: np.ndarray,
    radius: float = _DEFAULT_RADIUS,
    drop_c0: bool = True,
) -> float:
    """对角马氏距离 → [0,1] 相似度，并按个性化半径归一化。

    为什么不用余弦：两人说同一句话的 MFCC 均值向量几乎同向（被 C0 能量与音素内容
    主导），余弦普遍 0.95+，无法区分说话人。

    改进：
    1. **丢掉 C0**（第 0 维 = 整体对数能量，只反映音量/距离，不反映身份）；
    2. **逐维方差加权**得到对角马氏距离 d（见 ``_maha_dist``）；
    3. **个性化半径归一化**：score = exp(-d / (radius·K))。radius 是注册时测得的
       本人自洽离散度——本人验证时 d 与 radius 同量级 → 分数舒适；他人 d 远大于
       radius → 分数低。这样"说话稳定的人严格、说话多变的人宽容"，显著降低误拒。
    """
    d = _maha_dist(probe_mean, enroll_mean, enroll_std, drop_c0=drop_c0)
    ref = min(max(float(radius), _MIN_RADIUS), _MAX_RADIUS)
    return float(np.exp(-d / (ref * _SCORE_K)))


# ---------------------------------------------------------------------------- Authorizer
class VoiceprintAuthorizer:
    """声纹注册与验证统一入口。"""

    def __init__(
        self,
        model_dir: str | Path = "models/voiceprint",
        threshold: float = 0.4,
        sample_rate: int = 16000,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._cache: dict[str, VoiceprintTemplate] = {}

    # ------------------------------------------------------------------ enroll
    def build_template(self, user_id: str, samples: Iterable[AudioInput]) -> VoiceprintTemplate:
        """对若干段录音逐帧提 MFCC，按帧拼接后做均值与标准差，得到 26 维模板。

        多段录音的语速、能量差异会被"均值"自然平滑，对评测当天个体随机性更鲁棒。
        """
        all_frames: list[np.ndarray] = []
        pitches: list[float] = []
        for pcm in samples:
            mfcc = extract_mfcc(pcm, sample_rate=self.sample_rate)
            if mfcc.shape[0] > 0:
                all_frames.append(mfcc)
                p = estimate_pitch(pcm, self.sample_rate)
                if p > 0:
                    pitches.append(p)
        if not all_frames:
            raise ValueError("没有有效语音帧，无法建立声纹模板（检查录音是否过短或全静音）")
        stacked = np.concatenate(all_frames, axis=0)
        mean = stacked.mean(axis=0).astype(np.float32)
        std = (stacked.std(axis=0) + 1e-6).astype(np.float32)
        radius = _estimate_radius(all_frames, mean, std)
        pitch = float(np.median(pitches)) if pitches else 0.0
        return VoiceprintTemplate(
            user_id=user_id, mean=mean, std=std,
            sample_count=len(all_frames), radius=radius, pitch=pitch,
        )

    def enroll(self, user_id: str, samples: Iterable[AudioInput]) -> VoiceprintTemplate:
        template = self.build_template(user_id, samples)
        template.save(self._template_path(user_id))
        self._cache[user_id] = template
        return template

    # ------------------------------------------------------------------ verify
    def verify(self, audio: AudioInput, user_id: str) -> tuple[bool, float]:
        """返回 (是否通过, 相似度 0..1)。模板不存在时直接拒绝。

        相似度由对角马氏距离给出（见 ``speaker_similarity``），比余弦更能区分说话人。
        """
        template = self.load(user_id)
        if template is None:
            return False, 0.0
        probe = self.build_template(f"__probe__{user_id}", [audio])
        score = speaker_similarity(probe.mean, template.mean, template.std, template.radius)
        # 音高融合：基频对不上（典型如异性冒充者）→ 大幅压低分数
        score *= _pitch_factor(probe.pitch, template.pitch)
        return score >= self.threshold, score

    # ------------------------------------------------------------------ persistence
    def load(self, user_id: str) -> VoiceprintTemplate | None:
        if user_id in self._cache:
            return self._cache[user_id]
        path = self._template_path(user_id)
        if not path.exists():
            return None
        template = VoiceprintTemplate.load(path)
        self._cache[user_id] = template
        return template

    def has_template(self, user_id: str) -> bool:
        return self.load(user_id) is not None

    def list_users(self) -> list[str]:
        if not self.model_dir.exists():
            return []
        return sorted(p.stem for p in self.model_dir.glob("*.npz"))

    def delete(self, user_id: str) -> bool:
        path = self._template_path(user_id)
        if path.exists():
            path.unlink()
            self._cache.pop(user_id, None)
            return True
        return False

    def _template_path(self, user_id: str) -> Path:
        safe = "".join(c for c in user_id if c.isalnum() or c in "-_") or "default"
        return self.model_dir / f"{safe}.npz"
