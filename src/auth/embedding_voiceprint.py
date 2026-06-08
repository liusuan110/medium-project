"""基于深度学习声纹嵌入（Resemblyzer d-vector）的说话人验证。

相比 MFCC 帧均值，预训练 d-vector 把任意一段语音映射到 256 维、与说话人强相关、
与文本无关的嵌入向量；同一人不同话语的嵌入仍然接近，不同人则明显拉开。比对用
余弦相似度（嵌入已 L2 归一化，点积即余弦）。

课程扩展题明确允许"结合 AI 简单模型"，本模块即用此思路。模型权重随 resemblyzer
包内置，离线可用。若环境未安装 resemblyzer，工厂函数会自动回退到 MFCC 方案。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

import numpy as np

AudioInput = Union[bytes, bytearray, memoryview, np.ndarray]

# VoiceEncoder 加载较慢（含 torch 导入，约 10s+），全进程单例 + 懒加载。
_encoder = None
_encoder_lock = threading.Lock()


def _get_encoder():
    global _encoder
    if _encoder is None:
        with _encoder_lock:
            if _encoder is None:
                from resemblyzer import VoiceEncoder

                _encoder = VoiceEncoder(device="cpu", verbose=False)
    return _encoder


def warmup_encoder() -> None:
    """后台预热：提前把模型加载好，避免首次注册/验证卡顿。失败静默。"""
    try:
        _get_encoder()
    except Exception:
        pass


def _to_float_wav(audio: AudioInput) -> np.ndarray:
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(audio), dtype=np.int16).astype(np.float32) / 32768.0
    arr = np.asarray(audio)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / 32768.0
    return arr.astype(np.float32)


# ---------------------------------------------------------------------------- 模板
@dataclass
class EmbeddingTemplate:
    user_id: str
    embedding: np.ndarray  # 256 维，L2 归一化
    sample_count: int = 0
    # 与 MFCC 模板字段对齐，便于 UI 复用（无意义但避免 AttributeError）
    radius: float = 0.0
    pitch: float = 0.0

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            user_id=np.array(self.user_id),
            embedding=self.embedding.astype(np.float32),
            sample_count=np.array(self.sample_count, dtype=np.int32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingTemplate":
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            user_id=str(data["user_id"]),
            embedding=data["embedding"].astype(np.float32),
            sample_count=int(data["sample_count"]),
        )


def _normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-9 else vec


# ---------------------------------------------------------------------------- Authorizer
class ResemblyzerAuthorizer:
    """与 VoiceprintAuthorizer 接口一致的 d-vector 声纹验证器。"""

    name = "resemblyzer"

    def __init__(
        self,
        model_dir: str | Path = "models/voiceprint_emb",
        threshold: float = 0.75,
        sample_rate: int = 16000,
        warmup: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._cache: dict[str, EmbeddingTemplate] = {}
        if warmup:
            threading.Thread(target=warmup_encoder, name="VoiceEncoderWarmup", daemon=True).start()

    # ------------------------------------------------------------------ embed
    def _embed(self, audio: AudioInput) -> np.ndarray | None:
        from resemblyzer import preprocess_wav

        wav = _to_float_wav(audio)
        if wav.size < int(self.sample_rate * 0.2):  # 太短
            return None
        try:
            processed = preprocess_wav(wav, source_sr=self.sample_rate)
            if processed.size == 0:
                return None
            return _normalize(_get_encoder().embed_utterance(processed))
        except Exception:
            return None

    # ------------------------------------------------------------------ enroll
    def build_template(self, user_id: str, samples: Iterable[AudioInput]) -> EmbeddingTemplate:
        embs = [e for e in (self._embed(s) for s in samples) if e is not None]
        if not embs:
            raise ValueError("没有可用的语音嵌入（录音过短或全静音），无法建立声纹模板")
        mean = _normalize(np.mean(embs, axis=0))
        return EmbeddingTemplate(user_id=user_id, embedding=mean, sample_count=len(embs))

    def enroll(self, user_id: str, samples: Iterable[AudioInput]) -> EmbeddingTemplate:
        template = self.build_template(user_id, samples)
        template.save(self._template_path(user_id))
        self._cache[user_id] = template
        return template

    # ------------------------------------------------------------------ verify
    def verify(self, audio: AudioInput, user_id: str) -> tuple[bool, float]:
        template = self.load(user_id)
        if template is None:
            return False, 0.0
        probe = self._embed(audio)
        if probe is None:
            return False, 0.0
        score = float(np.dot(probe, template.embedding))  # 余弦相似度
        return score >= self.threshold, score

    # ------------------------------------------------------------------ persistence
    def load(self, user_id: str) -> EmbeddingTemplate | None:
        if user_id in self._cache:
            return self._cache[user_id]
        path = self._template_path(user_id)
        if not path.exists():
            return None
        template = EmbeddingTemplate.load(path)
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
