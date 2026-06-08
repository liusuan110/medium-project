"""d-vector 声纹（Resemblyzer 后端）单元测试。

用 monkeypatch 把编码器替换为可控的假嵌入，避免在测试里加载 torch / 真模型
（慢且重）。验证：enroll 取平均、verify 余弦+阈值、持久化、工厂回退。
"""
from __future__ import annotations

import numpy as np
import pytest

from auth import embedding_voiceprint as ev
from auth.embedding_voiceprint import EmbeddingTemplate, ResemblyzerAuthorizer


def _pcm(seconds: float = 1.0, sr: int = 16000) -> bytes:
    return np.zeros(int(sr * seconds), dtype=np.int16).tobytes()


@pytest.fixture
def fake_encoder(monkeypatch):
    """把 _embed 直接替换为"按调用序返回预设向量"，绕开 torch/preprocess。"""
    vectors: list[np.ndarray] = []

    def fake_embed(self, audio):
        return vectors.pop(0) if vectors else None

    monkeypatch.setattr(ResemblyzerAuthorizer, "_embed", fake_embed, raising=True)
    return vectors


def test_enroll_averages_and_normalizes(tmp_path, fake_encoder):
    auth = ResemblyzerAuthorizer(model_dir=tmp_path, threshold=0.75, warmup=False)
    # 三个相近向量 → 平均后仍指向同方向
    fake_encoder.extend([
        np.array([1.0, 0.0, 0.0]),
        np.array([0.9, 0.1, 0.0]),
        np.array([0.95, 0.05, 0.0]),
    ])
    t = auth.enroll("u", [_pcm(), _pcm(), _pcm()])

    assert t.sample_count == 3
    assert abs(float(np.linalg.norm(t.embedding)) - 1.0) < 1e-6  # L2 归一化


def test_verify_same_direction_passes(tmp_path, fake_encoder):
    auth = ResemblyzerAuthorizer(model_dir=tmp_path, threshold=0.75, warmup=False)
    fake_encoder.append(np.array([1.0, 0.0, 0.0]))   # enroll
    auth.enroll("u", [_pcm()])
    fake_encoder.append(np.array([0.96, 0.28, 0.0]))  # verify：与注册方向接近（cos≈0.96）
    ok, score = auth.verify(_pcm(), "u")

    assert ok is True
    assert score > 0.9


def test_verify_different_direction_rejected(tmp_path, fake_encoder):
    auth = ResemblyzerAuthorizer(model_dir=tmp_path, threshold=0.75, warmup=False)
    fake_encoder.append(np.array([1.0, 0.0, 0.0]))   # enroll
    auth.enroll("u", [_pcm()])
    fake_encoder.append(np.array([0.0, 1.0, 0.0]))   # verify：正交（cos=0）
    ok, score = auth.verify(_pcm(), "u")

    assert ok is False
    assert score < 0.1


def test_verify_missing_template(tmp_path, fake_encoder):
    auth = ResemblyzerAuthorizer(model_dir=tmp_path, threshold=0.75, warmup=False)
    ok, score = auth.verify(_pcm(), "nobody")
    assert ok is False and score == 0.0


def test_template_round_trip(tmp_path):
    emb = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    t = EmbeddingTemplate("u", emb, sample_count=4)
    t.save(tmp_path / "u.npz")

    loaded = EmbeddingTemplate.load(tmp_path / "u.npz")
    assert loaded.user_id == "u"
    assert loaded.sample_count == 4
    np.testing.assert_allclose(loaded.embedding, emb, atol=1e-6)


def test_list_and_delete(tmp_path, fake_encoder):
    auth = ResemblyzerAuthorizer(model_dir=tmp_path, threshold=0.75, warmup=False)
    fake_encoder.extend([np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])])
    auth.enroll("a", [_pcm()])
    auth.enroll("b", [_pcm()])

    assert sorted(auth.list_users()) == ["a", "b"]
    assert auth.delete("a") is True
    assert auth.list_users() == ["b"]


def test_factory_falls_back_to_mfcc_when_embedding_unavailable(monkeypatch):
    """强制 embedding 后端但 resemblyzer 不可导入 → 回退 MFCC。"""
    import builtins

    from auth.factory import create_voiceprint_authorizer
    from config.runtime import RuntimeSettings

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "resemblyzer":
            raise ImportError("simulated missing resemblyzer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    settings = RuntimeSettings(voiceprint_backend="embedding")
    authorizer, name = create_voiceprint_authorizer(settings)

    assert name == "mfcc"
    assert authorizer.__class__.__name__ == "VoiceprintAuthorizer"


def test_factory_uses_mfcc_when_forced(monkeypatch):
    from auth.factory import create_voiceprint_authorizer
    from config.runtime import RuntimeSettings

    authorizer, name = create_voiceprint_authorizer(RuntimeSettings(voiceprint_backend="mfcc"))
    assert name == "mfcc"
