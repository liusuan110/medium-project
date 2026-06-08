from __future__ import annotations

import numpy as np
import pytest

from auth.voiceprint import (
    VoiceprintAuthorizer,
    VoiceprintTemplate,
    estimate_pitch,
    extract_mfcc,
    speaker_similarity,
)
from auth.voiceprint import _pitch_factor


def _harmonic_voice(f0: float, formants=(700, 1200, 2600), dur: float = 1.2,
                    sr: int = 16000, seed: int = 0, noise: float = 0.01) -> bytes:
    """谐波激励（基频 f0 + 谐波）× 共振峰包络，模拟有明确基频的人声。"""
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    t = np.arange(n) / sr
    x = np.zeros(n, dtype=np.float32)
    for k in range(1, 25):
        fk = f0 * k
        if fk > sr / 2:
            break
        w = sum(np.exp(-((fk - fc) / 120.0) ** 2) for fc in formants) + 0.05
        x += (w * np.sin(2 * np.pi * fk * t)).astype(np.float32)
    x /= np.max(np.abs(x)) + 1e-9
    x += noise * rng.standard_normal(n).astype(np.float32)
    return np.clip(x * 20000, -32768, 32767).astype(np.int16).tobytes()


SAMPLE_RATE = 16000


def _synth_voice(
    duration_s: float = 1.5,
    formants: tuple[float, ...] = (300.0, 600.0, 900.0),
    noise: float = 0.02,
    seed: int = 0,
) -> bytes:
    """生成一段固定形频结构的伪语音 PCM（16-bit int LE）。"""
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * duration_s)
    t = np.arange(n) / SAMPLE_RATE
    signal = np.zeros(n, dtype=np.float32)
    amp = 0.3 / max(1, len(formants))
    for f in formants:
        signal += amp * np.sin(2 * np.pi * f * t).astype(np.float32)
    signal += noise * rng.standard_normal(n).astype(np.float32)
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


# ---------------------------------------------------------------------------- MFCC
def test_extract_mfcc_returns_expected_shape():
    pcm = _synth_voice(duration_s=1.0)
    mfcc = extract_mfcc(pcm, sample_rate=SAMPLE_RATE)

    assert mfcc.shape[1] == 13
    assert mfcc.shape[0] > 50  # 1 秒应该产生约 100 帧（25/10 ms 帧）


def test_extract_mfcc_returns_empty_for_too_short_audio():
    short = (np.zeros(64, dtype=np.int16)).tobytes()  # <25ms

    mfcc = extract_mfcc(short, sample_rate=SAMPLE_RATE)

    assert mfcc.shape == (0, 13)


def test_extract_mfcc_accepts_float_ndarray():
    pcm_bytes = _synth_voice(duration_s=0.5)
    pcm_int = np.frombuffer(pcm_bytes, dtype=np.int16)
    pcm_float = pcm_int.astype(np.float32) / 32768.0

    mfcc_bytes = extract_mfcc(pcm_bytes)
    mfcc_float = extract_mfcc(pcm_float)

    np.testing.assert_allclose(mfcc_bytes, mfcc_float, atol=1e-3)


# ---------------------------------------------------------------------------- 模板持久化
def test_template_save_load_round_trip(tmp_path):
    pcm = _synth_voice(seed=1)
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)

    template = auth.enroll("alice", [pcm])

    loaded = VoiceprintTemplate.load(tmp_path / "alice.npz")
    assert loaded.user_id == "alice"
    np.testing.assert_array_equal(loaded.mean, template.mean)
    np.testing.assert_array_equal(loaded.std, template.std)
    assert loaded.sample_count == template.sample_count


def test_authorizer_lists_and_deletes_users(tmp_path):
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)
    auth.enroll("alice", [_synth_voice(seed=1)])
    auth.enroll("bob", [_synth_voice(seed=2)])

    assert sorted(auth.list_users()) == ["alice", "bob"]
    assert auth.delete("alice") is True
    assert auth.list_users() == ["bob"]
    assert auth.delete("alice") is False


def test_authorizer_returns_false_when_template_missing(tmp_path):
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)

    ok, score = auth.verify(_synth_voice(), "nobody")

    assert ok is False
    assert score == 0.0


# ---------------------------------------------------------------------------- 校验区分度
def test_same_speaker_scores_higher_than_different_speaker(tmp_path):
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)
    # 3 段同形频"自己"样本
    self_samples = [
        _synth_voice(seed=11, formants=(300, 600, 900)),
        _synth_voice(seed=12, formants=(300, 600, 900)),
        _synth_voice(seed=13, formants=(300, 600, 900)),
    ]
    auth.enroll("self", self_samples)

    self_probe = _synth_voice(seed=99, formants=(300, 600, 900))
    other_probe = _synth_voice(seed=99, formants=(2500, 3500, 4500))

    ok_self, score_self = auth.verify(self_probe, "self")
    ok_other, score_other = auth.verify(other_probe, "self")

    # 区分度：本人得分应明显高于他人
    assert score_self > score_other + 0.05
    # 本人应通过（用宽松阈值 0.5）
    assert ok_self is True
    # 异频在 0.5 阈值下可能勉强通过，但相对差距才是核心指标
    # 用更严格阈值复测：本人通过、异频拒绝
    auth_strict = VoiceprintAuthorizer(model_dir=tmp_path, threshold=(score_self + score_other) / 2)
    assert auth_strict.verify(self_probe, "self")[0] is True
    assert auth_strict.verify(other_probe, "self")[0] is False


def test_threshold_strictness_controls_acceptance(tmp_path):
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.99)
    auth.enroll("self", [_synth_voice(seed=1)])

    # 即使是本人不同段的样本，0.99 阈值通常都会被拒绝
    ok, score = auth.verify(_synth_voice(seed=2), "self")
    assert 0.0 <= score <= 1.0
    if score < 0.99:
        assert ok is False


def test_enroll_requires_non_empty_audio(tmp_path):
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)
    empty = (np.zeros(64, dtype=np.int16)).tobytes()  # 太短，无法提取一帧

    with pytest.raises(ValueError):
        auth.enroll("ghost", [empty])


# ---------------------------------------------------------------------------- 马氏距离评分
def test_speaker_similarity_identical_is_one():
    """探测均值与注册均值完全一致 → 相似度 ≈ 1。"""
    mean = np.array([5.0, 1.0, -2.0, 0.5] + [0.0] * 9, dtype=np.float32)
    std = np.ones(13, dtype=np.float32)

    score = speaker_similarity(mean, mean, std)

    assert score > 0.99


def test_speaker_similarity_drops_c0_energy():
    """仅 C0（能量维）不同不应显著拉低相似度——身份与音量无关。"""
    enroll_mean = np.array([5.0] + [1.0] * 12, dtype=np.float32)
    std = np.ones(13, dtype=np.float32)
    # 只把 C0 改大（相当于音量变了），其余维度不变
    probe_mean = enroll_mean.copy()
    probe_mean[0] += 8.0

    score = speaker_similarity(probe_mean, enroll_mean, std)

    assert score > 0.99, f"仅能量不同不该影响身份判定，score={score}"


def test_speaker_similarity_large_deviation_low_score():
    """非 C0 维出现数倍标准差的系统性偏移 → 相似度显著下降。"""
    enroll_mean = np.zeros(13, dtype=np.float32)
    std = np.ones(13, dtype=np.float32)
    probe_mean = enroll_mean.copy()
    probe_mean[1:] += 5.0  # 每个非能量维偏移 5 个标准差（明显的他人）

    score = speaker_similarity(probe_mean, enroll_mean, std)

    assert score < 0.1, f"明显不同的说话人应得到低分，score={score}"


def test_radius_makes_inconsistent_speaker_more_lenient():
    """半径越大（用户越多变）→ 同样的偏差得到更高分数（更宽容）。"""
    enroll_mean = np.zeros(13, dtype=np.float32)
    std = np.ones(13, dtype=np.float32)
    probe_mean = enroll_mean.copy()
    probe_mean[1:] += 0.5

    strict = speaker_similarity(probe_mean, enroll_mean, std, radius=0.2)
    lenient = speaker_similarity(probe_mean, enroll_mean, std, radius=0.6)

    assert lenient > strict, "半径大应更宽容（得分更高）"


def test_enroll_computes_personalized_radius(tmp_path):
    """注册多段一致录音 → 半径落在合理边界内并被持久化。"""
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.4)
    template = auth.enroll(
        "u", [_synth_voice(seed=i, formants=(300, 600, 900)) for i in range(3)]
    )

    assert 0.18 <= template.radius <= 0.80
    # round-trip 保留半径
    loaded = VoiceprintTemplate.load(tmp_path / "u.npz")
    assert abs(loaded.radius - template.radius) < 1e-5


# ---------------------------------------------------------------------------- 音高（基频）融合
def test_estimate_pitch_matches_synthesized_f0():
    """对合成谐波信号，估计基频应接近真实 F0。"""
    assert abs(estimate_pitch(_harmonic_voice(120), SAMPLE_RATE) - 120) < 12
    assert abs(estimate_pitch(_harmonic_voice(210), SAMPLE_RATE) - 210) < 15


def test_estimate_pitch_silence_returns_zero():
    silence = np.zeros(SAMPLE_RATE, dtype=np.int16).tobytes()
    assert estimate_pitch(silence, SAMPLE_RATE) == 0.0


def test_pitch_factor_close_is_high_far_is_low():
    assert _pitch_factor(120, 120) > 0.99          # 完全一致
    assert _pitch_factor(126, 120) > 0.9           # 5% 内几乎不影响
    assert _pitch_factor(210, 120) < 0.6           # 异性（差 75%）大幅压低


def test_pitch_factor_neutral_when_missing():
    """任一方无基频 → 因子 1.0（退回纯 MFCC，不误伤）。"""
    assert _pitch_factor(0.0, 120) == 1.0
    assert _pitch_factor(120, 0.0) == 1.0


def test_different_pitch_speaker_rejected_end_to_end(tmp_path):
    """端到端：注册男声，异性（高基频）冒充者应被拒，本人通过。"""
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.4)
    auth.enroll("owner", [_harmonic_voice(120, seed=i) for i in range(5)])
    template = auth.load("owner")
    assert template.pitch > 0  # 录入时测到了基频

    self_ok = sum(auth.verify(_harmonic_voice(120, seed=100 + i), "owner")[0] for i in range(5))
    impostor_ok = sum(auth.verify(_harmonic_voice(210, seed=200 + i), "owner")[0] for i in range(5))

    assert self_ok >= 4, f"本人应稳定通过，实际 {self_ok}/5"
    assert impostor_ok == 0, f"异性冒充者应全部被拒，实际通过 {impostor_ok}/5"


def test_legacy_template_without_radius_loads(tmp_path):
    """旧模板（无 radius 字段）应能加载并退回默认半径。"""
    p = tmp_path / "old.npz"
    np.savez(
        p,
        user_id=np.array("old"),
        mean=np.zeros(13, dtype=np.float32),
        std=np.ones(13, dtype=np.float32),
        sample_count=np.array(3, dtype=np.int32),
    )

    loaded = VoiceprintTemplate.load(p)
    assert loaded.radius == 0.40  # _DEFAULT_RADIUS


def test_different_speaker_rejected_at_default_threshold(tmp_path):
    """端到端：他人（不同共振峰）在默认阈值 0.5 下应被拒绝。"""
    auth = VoiceprintAuthorizer(model_dir=tmp_path, threshold=0.5)
    auth.enroll(
        "owner",
        [_synth_voice(seed=i, formants=(300, 600, 900)) for i in range(3)],
    )

    # 多个明显不同的"他人"声音都应被拒
    for seed, formants in [
        (50, (500, 1500, 2500)),
        (51, (800, 1800, 3200)),
        (52, (650, 1300, 2100)),
    ]:
        ok, score = auth.verify(_synth_voice(seed=seed, formants=formants), "owner")
        assert ok is False, f"他人 {formants} 不应通过，score={score}"

    # 本人应通过
    ok_self, _ = auth.verify(_synth_voice(seed=99, formants=(300, 600, 900)), "owner")
    assert ok_self is True
