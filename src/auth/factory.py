"""声纹验证器工厂：按配置选择 d-vector（Resemblyzer）或 MFCC 后端。

- ``auto``（默认）：能导入 resemblyzer 就用 d-vector，否则回退 MFCC；
- ``embedding``：强制 d-vector（不可用时仍回退 MFCC，但会在返回名里标注）；
- ``mfcc``：强制 MFCC。

两种后端模板格式不同，使用各自独立的目录，避免互相覆盖。
"""
from __future__ import annotations

from config.runtime import RuntimeSettings


def create_voiceprint_authorizer(settings: RuntimeSettings):
    """返回 (authorizer, backend_name)。"""
    backend = (settings.voiceprint_backend or "auto").strip().lower()

    if backend in ("auto", "embedding"):
        try:
            import resemblyzer  # noqa: F401  仅探测可用性

            from auth.embedding_voiceprint import ResemblyzerAuthorizer

            authorizer = ResemblyzerAuthorizer(
                model_dir=str(settings.voiceprint_dir) + "_emb",
                threshold=settings.voiceprint_embed_threshold,
                sample_rate=settings.sample_rate,
            )
            return authorizer, "resemblyzer"
        except Exception:
            pass  # 未安装或加载失败 → 回退 MFCC

    from auth.voiceprint import VoiceprintAuthorizer

    authorizer = VoiceprintAuthorizer(
        model_dir=settings.voiceprint_dir,
        threshold=settings.voiceprint_threshold,
        sample_rate=settings.sample_rate,
    )
    return authorizer, "mfcc"
