from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None


@dataclass(frozen=True)
class BaiduVoiceSettings:
    app_id: str
    api_key: str
    secret_key: str
    cuid: str = "visual_voice_control_demo"

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.api_key and self.secret_key)


def load_baidu_settings() -> BaiduVoiceSettings:
    if load_dotenv:
        load_dotenv()
    return BaiduVoiceSettings(
        app_id=os.getenv("BAIDU_APP_ID", ""),
        api_key=os.getenv("BAIDU_API_KEY", ""),
        secret_key=os.getenv("BAIDU_SECRET_KEY", ""),
        cuid=os.getenv("BAIDU_CUID", "visual_voice_control_demo"),
    )

