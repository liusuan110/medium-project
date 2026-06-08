"""百度云短语音 REST 调用。

加固点（G3）：
- 网络瞬时错误（Timeout/ConnectionError）按 1s/2s/4s 指数退避重试，最多 3 次；
- 业务错误（err_no != 0）和 HTTP 4xx/5xx 不重试，直接抛出归一化异常；
- access_token 失效（err_no=110/111）时强制刷新一次再重试一次。
- 区分异常类型方便 VoiceWorker 给出中文化错误日志。
"""
from __future__ import annotations

import base64
import time

import requests

from voice.settings import BaiduVoiceSettings


# 自定义异常层级，方便上层区分网络/认证/音频/服务端错误
class BaiduAsrError(RuntimeError):
    """百度 ASR 顶层异常。"""


class BaiduAuthError(BaiduAsrError):
    """密钥错误或 token 获取失败。"""


class BaiduNetworkError(BaiduAsrError):
    """瞬时网络异常（重试耗尽后才抛出）。"""


class BaiduAudioError(BaiduAsrError):
    """音频不合规（采样率/格式/时长）。"""


# 百度 err_no 中跟 token 相关的码，需要刷新 token 重试
_TOKEN_INVALID_CODES = {110, 111}
# 音频相关错误码（来自百度文档）
_AUDIO_ERROR_CODES = {3300, 3301, 3302, 3303, 3304, 3308, 3309, 3310, 3311, 3312}


class BaiduAsrClient:
    TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
    ASR_URL = "https://vop.baidu.com/server_api"

    def __init__(
        self,
        settings: BaiduVoiceSettings,
        max_network_retries: int = 3,
        request_timeout: float = 10.0,
        backoff_seconds: tuple[float, ...] = (1.0, 2.0, 4.0),
    ) -> None:
        self.settings = settings
        self.max_network_retries = max_network_retries
        self.request_timeout = request_timeout
        self.backoff_seconds = backoff_seconds
        self._token = ""
        self._token_expire_at = 0.0

    def recognize_pcm(self, pcm: bytes, sample_rate: int = 16000) -> str:
        if not self.settings.configured:
            raise BaiduAuthError("百度语音配置缺失，请检查 .env")
        if not pcm:
            return ""

        # 第一次正常请求，token 失效一次内尝试刷新重试一次
        try:
            return self._post_recognize(pcm, sample_rate, force_refresh_token=False)
        except BaiduAuthError as exc:
            # token 失效时刷新一次重试
            if "token" in str(exc).lower():
                return self._post_recognize(pcm, sample_rate, force_refresh_token=True)
            raise

    # ------------------------------------------------------------------ internals
    def _post_recognize(self, pcm: bytes, sample_rate: int, *, force_refresh_token: bool) -> str:
        token = self._access_token(force_refresh=force_refresh_token)
        payload = {
            "format": "pcm",
            "rate": sample_rate,
            "channel": 1,
            "cuid": self.settings.cuid,
            "token": token,
            "dev_pid": 1537,
            "speech": base64.b64encode(pcm).decode("ascii"),
            "len": len(pcm),
        }
        response = self._request_with_retry("POST", self.ASR_URL, json=payload)
        data = response.json()
        err_no = data.get("err_no", 0)
        if err_no != 0:
            err_msg = data.get("err_msg", str(data))
            if err_no in _TOKEN_INVALID_CODES:
                raise BaiduAuthError(f"百度 token 失效：{err_msg}")
            if err_no in _AUDIO_ERROR_CODES:
                raise BaiduAudioError(f"百度判定音频不合规（err_no={err_no}）：{err_msg}")
            raise BaiduAsrError(f"百度语音识别失败（err_no={err_no}）：{err_msg}")
        results = data.get("result") or []
        return results[0].strip() if results else ""

    def _access_token(self, *, force_refresh: bool = False) -> str:
        if not force_refresh and self._token and time.time() < self._token_expire_at:
            return self._token
        params = {
            "grant_type": "client_credentials",
            "client_id": self.settings.api_key,
            "client_secret": self.settings.secret_key,
        }
        response = self._request_with_retry("GET", self.TOKEN_URL, params=params)
        data = response.json()
        token = data.get("access_token")
        if not token:
            raise BaiduAuthError(f"获取百度 access token 失败：{data}")
        self._token = token
        self._token_expire_at = time.time() + int(data.get("expires_in", 2592000)) - 60
        return token

    def _request_with_retry(self, method: str, url: str, **kwargs) -> requests.Response:
        """同一个 URL 在网络瞬时错误下按指数退避重试。"""
        last_exc: Exception | None = None
        for attempt in range(self.max_network_retries):
            try:
                response = requests.request(method, url, timeout=self.request_timeout, **kwargs)
                # 5xx 也视为瞬时错误，重试；4xx 是请求本身的问题，立即抛
                if 500 <= response.status_code < 600:
                    raise requests.HTTPError(f"百度服务端 {response.status_code}", response=response)
                response.raise_for_status()
                return response
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                last_exc = exc
                # 4xx 不重试
                resp = getattr(exc, "response", None)
                if resp is not None and 400 <= resp.status_code < 500:
                    raise BaiduAsrError(
                        f"百度请求被拒（HTTP {resp.status_code}）：{resp.text[:200]}"
                    ) from exc
                if attempt < self.max_network_retries - 1:
                    wait = self.backoff_seconds[min(attempt, len(self.backoff_seconds) - 1)]
                    time.sleep(wait)
                    continue
                break
        raise BaiduNetworkError(
            f"百度网络请求失败，已重试 {self.max_network_retries} 次：{last_exc}"
        ) from last_exc
