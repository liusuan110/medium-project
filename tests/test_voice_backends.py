from __future__ import annotations

import sys
import types

from config.runtime import RuntimeSettings
from core.command_parser import CommandParser
from voice.backends import create_asr_backend
from voice.backends.vosk_backend import VoskAsrBackend


class FakeRecorder:
    sample_rate = 16000

    def record_chunks(self, on_frame=None):
        yield b"fake-audio"

    def record_pcm(self, on_frame=None):
        return b"fake-audio"


def test_create_baidu_backend_by_default():
    backend = create_asr_backend("baidu", RuntimeSettings())

    assert backend.name == "baidu"


def test_vosk_status_reports_missing_model_path():
    backend = VoskAsrBackend(RuntimeSettings(asr_backend="vosk"))

    status = backend.status()

    assert not status.ok
    assert "Vosk 模型路径未配置" in status.message


def test_vosk_backend_recognizes_mock_result(tmp_path, monkeypatch):
    model_dir = tmp_path / "vosk-model"
    model_dir.mkdir()

    class FakeModel:
        def __init__(self, path):
            self.path = path

    class FakeRecognizer:
        def __init__(self, model, sample_rate, grammar):
            self.model = model
            self.sample_rate = sample_rate
            self.grammar = grammar

        def AcceptWaveform(self, chunk):
            return True

        def Result(self):
            return '{"text": "打开灯光"}'

        def PartialResult(self):
            return '{"partial": ""}'

        def FinalResult(self):
            return '{"text": ""}'

    fake_vosk = types.SimpleNamespace(Model=FakeModel, KaldiRecognizer=FakeRecognizer)
    monkeypatch.setitem(sys.modules, "vosk", fake_vosk)
    backend = VoskAsrBackend(RuntimeSettings(asr_backend="vosk", vosk_model_path=str(model_dir)))

    text = backend.recognize(FakeRecorder())
    command = CommandParser().parse(text, source="voice")

    assert text == "打开灯光"
    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_on"


def test_vosk_backend_emits_partial_results(tmp_path, monkeypatch):
    """G4：未 finalize 的 chunks 期间，最新的 PartialResult 文本应通过 on_partial 回调推出。"""
    model_dir = tmp_path / "vosk-model"
    model_dir.mkdir()

    class FakeRecorderMulti:
        sample_rate = 16000

        def record_chunks(self, on_frame=None):
            yield b"a"
            yield b"b"
            yield b"c"

    class FakeRecognizer:
        def __init__(self, *args):
            self._partials = iter(["打", "打开", "打开灯"])
            self._final = '{"text": "打开灯光"}'

        def AcceptWaveform(self, chunk):
            return False  # 强制走 PartialResult 路径

        def Result(self):
            return '{"text": ""}'

        def PartialResult(self):
            try:
                return f'{{"partial": "{next(self._partials)}"}}'
            except StopIteration:
                return '{"partial": "打开灯"}'

        def FinalResult(self):
            return self._final

    fake_vosk = types.SimpleNamespace(
        Model=lambda path: object(), KaldiRecognizer=lambda *a: FakeRecognizer(*a)
    )
    monkeypatch.setitem(sys.modules, "vosk", fake_vosk)
    backend = VoskAsrBackend(RuntimeSettings(asr_backend="vosk", vosk_model_path=str(model_dir)))

    partials: list[str] = []
    text = backend.recognize(FakeRecorderMulti(), on_partial=partials.append)

    # 最终返回 FinalResult 的 text
    assert text == "打开灯光"
    # 中间应至少推出 3 段递进的 partial
    assert partials == ["打", "打开", "打开灯"]


def test_baidu_client_retries_on_timeout(monkeypatch):
    """G3：百度调用遇到 ConnectionError 应按 backoff 重试，全部失败抛 BaiduNetworkError。"""
    import requests

    from voice.baidu_asr import BaiduAsrClient, BaiduNetworkError
    from voice.settings import BaiduVoiceSettings

    calls = {"count": 0}

    def fake_request(method, url, **kwargs):
        calls["count"] += 1
        raise requests.ConnectionError("network down")

    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setattr("time.sleep", lambda _s: None)  # 不实际睡

    settings = BaiduVoiceSettings(app_id="a", api_key="k", secret_key="s")
    client = BaiduAsrClient(settings, max_network_retries=3, backoff_seconds=(0.0, 0.0, 0.0))

    import pytest
    with pytest.raises(BaiduNetworkError):
        client.recognize_pcm(b"\x00\x00" * 100)
    # 一次 token 请求 + 重试 3 次 = 3 次（token 请求本身就重试 3 次后抛）
    assert calls["count"] == 3


def test_baidu_client_succeeds_after_one_retry(monkeypatch):
    """G3：第一次失败、第二次成功 → 返回结果，不抛异常。"""
    import requests

    from voice.baidu_asr import BaiduAsrClient
    from voice.settings import BaiduVoiceSettings

    state = {"calls": 0}

    class FakeResponse:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"{self.status_code}", response=self)

        def json(self):
            return self._payload

    def fake_request(method, url, **kwargs):
        state["calls"] += 1
        if state["calls"] == 1:
            raise requests.Timeout("first try slow")
        if "oauth" in url:
            return FakeResponse(200, {"access_token": "tok", "expires_in": 100})
        return FakeResponse(200, {"err_no": 0, "result": ["打开灯光"]})

    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    settings = BaiduVoiceSettings(app_id="a", api_key="k", secret_key="s")
    client = BaiduAsrClient(settings, max_network_retries=3, backoff_seconds=(0.0, 0.0, 0.0))

    result = client.recognize_pcm(b"\x00\x00" * 100)
    assert result == "打开灯光"
    # 1 次失败 + 1 次成功 token + 1 次成功 ASR = 3
    assert state["calls"] == 3


def test_baidu_client_does_not_retry_on_4xx(monkeypatch):
    """G3：4xx 是请求本身的问题，立即抛 BaiduAsrError，不浪费重试。"""
    import requests

    from voice.baidu_asr import BaiduAsrClient, BaiduAsrError
    from voice.settings import BaiduVoiceSettings

    class FakeResponse:
        status_code = 401
        text = "unauthorized"

        def raise_for_status(self):
            raise requests.HTTPError("401", response=self)

        def json(self):
            return {}

    calls = {"n": 0}

    def fake_request(method, url, **kwargs):
        calls["n"] += 1
        return FakeResponse()

    monkeypatch.setattr(requests, "request", fake_request)

    settings = BaiduVoiceSettings(app_id="a", api_key="k", secret_key="s")
    client = BaiduAsrClient(settings, max_network_retries=3, backoff_seconds=(0.0, 0.0, 0.0))

    import pytest
    with pytest.raises(BaiduAsrError):
        client.recognize_pcm(b"\x00\x00" * 100)
    assert calls["n"] == 1  # 只调用一次（token 请求收到 401 立即抛）
