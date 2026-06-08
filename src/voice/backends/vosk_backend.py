from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from config.runtime import RuntimeSettings
from core.backend_status import BackendStatus
from voice.audio_recorder import AudioRecorder, FrameCallback


class VoskAsrBackend:
    name = "vosk"
    display_name = "Vosk 离线识别"

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self._model = None

    def status(self) -> BackendStatus:
        if not self.settings.vosk_model_path:
            return BackendStatus(False, "Vosk 模型路径未配置，请在 .env 设置 VOSK_MODEL_PATH")
        if not Path(self.settings.vosk_model_path).exists():
            return BackendStatus(False, f"Vosk 模型不存在：{self.settings.vosk_model_path}")
        try:
            import vosk  # noqa: F401
        except Exception as exc:
            return BackendStatus(False, f"Vosk 未安装或不可用：{exc}")
        return BackendStatus(True, "Vosk 离线识别已就绪")

    def recognize(
        self,
        recorder: AudioRecorder,
        on_partial: Callable[[str], None] | None = None,
        on_frame: FrameCallback | None = None,
    ) -> str:
        status = self.status()
        if not status.ok:
            raise RuntimeError(status.message)

        from vosk import KaldiRecognizer, Model

        if self._model is None:
            self._model = Model(self.settings.vosk_model_path)

        grammar = json.dumps(_command_grammar(), ensure_ascii=False)
        recognizer = KaldiRecognizer(self._model, recorder.sample_rate, grammar)
        partial_text = ""
        last_emitted_partial = ""
        for chunk in recorder.record_chunks(on_frame=on_frame):
            if recognizer.AcceptWaveform(chunk):
                text = _extract_text(recognizer.Result())
                if text:
                    return text
            else:
                current = _extract_text(recognizer.PartialResult(), key="partial")
                if current:
                    partial_text = current
                    # 仅在文本变化时推回调，避免信号刷屏
                    if on_partial is not None and current != last_emitted_partial:
                        try:
                            on_partial(current)
                        except Exception:
                            pass
                        last_emitted_partial = current
        return _extract_text(recognizer.FinalResult()) or partial_text


def _extract_text(payload: str, key: str = "text") -> str:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return ""
    return str(data.get(key, "")).strip()


def _command_grammar() -> list[str]:
    """Vosk word-level 语法。

    刻意只保留高频单字 / 双字短词；长口语（"客厅灯""亮一点"）会显著拉低字典匹配
    成功率，且 CommandParser 走子串匹配，识别到 "打开 灯" 也能映射到 light/turn_on。
    """
    return sorted(
        {
            # 动作
            "打开", "关闭", "调高", "调低", "增加", "减少", "升高", "降低", "调到", "设为",
            # 设备 / 量
            "灯", "灯光", "空调", "风扇", "电视", "窗帘",
            "亮度", "温度", "音量", "风力",
            # 场景
            "回家", "睡眠", "影院", "离家", "晚安", "出门", "回来",
            # 数字：阿拉伯 0-9 单字 + 常见整数；中文 0-99
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "10", "20", "30", "40", "50", "60", "70", "80", "90", "100",
            "16", "17", "18", "19", "21", "22", "23", "24", "25", "26", "27", "28", "29",
            "零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百",
            "两",  # "两档"
            # 单位
            "度", "档", "号", "%", "百分之",
            # 通配
            "[unk]",
        }
    )
