"""指令解析器：把口语化中文文本解析为结构化 Command。

解析优先级：
1. 场景关键词（SCENES.keywords）—— 命中即生成 ``type="scene"``
2. 设备 + 数字 —— 命中即生成 ``action="set_level"``，level 即解析出来的数值
3. 设备 + 动作（turn_on/turn_off/increase/decrease）—— 标准开关与增减
4. 都不命中返回 ``None``，由控制器输出"未识别"提示

数字解析同时支持：

- 阿拉伯数字：``25 度``、``80``、``2 档``（百度 ASR 默认输出阿拉伯）
- 中文数字 0–99：``二十五度``、``八十``、``三档``（Vosk 离线后端常见）

数字会被 :class:`DeviceController` 按 ``DEVICE_RULES`` 自动裁剪到设备的合法
范围，所以"空调调到 100 度"会安全地夹到 30℃。
"""
from __future__ import annotations

import re

from config.command_map import ACTION_ALIASES, DEVICE_ALIASES
from config.scenes import SCENES
from core.models import Command, CommandSource


# 中文 0–9 单字数字
_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_DIGIT_CHARS = "零〇一二两三四五六七八九"
# 三种模式：带"十"组合、带"百"组合、带数值单位的单字
_CN_TENS_PATTERN = re.compile(rf"([{_CN_DIGIT_CHARS}])?十([{_CN_DIGIT_CHARS}])?")
_CN_HUNDRED_PATTERN = re.compile(rf"([{_CN_DIGIT_CHARS}])百")
# 单字数字只在 *后面紧跟单位词* 时才算数字，避免"一下/一点/一会"等口语词误判
_CN_SINGLE_WITH_UNIT_PATTERN = re.compile(rf"([{_CN_DIGIT_CHARS}])\s*([度档号])")

# 定时短语：[过] 数字 单位(小时/分钟/分/秒)[钟] [后/之后/以后]
_DELAY_RE = re.compile(
    rf"(过)?(\d+|[{_CN_DIGIT_CHARS}十百]+)(小时|分钟|分|秒)钟?(后|之后|以后)?"
)


def _cn_to_int(s: str) -> int | None:
    """把阿拉伯或中文数字串（0–999）转 int；用于定时短语，单字也算数。"""
    if not s:
        return None
    if s.isdigit():
        return int(s)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        idx = s.index("百")
        hundreds = digits.get(s[:idx], 1) if idx > 0 else 1
        rest = s[idx + 1:]
        return hundreds * 100 + (_cn_to_int(rest) or 0)
    if "十" in s:
        idx = s.index("十")
        tens = digits.get(s[:idx], 1) if idx > 0 else 1
        ones = digits.get(s[idx + 1:], 0) if idx + 1 < len(s) else 0
        return tens * 10 + ones
    return digits.get(s)


class CommandParser:
    """解析简短中文控制语句为结构化指令。"""

    def __init__(
        self,
        device_aliases: dict[str, list[str]] | None = None,
        action_aliases: dict[str, list[str]] | None = None,
        scenes: dict[str, dict] | None = None,
    ) -> None:
        self.device_aliases = device_aliases or DEVICE_ALIASES
        self.action_aliases = action_aliases or ACTION_ALIASES
        self.scenes = scenes or SCENES

    def parse(self, text: str, source: CommandSource = "manual", confidence: float = 1.0) -> Command | None:
        normalized = self._normalize(text)
        if not normalized:
            return None

        # —— 0) 先剥离定时短语（"10分钟后…""三秒后…""过5分钟…"）——
        delay: int | None = None
        extracted = self._extract_delay(normalized)
        if extracted is not None:
            delay, normalized = extracted
            if not normalized:  # 只说了时间没说指令
                return None

        raw = text.strip()

        # —— 1) 场景优先 ——
        scene_id = self._match_scene(normalized)
        if scene_id is not None:
            return Command(
                raw_text=raw,
                type="scene",
                device="",
                action="turn_on",  # 占位，场景执行时不读取
                source=source,
                confidence=confidence,
                scene_id=scene_id,
                delay_seconds=delay,
            )

        # —— 2) 设备 + 数字 → set_level ——
        device = self._find_key(normalized, self.device_aliases)
        if device:
            level = self._extract_number(normalized)
            if level is not None:
                return Command(
                    raw_text=raw,
                    type="device_control",
                    device=device,
                    action="set_level",
                    source=source,
                    confidence=confidence,
                    level=level,
                    delay_seconds=delay,
                )

        # —— 3) 设备 + 动作 ——
        action = self._find_key(normalized, self.action_aliases)
        if not device or not action:
            return None

        return Command(
            raw_text=raw,
            type="device_control",
            device=device,
            action=action,  # type: ignore[arg-type]
            source=source,
            confidence=confidence,
            delay_seconds=delay,
        )

    # ------------------------------------------------------------------ helpers
    def _match_scene(self, normalized: str) -> str | None:
        """命中任一关键词即返回 scene_id；多场景命中时取首个。"""
        for scene_id, info in self.scenes.items():
            for kw in info.get("keywords", []):
                if self._normalize(kw) and self._normalize(kw) in normalized:
                    return scene_id
        return None

    @staticmethod
    def _normalize(text: str) -> str:
        """去除常见标点与空白，转小写，便于子串匹配。"""
        text = text.strip().lower()
        return re.sub(r"[\s，。！？,.!?：:；;、]+", "", text)

    @staticmethod
    def _find_key(text: str, aliases: dict[str, list[str]]) -> str | None:
        for key, words in aliases.items():
            if any(word.lower() in text for word in words):
                return key
        return None

    @classmethod
    def _extract_number(cls, text: str) -> int | None:
        """从文本中提取第一个数值，优先阿拉伯数字，回退中文数字 0–99。

        返回 ``None`` 表示未找到。返回的数值由 :class:`DeviceController`
        负责按设备规则裁剪。
        """
        # 阿拉伯数字（最常见，百度/手动输入都是）
        m = re.search(r"\d+", text)
        if m:
            try:
                return int(m.group())
            except ValueError:
                pass

        # 中文数字（Vosk 离线后端常见）
        return cls._parse_chinese_number(text)

    @staticmethod
    def _extract_delay(text: str) -> tuple[int, str] | None:
        """从已归一化文本中剥离定时短语，返回 (延迟秒数, 去掉时间短语后的剩余文本)。

        触发条件：出现"数字 + 时间单位(秒/分/分钟/小时)"且带"后/之后/以后"或前缀"过"，
        以免把普通指令（如"空调25度"）误判为定时。数字支持阿拉伯与中文 0–999。
        """
        m = _DELAY_RE.search(text)
        if not m:
            return None
        lead, num_s, unit, tail = m.group(1), m.group(2), m.group(3), m.group(4)
        if not lead and not tail:
            return None  # 既无"过"也无"后" → 不是定时
        num = _cn_to_int(num_s)
        if num is None or num <= 0:
            return None
        mult = {"小时": 3600, "分钟": 60, "分": 60, "秒": 1}[unit]
        seconds = num * mult
        remaining = text[: m.start()] + text[m.end():]
        return seconds, remaining

    @staticmethod
    def _parse_chinese_number(text: str) -> int | None:
        """支持 0–99 的中文数字：

        - ``二十``、``二十五``、``九十九``（含"十"组合，无需单位）
        - ``一百``、``三百``（粗略支持百位，会被裁剪到设备上限）
        - 单字 ``一/二/三...九`` *仅在后面紧跟单位词*（度/档/号）时才算数字，
          避免把"一下""一点""一会"这类口语短语里的"一"误判为数字。
        """
        # 1) X 十 Y（最常见，如"二十""二十五"）
        m = _CN_TENS_PATTERN.search(text)
        if m:
            ten_pre, ten_post = m.groups()
            tens = _CN_DIGITS.get(ten_pre, 1) if ten_pre else 1
            ones = _CN_DIGITS.get(ten_post, 0) if ten_post else 0
            return tens * 10 + ones
        # 2) X 百
        m = _CN_HUNDRED_PATTERN.search(text)
        if m:
            return _CN_DIGITS.get(m.group(1), 1) * 100
        # 3) 单字数字 + 单位
        m = _CN_SINGLE_WITH_UNIT_PATTERN.search(text)
        if m:
            return _CN_DIGITS[m.group(1)]
        return None
