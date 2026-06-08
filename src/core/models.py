"""核心数据结构：Command / DeviceState / ExecutionResult / SceneResult。

为支持复合场景指令，CommandType 增加 "scene"，
Command 增加可选 scene_id；当 type=="scene" 时 device/action 字段不参与逻辑。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

CommandSource = Literal["manual", "voice", "gesture"]
CommandType = Literal["device_control", "scene"]
ActionType = Literal["turn_on", "turn_off", "increase", "decrease", "set_level"]


def now_iso() -> str:
    """返回精确到秒的本地 ISO 时间戳，统一日志格式。"""
    return datetime.now().isoformat(timespec="seconds")


@dataclass(frozen=True)
class Command:
    raw_text: str
    type: CommandType
    device: str
    action: ActionType
    source: CommandSource
    confidence: float = 1.0
    timestamp: str = field(default_factory=now_iso)
    scene_id: str | None = None  # 仅当 type == "scene" 时有效
    level: int | None = None     # 仅当 action == "set_level" 时有效
    delay_seconds: int | None = None  # >0 表示这是一条定时指令，由 UI 排程而非立即执行


@dataclass
class DeviceState:
    device_id: str
    name: str
    is_on: bool = False
    level: int = 0
    color: str = "#ffffff"
    updated_at: str = field(default_factory=now_iso)


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    command: Command | None
    message: str
    device_state: DeviceState | None = None
    sub_results: tuple["ExecutionResult", ...] = ()  # 场景指令聚合的子结果
