from __future__ import annotations

from config.command_map import GESTURE_COMMANDS
from core.command_parser import CommandParser
from core.models import Command


class GestureMapper:
    def __init__(self, parser: CommandParser | None = None) -> None:
        self.parser = parser or CommandParser()

    def to_command(self, gesture: str, confidence: float = 0.9) -> Command | None:
        text = GESTURE_COMMANDS.get(gesture)
        if not text:
            return None
        return self.parser.parse(text, source="gesture", confidence=confidence)

