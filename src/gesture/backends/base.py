from __future__ import annotations

from typing import Protocol

from core.backend_status import BackendStatus
from gesture.hand_classifier import GestureResult


class GestureBackend(Protocol):
    name: str
    display_name: str

    def status(self) -> BackendStatus:
        ...

    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...

    def recognize(self, rgb_frame) -> GestureResult | None:
        ...

    def annotate(self, rgb_frame, result: GestureResult | None):
        ...
