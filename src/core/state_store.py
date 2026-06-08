from __future__ import annotations

from collections.abc import Callable

from config.devices import DEFAULT_DEVICES
from core.models import DeviceState, ExecutionResult, now_iso


class StateStore:
    def __init__(self, devices: list[dict] | None = None) -> None:
        self._devices: dict[str, DeviceState] = {}
        self._listeners: list[Callable[[DeviceState, ExecutionResult], None]] = []
        for item in devices or DEFAULT_DEVICES:
            self._devices[item["device_id"]] = DeviceState(
                device_id=item["device_id"],
                name=item["name"],
                is_on=False,
                level=int(item.get("default_level", 0)),
                color=item.get("color", "#ffffff"),
            )

    def list_devices(self) -> list[DeviceState]:
        return [self._copy(device) for device in self._devices.values()]

    def get(self, device_id: str) -> DeviceState | None:
        device = self._devices.get(device_id)
        return self._copy(device) if device else None

    def update(self, result: ExecutionResult) -> None:
        if not result.ok or result.device_state is None:
            return
        state = result.device_state
        state.updated_at = now_iso()
        self._devices[state.device_id] = self._copy(state)
        for listener in list(self._listeners):
            listener(self._copy(state), result)

    def subscribe(self, listener: Callable[[DeviceState, ExecutionResult], None]) -> None:
        self._listeners.append(listener)

    @staticmethod
    def _copy(device: DeviceState) -> DeviceState:
        return DeviceState(
            device_id=device.device_id,
            name=device.name,
            is_on=device.is_on,
            level=device.level,
            color=device.color,
            updated_at=device.updated_at,
        )
