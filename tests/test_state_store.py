from core.command_parser import CommandParser
from core.device_controller import DeviceController
from core.models import DeviceState, ExecutionResult
from core.state_store import StateStore


def test_state_store_notifies_listener():
    store = StateStore()
    controller = DeviceController(store)
    seen = []
    store.subscribe(lambda state, result: seen.append((state.device_id, result.message)))

    controller.execute(CommandParser().parse("打开风扇", source="manual"))

    assert seen
    assert seen[0][0] == "fan"


def test_state_store_returns_copies():
    store = StateStore()
    light = store.get("light")
    assert light is not None
    light.is_on = True

    assert store.get("light").is_on is False


def test_failed_result_does_not_notify_listener():
    store = StateStore()
    seen = []
    store.subscribe(lambda state, result: seen.append(state.device_id))

    store.update(ExecutionResult(False, None, "失败", DeviceState("light", "灯光")))

    assert seen == []
