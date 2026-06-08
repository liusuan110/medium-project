from core.command_parser import CommandParser
from core.device_controller import DeviceController
from core.state_store import StateStore


def test_manual_command_updates_light_state():
    store = StateStore()
    controller = DeviceController(store)
    command = CommandParser().parse("打开灯光", source="manual")

    result = controller.execute(command)

    assert result.ok
    assert store.get("light").is_on is True
    assert store.get("light").level == 70


def test_invalid_command_does_not_update_state():
    store = StateStore()
    controller = DeviceController(store)

    result = controller.execute(None)

    assert not result.ok
    assert store.get("light").is_on is False


def test_light_level_is_clamped_between_0_and_100():
    store = StateStore()
    controller = DeviceController(store)
    parser = CommandParser()

    for _ in range(20):
        controller.execute(parser.parse("调高亮度"))
    assert store.get("light").level == 100
    assert store.get("light").is_on is True

    for _ in range(20):
        controller.execute(parser.parse("调低亮度"))
    assert store.get("light").level == 0
    assert store.get("light").is_on is False


def test_ac_level_uses_temperature_bounds_and_stays_on_when_adjusted():
    store = StateStore()
    controller = DeviceController(store)
    parser = CommandParser()

    for _ in range(20):
        controller.execute(parser.parse("调低空调"))
    assert store.get("ac").level == 16
    assert store.get("ac").is_on is True

    for _ in range(20):
        controller.execute(parser.parse("调高空调"))
    assert store.get("ac").level == 30
    assert store.get("ac").is_on is True


def test_turn_on_fan_restores_default_level():
    store = StateStore()
    controller = DeviceController(store)

    controller.execute(CommandParser().parse("打开风扇", source="manual"))

    assert store.get("fan").is_on is True
    assert store.get("fan").level == 2


def test_set_level_clamps_to_device_bounds_and_updates_is_on():
    from core.models import Command

    store = StateStore()
    controller = DeviceController(store)

    # 灯光：min=0，设置 0 应等同关闭；设置 200 应裁剪到 100
    controller.execute(Command("[card] light=0", "device_control", "light", "set_level", "manual", level=0))
    assert store.get("light").level == 0
    assert store.get("light").is_on is False

    controller.execute(Command("[card] light=200", "device_control", "light", "set_level", "manual", level=200))
    assert store.get("light").level == 100
    assert store.get("light").is_on is True

    # 空调：min=16，设置 10 应裁剪到 16，且因 min>0 仍保持开启
    controller.execute(Command("[card] ac=10", "device_control", "ac", "set_level", "manual", level=10))
    assert store.get("ac").level == 16
    assert store.get("ac").is_on is True
