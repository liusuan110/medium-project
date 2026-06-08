from gesture.gesture_mapper import GestureMapper


def test_one_finger_maps_to_turn_on_light():
    command = GestureMapper().to_command("finger_1")

    assert command is not None
    assert command.source == "gesture"
    assert command.device == "light"
    assert command.action == "turn_on"


def test_two_fingers_map_to_turn_off_light():
    command = GestureMapper().to_command("finger_2")

    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_off"


def test_three_fingers_map_to_turn_on_fan():
    command = GestureMapper().to_command("finger_3")

    assert command is not None
    assert command.device == "fan"
    assert command.action == "turn_on"


def test_four_fingers_map_to_turn_off_ac():
    command = GestureMapper().to_command("finger_4")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "turn_off"


def test_five_fingers_map_to_home_scene():
    command = GestureMapper().to_command("finger_5")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "home"


def test_fist_now_triggers_all_off_scene():
    command = GestureMapper().to_command("fist")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "all_off"


def test_thumb_up_increases_light():
    command = GestureMapper().to_command("thumb_up")

    assert command is not None
    assert command.device == "light"
    assert command.action == "increase"


def test_thumb_down_decreases_light():
    command = GestureMapper().to_command("thumb_down")

    assert command is not None
    assert command.device == "light"
    assert command.action == "decrease"


def test_victory_opens_curtain():
    command = GestureMapper().to_command("victory")

    assert command is not None
    assert command.device == "curtain"
    assert command.action == "turn_on"


def test_call_me_opens_tv():
    command = GestureMapper().to_command("call_me")

    assert command is not None
    assert command.device == "tv"
    assert command.action == "turn_on"


def test_rock_triggers_cinema_scene():
    command = GestureMapper().to_command("rock")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "cinema"


def test_i_love_you_triggers_sleep_scene():
    command = GestureMapper().to_command("i_love_you")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "sleep"


def test_unknown_gesture_returns_none():
    assert GestureMapper().to_command("unknown") is None
