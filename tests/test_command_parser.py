from core.command_parser import CommandParser


def test_parse_turn_on_light():
    command = CommandParser().parse("请打开灯光", source="manual")

    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_on"


def test_parse_invalid_command_returns_none():
    assert CommandParser().parse("今天天气不错", source="manual") is None


def test_parse_increase_ac():
    command = CommandParser().parse("把空调调高一点", source="voice")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "increase"


def test_parse_aliases_and_punctuation():
    command = CommandParser().parse("麻烦把客厅灯开一下！", source="manual")

    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_on"


def test_parse_brightness_decrease_to_light():
    command = CommandParser().parse("亮度低一点", source="voice")

    assert command is not None
    assert command.device == "light"
    assert command.action == "decrease"


# -------------------------------------------------------------------- 数字 → set_level
def test_parse_set_ac_temperature_arabic():
    """空调调到 25 度 → set_level 25。"""
    command = CommandParser().parse("空调调到 25 度", source="voice")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "set_level"
    assert command.level == 25


def test_parse_set_light_brightness_arabic():
    """灯光 80 → set_level 80。"""
    command = CommandParser().parse("灯光80", source="manual")

    assert command is not None
    assert command.device == "light"
    assert command.action == "set_level"
    assert command.level == 80


def test_parse_set_fan_level_arabic():
    """风扇 2 档 → set_level 2。"""
    command = CommandParser().parse("风扇2档", source="voice")

    assert command is not None
    assert command.device == "fan"
    assert command.action == "set_level"
    assert command.level == 2


def test_parse_set_tv_volume_via_alias():
    """音量 50 → tv set_level 50（"音量"作为 tv 别名）。"""
    command = CommandParser().parse("音量50", source="voice")

    assert command is not None
    assert command.device == "tv"
    assert command.action == "set_level"
    assert command.level == 50


def test_parse_set_brightness_via_alias():
    """亮度 60 → light set_level 60（"亮度"作为 light 别名）。"""
    command = CommandParser().parse("把亮度调到60", source="voice")

    assert command is not None
    assert command.device == "light"
    assert command.action == "set_level"
    assert command.level == 60


def test_parse_chinese_number_twenty_five():
    """二十五度 → set_level 25（中文数字组合）。"""
    command = CommandParser().parse("空调二十五度", source="voice")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "set_level"
    assert command.level == 25


def test_parse_chinese_number_single_digit():
    """三档 → set_level 3。"""
    command = CommandParser().parse("风扇三档", source="voice")

    assert command is not None
    assert command.device == "fan"
    assert command.action == "set_level"
    assert command.level == 3


def test_parse_chinese_number_eighty():
    """八十 → set_level 80。"""
    command = CommandParser().parse("灯光八十", source="voice")

    assert command is not None
    assert command.device == "light"
    assert command.action == "set_level"
    assert command.level == 80


def test_number_with_device_takes_precedence_over_increase():
    """带数字时优先生成 set_level，即使句子里也有"调高"。"""
    command = CommandParser().parse("调高灯光到 80", source="voice")

    assert command is not None
    assert command.action == "set_level"
    assert command.level == 80


def test_number_alone_without_device_returns_none():
    """只有数字没有设备 → 不下发指令。"""
    assert CommandParser().parse("80", source="voice") is None
    assert CommandParser().parse("调到80度", source="voice") is None


def test_parse_set_level_with_punctuation():
    """混合空格、标点照样正确。"""
    command = CommandParser().parse("请把空调，调到26度！", source="voice")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "set_level"
    assert command.level == 26


# -------------------------------------------------------------------- 定时短语
def test_parse_delay_minutes_arabic():
    """10分钟后关灯 → light turn_off，delay 600 秒。"""
    command = CommandParser().parse("10分钟后关灯", source="voice")

    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_off"
    assert command.delay_seconds == 600


def test_parse_delay_seconds_chinese():
    """三秒后打开灯光 → light turn_on，delay 3 秒。"""
    command = CommandParser().parse("三秒后打开灯光", source="voice")

    assert command is not None
    assert command.device == "light"
    assert command.action == "turn_on"
    assert command.delay_seconds == 3


def test_parse_delay_scene():
    """30分钟后睡眠模式 → scene sleep，delay 1800 秒。"""
    command = CommandParser().parse("30分钟后睡眠模式", source="voice")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "sleep"
    assert command.delay_seconds == 1800


def test_parse_delay_with_guo_prefix():
    """过5分钟全部关闭 → scene all_off，delay 300 秒。"""
    command = CommandParser().parse("过5分钟全部关闭", source="voice")

    assert command is not None
    assert command.type == "scene"
    assert command.scene_id == "all_off"
    assert command.delay_seconds == 300


def test_parse_delay_with_set_level():
    """1小时后空调26度 → ac set_level 26，delay 3600 秒。"""
    command = CommandParser().parse("1小时后空调26度", source="voice")

    assert command is not None
    assert command.device == "ac"
    assert command.action == "set_level"
    assert command.level == 26
    assert command.delay_seconds == 3600


def test_no_delay_when_no_time_unit():
    """普通指令不应被误判为定时（delay 为 None）。"""
    command = CommandParser().parse("打开灯光", source="voice")

    assert command is not None
    assert command.delay_seconds is None


def test_number_without_time_keyword_is_not_delay():
    """空调25度不含时间单位，应是 set_level 而非定时。"""
    command = CommandParser().parse("空调25度", source="voice")

    assert command is not None
    assert command.action == "set_level"
    assert command.level == 25
    assert command.delay_seconds is None


def test_delay_only_without_command_returns_none():
    """只说时间不说指令 → None。"""
    assert CommandParser().parse("10分钟后", source="voice") is None
