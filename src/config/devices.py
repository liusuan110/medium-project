"""设备元数据与边界规则。

每个设备字典字段说明：
- device_id   ：唯一标识，与 command_map.DEVICE_ALIASES 的键一致
- name        ：中文显示名（GUI 与日志）
- default_level    ：开机前的初始数值
- default_on_level ：从关闭→开启时的默认档位
- min_level / max_level / step ：数值边界与单步增减幅度
- unit        ：显示单位（仅 GUI 文本用）
- color       ：仿真画面与状态卡片主色
"""
from __future__ import annotations

DEFAULT_DEVICES = [
    {
        "device_id": "light",
        "name": "灯光",
        "default_level": 0,
        "default_on_level": 70,
        "min_level": 0,
        "max_level": 100,
        "step": 10,
        "unit": "%",
        "color": "#ffd166",
    },
    {
        "device_id": "ac",
        "name": "空调",
        "default_level": 26,
        "default_on_level": 26,
        "min_level": 16,
        "max_level": 30,
        "step": 1,
        "unit": "℃",
        "color": "#4dabf7",
    },
    {
        "device_id": "fan",
        "name": "风扇",
        "default_level": 0,
        "default_on_level": 2,
        "min_level": 0,
        "max_level": 3,
        "step": 1,
        "unit": "档",
        "color": "#63e6be",
    },
    # —— 新增设备 ——
    {
        "device_id": "curtain",
        "name": "窗帘",
        "default_level": 0,
        "default_on_level": 80,
        "min_level": 0,
        "max_level": 100,
        "step": 20,
        "unit": "%",
        "color": "#a78bfa",
    },
    {
        "device_id": "tv",
        "name": "电视",
        "default_level": 0,
        "default_on_level": 30,
        "min_level": 0,
        "max_level": 100,
        "step": 10,
        "unit": "%",
        "color": "#fb7185",
    },
]

DEVICE_RULES = {item["device_id"]: item for item in DEFAULT_DEVICES}
