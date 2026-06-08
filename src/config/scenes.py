"""复合场景脚本：一条语音指令触发一组设备动作。

字段说明：
- name     ：中文场景名（用于日志显示）
- keywords ：匹配关键词列表，CommandParser 优先匹配场景再退化到单设备
- steps    ：按顺序执行的 (device_id, action) 序列；action 复用 ActionType
"""
from __future__ import annotations

SCENES = {
    "home": {
        "name": "回家模式",
        "keywords": ["回家模式", "回家", "到家", "我回来了"],
        "steps": [
            ("light", "turn_on"),
            ("ac", "turn_on"),
            ("curtain", "turn_on"),
        ],
    },
    "sleep": {
        "name": "睡眠模式",
        "keywords": ["睡眠模式", "睡眠", "睡觉", "晚安"],
        "steps": [
            ("light", "turn_off"),
            ("ac", "turn_on"),
            ("curtain", "turn_off"),
            ("tv", "turn_off"),
        ],
    },
    "cinema": {
        "name": "影院模式",
        "keywords": ["影院模式", "影院", "看电影", "观影"],
        "steps": [
            ("light", "decrease"),
            ("curtain", "turn_off"),
            ("tv", "turn_on"),
        ],
    },
    "leave": {
        "name": "离家模式",
        "keywords": ["离家模式", "离家", "出门", "走了", "我出门了"],
        "steps": [
            ("light", "turn_off"),
            ("ac", "turn_off"),
            ("fan", "turn_off"),
            ("tv", "turn_off"),
            ("curtain", "turn_off"),
        ],
    },
    "all_off": {
        "name": "全部关闭",
        "keywords": ["全部关闭", "关闭所有", "都关了", "全部关", "全关", "一键关闭", "关闭全部"],
        "steps": [
            ("light", "turn_off"),
            ("ac", "turn_off"),
            ("fan", "turn_off"),
            ("curtain", "turn_off"),
            ("tv", "turn_off"),
        ],
    },
}
