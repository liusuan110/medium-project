"""设备控制器：把 Command 翻译为对 StateStore 的状态变更，并产出 ExecutionResult。

新增能力：
- 复合场景执行：当 command.type == "scene" 时，按 scenes.SCENES[scene_id].steps
  顺序构造子 Command 递归调用 execute()，把子结果聚合到 ExecutionResult.sub_results。
"""
from __future__ import annotations

from config.devices import DEVICE_RULES
from config.scenes import SCENES
from core.models import ActionType, Command, DeviceState, ExecutionResult
from core.state_store import StateStore


class DeviceController:
    def __init__(self, state_store: StateStore) -> None:
        self.state_store = state_store

    def execute(self, command: Command | None) -> ExecutionResult:
        if command is None:
            return ExecutionResult(False, None, "未识别到有效指令")

        if command.type == "scene":
            return self._execute_scene(command)

        return self._execute_single(command)

    # ------------------------------------------------------------------ scene
    def _execute_scene(self, command: Command) -> ExecutionResult:
        scene = SCENES.get(command.scene_id or "")
        if not scene:
            return ExecutionResult(False, command, f"未知场景：{command.scene_id}")

        sub_results: list[ExecutionResult] = []
        ok_all = True
        summaries: list[str] = []
        for device_id, action in scene["steps"]:
            sub_cmd = Command(
                raw_text=f"[场景:{scene['name']}] {action} {device_id}",
                type="device_control",
                device=device_id,
                action=action,  # type: ignore[arg-type]
                source=command.source,
                confidence=command.confidence,
            )
            sub_result = self._execute_single(sub_cmd)
            sub_results.append(sub_result)
            ok_all = ok_all and sub_result.ok
            if sub_result.ok and sub_result.device_state is not None:
                summaries.append(f"{sub_result.device_state.name}{self._action_text(action)}")

        message = f"已执行{scene['name']}：" + "、".join(summaries) if summaries else f"场景 {scene['name']} 未产生有效变更"
        return ExecutionResult(ok_all, command, message, None, tuple(sub_results))

    # ------------------------------------------------------------------ single
    def _execute_single(self, command: Command) -> ExecutionResult:
        state = self.state_store.get(command.device)
        if state is None:
            return ExecutionResult(False, command, f"未知设备：{command.device}")

        updated = self._apply_action(state, command)
        message = self._message(updated, command.action)
        result = ExecutionResult(True, command, message, updated)
        self.state_store.update(result)
        return result

    @staticmethod
    def _apply_action(state: DeviceState, command: Command) -> DeviceState:
        rules = DEVICE_RULES.get(state.device_id, {})
        min_level = int(rules.get("min_level", 0))
        max_level = int(rules.get("max_level", 100))
        step = int(rules.get("step", 10))
        default_on_level = int(rules.get("default_on_level", max(min_level, state.level)))

        if command.action == "turn_on":
            state.is_on = True
            if state.level <= min_level:
                state.level = default_on_level
        elif command.action == "turn_off":
            state.is_on = False
        elif command.action == "increase":
            state.is_on = True
            base = state.level if state.level > min_level else default_on_level - step
            state.level = min(max_level, base + step)
        elif command.action == "decrease":
            state.level = max(min_level, state.level - step)
            state.is_on = state.level > min_level or min_level > 0
        elif command.action == "set_level":
            target = command.level if command.level is not None else state.level
            state.level = max(min_level, min(max_level, int(target)))
            # 拖到最低档：风扇/灯/电视/窗帘视为关闭；空调因 min_level=16℃ 仍保持开启
            state.is_on = state.level > min_level or min_level > 0
        return state

    @staticmethod
    def _action_text(action: ActionType) -> str:
        return {
            "turn_on": "已打开",
            "turn_off": "已关闭",
            "increase": "已调高",
            "decrease": "已调低",
            "set_level": "已设置",
        }.get(action, "已更新")

    @staticmethod
    def _message(state: DeviceState, action: str) -> str:
        action_text = DeviceController._action_text(action)  # type: ignore[arg-type]
        unit = DEVICE_RULES.get(state.device_id, {}).get("unit", "")
        status = "开启" if state.is_on else "关闭"
        return f"{action_text}{state.name}，当前状态：{status}，档位/数值：{state.level}{unit}"
