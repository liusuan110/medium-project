from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYCACHE = ROOT / ".pycache"
MPLCONFIG = ROOT / ".cache" / "matplotlib"

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG))


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    message: str


REQUIRED_MODULES = {
    "PySide6": "PySide6",
    "requests": "requests",
    "dotenv": "python-dotenv",
    "numpy": "numpy",
    "cv2": "opencv-python",
    "mediapipe": "mediapipe",
}


OPTIONAL_MODULES = {
    "pyaudio": "PyAudio（语音录音）",
    "vosk": "Vosk（离线语音识别，仅 ASR_BACKEND=vosk 时需要）",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Visual Voice Control development launcher")
    parser.add_argument("--check-only", action="store_true", help="only print diagnostics without starting GUI")
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ.setdefault("PYTHONPYCACHEPREFIX", str(PYCACHE))
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    checks = run_checks()
    for item in checks:
        prefix = "[OK]" if item.ok else "[WARN]"
        print(f"{prefix} {item.message}")

    fatal = [item for item in checks if not item.ok and item.message.startswith("缺少必需依赖")]
    if fatal:
        print("请先运行：python -m pip install -r requirements.txt")
        return 2

    if args.check_only:
        return 0

    from main import main as run_gui

    return run_gui()


def run_checks() -> list[CheckResult]:
    results: list[CheckResult] = [
        CheckResult(True, f"项目目录：{ROOT}"),
        CheckResult(True, f"Python：{sys.version.split()[0]} ({sys.executable})"),
    ]
    results.extend(_check_modules(REQUIRED_MODULES, required=True))
    results.extend(_check_modules(OPTIONAL_MODULES, required=False))
    results.extend(_check_mediapipe())
    results.extend(_check_runtime_config())
    return results


def _check_modules(modules: dict[str, str], required: bool) -> list[CheckResult]:
    results: list[CheckResult] = []
    for module_name, label in modules.items():
        if importlib.util.find_spec(module_name):
            results.append(CheckResult(True, f"依赖可用：{label}"))
        elif required:
            results.append(CheckResult(False, f"缺少必需依赖：{label}"))
        else:
            results.append(CheckResult(False, f"可选依赖未启用：{label}"))
    return results


def _check_runtime_config() -> list[CheckResult]:
    env_path = ROOT / ".env"
    results = [
        CheckResult(env_path.exists(), ".env 已存在" if env_path.exists() else ".env 不存在，将使用默认配置和手动演示模式"),
    ]

    from config.runtime import load_runtime_settings
    from voice.settings import load_baidu_settings

    runtime = load_runtime_settings()
    if runtime.asr_backend == "vosk":
        model = Path(runtime.vosk_model_path) if runtime.vosk_model_path else None
        results.append(CheckResult(bool(model and model.exists()), f"Vosk 模型路径：{runtime.vosk_model_path or '未配置'}"))
    else:
        baidu = load_baidu_settings()
        results.append(CheckResult(baidu.configured, "百度语音配置已填写" if baidu.configured else "百度语音配置未填写，语音云识别会降级为提示"))

    if runtime.gesture_backend in {"mediapipe", "mediapipe_tasks", "tasks"}:
        model = Path(runtime.gesture_model_path) if runtime.gesture_model_path else None
        results.append(CheckResult(bool(model and model.exists()), f"MediaPipe 手势模型路径：{runtime.gesture_model_path or '未配置'}"))

    results.append(CheckResult(True, f"摄像头编号：{runtime.camera_index}"))
    results.append(CheckResult(True, "麦克风/摄像头权限由系统弹窗授权；权限不足时 GUI 会保留手动演示"))
    return results


def _check_mediapipe() -> list[CheckResult]:
    try:
        import mediapipe as mp
    except Exception:
        return []
    version = getattr(mp, "__version__", "unknown")
    has_solutions = hasattr(mp, "solutions")
    return [
        CheckResult(True, f"MediaPipe 版本：{version}"),
        CheckResult(
            has_solutions,
            "MediaPipe solutions API 可用" if has_solutions else "MediaPipe solutions API 不可用，规则手势后端需要 hand_landmarker.task",
        ),
    ]


if __name__ == "__main__":
    raise SystemExit(main())
