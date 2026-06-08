from __future__ import annotations

import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

FILES = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "gesture_recognizer.task": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
}


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        target = MODELS / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[OK] 已存在：{target}")
            continue
        print(f"[GET] {url}")
        urllib.request.urlretrieve(url, target)
        print(f"[OK] 已下载：{target}")
    print("\n.env 建议配置：")
    print(f"GESTURE_BACKEND=rule")
    print(f"GESTURE_LANDMARKER_MODEL_PATH={MODELS / 'hand_landmarker.task'}")
    print(f"# 或使用官方手势分类模型：")
    print(f"GESTURE_BACKEND=mediapipe")
    print("GESTURE_ALLOW_TASKS=true")
    print(f"GESTURE_MODEL_PATH={MODELS / 'gesture_recognizer.task'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
