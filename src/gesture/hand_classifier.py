"""Hand gesture classifier — 3D 角度 + 拇指距离 + 模式匹配（保守版）。

判定哲学：**"明显伸直"才判伸直，否则一律视为弯曲**。
旧版死区按角度中点平均切分，导致 130°-155° 之间的"半收回"手指会被判成
伸直（低置信度），叠加 stabilizer 平均后仍可能通过——表现为"明明手指
收回了却被识别成 finger_N"。

新策略：

1. **更严的伸直阈值**：非拇指 ≥ 160°（旧 155°）、拇指 ratio ≥ 0.50（旧 0.40）。
2. **更宽的弯曲阈值**：非拇指 ≤ 140°（旧 110°）、拇指 ratio ≤ 0.30。
3. **死区强偏向弯曲**：非拇指 140°-160°、拇指 0.30-0.50 之间，**默认判弯曲**；
   只有当 ``tip-to-wrist`` 距离比 MCP 远超 1.4 倍且角度 ≥ 150° 时才认定"虽然
   不够直，但确实伸出了"——这能保留"手指轻微弯曲但明显朝外"的极端姿态。
4. **3D 角度**：MediaPipe 给的 z 全程纳入计算，对摄像头视角不敏感。
5. **拇指距离法**：``dist(TIP, IndexMCP) / dist(Wrist, MiddleMCP)`` 比纯角度对
   "拇指内扣到掌心"的姿态更敏感。

输出 ``GestureResult.fingers`` 是 (拇, 食, 中, 无名, 小) 五元组，方便摄像头
预览画面叠加调试。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


# (mcp, pip, tip) indices for the four non-thumb fingers
_NONTHUMB = (
    (5, 6, 8),    # index
    (9, 10, 12),  # middle
    (13, 14, 16), # ring
    (17, 18, 20), # pinky
)
_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# Angle thresholds (degrees) for non-thumb fingers
_NONTHUMB_EXTENDED_DEG = 160.0
_NONTHUMB_BENT_DEG = 140.0
# 死区内"虽然角度不够直但显著伸出"的辅助判据
_REACH_RATIO_MIN = 1.4   # tip 到手腕距离需达到 mcp 的 1.4 倍
_REACH_ANGLE_MIN = 150.0 # 且角度至少这么大才认伸直

# Distance ratio thresholds for thumb (TIP→IndexMCP / palm_scale)
_THUMB_EXTENDED_RATIO = 0.50
_THUMB_BENT_RATIO = 0.30


# Specific 5-bit (thumb, index, middle, ring, pinky) patterns checked BEFORE
# the finger-count fallback. Lets users show distinctive shapes for richer
# control than just "how many fingers are up".
_GESTURE_PATTERNS = {
    (True,  False, False, False, False): "thumb_up",     # 👍 拇指
    (False, True,  True,  False, False): "victory",      # ✌️ 比耶
    (True,  False, False, False, True):  "call_me",      # 🤙 六手势
    (False, True,  False, False, True):  "rock",         # 🤘 摇滚
    (True,  True,  False, False, True):  "i_love_you",   # 🤟 I-love-you
}


@dataclass(frozen=True)
class GestureResult:
    label: str
    confidence: float
    source: str = "rule"
    fingers: tuple[bool, ...] = field(default_factory=tuple)


class HandGestureClassifier:
    """Classify gestures from MediaPipe hand landmarks.

    Pipeline: 拇指距离判定 → 4 指角度+距离辅助判定 → 模式匹配 → 数指头兜底。
    """

    def classify(self, landmarks, handedness: str | None = None) -> GestureResult | None:
        points = landmarks.landmark
        if len(points) < 21:
            return None

        wrist = points[0]
        thumb_ext, thumb_conf = _thumb_state(points)

        finger_results: list[tuple[bool, float]] = []
        for mcp, pip, tip in _NONTHUMB:
            finger_results.append(
                _nonthumb_state(points[mcp], points[pip], points[tip], wrist)
            )

        flags: tuple[bool, ...] = (thumb_ext, *(s[0] for s in finger_results))
        confidences = (thumb_conf, *(s[1] for s in finger_results))
        overall = round(min(confidences), 2)

        # 1) 模式优先
        label = _GESTURE_PATTERNS.get(flags)
        if label is not None:
            # 仅拇指伸出时，用拇指指向区分 thumb_up / thumb_down
            # （规则后端只看"哪根伸直"，需额外用方向信息区分朝上 / 朝下）
            if label == "thumb_up":
                label = _thumb_direction(points)
            # 食指+中指：用张开度区分 ✌️比耶（张成 V）与 2 指并拢
            elif label == "victory":
                label = _victory_or_two(points)
            return GestureResult(label, overall, fingers=flags)

        # 2) 退化到伸直手指数
        count = sum(flags)
        if 1 <= count <= 5:
            return GestureResult(f"finger_{count}", overall, fingers=flags)
        if count == 0:
            return GestureResult("fist", overall, fingers=flags)
        return None


# 食指/中指张开度阈值：指尖间距 ÷ 掌宽 ≥ 该值视为 V 形（比耶），否则视为并拢（2 指）
_VICTORY_SPREAD_RATIO = 0.55


def _victory_or_two(points) -> str:
    """食指+中指同时伸出时，区分"✌️ 比耶"（张成 V）与"2 指并拢"。

    判据：食指尖(8) 与 中指尖(12) 的距离 ÷ 掌宽（食指根 5 → 小指根 17）。
    张开成 V 时指尖明显分开（比值大），并拢时指尖紧贴（比值小）。
    用掌宽归一化，使判断与手到摄像头的远近无关。
    """
    tip_gap = _dist_3d(points[8], points[12])
    palm_width = _dist_3d(points[5], points[17])
    if palm_width < 1e-6:
        return "victory"
    return "victory" if (tip_gap / palm_width) >= _VICTORY_SPREAD_RATIO else "finger_2"


# ---------------------------------------------------------------------------- 拇指朝向
def _thumb_direction(points) -> str:
    """仅拇指伸出时，判断拇指朝上还是朝下。

    用拇指尖（4）相对四指掌指关节（5/9/13/17）平均高度的上下位置判断：
    MediaPipe 图像坐标 y 向下增大 —— 拇指尖在指根上方（y 更小）→ 朝上；
    在指根下方（y 更大）→ 朝下。对手腕旋转、左右手都成立，因为比较的是
    拇指尖与"指根连线"的相对位置，而非绝对方向。
    """
    tip_y = points[4].y
    mcp_y = (points[5].y + points[9].y + points[13].y + points[17].y) / 4.0
    return "thumb_down" if tip_y > mcp_y else "thumb_up"


# ---------------------------------------------------------------------------- 拇指（距离法）
def _thumb_state(points) -> tuple[bool, float]:
    """通过 thumb TIP→IndexMCP 距离 ÷ 掌心尺度 判定拇指是否伸直。

    内扣（贴向掌心）时距离极小；伸直时相对掌心尺度较远。死区默认偏向弯曲。
    """
    tip = points[4]
    index_mcp = points[5]
    wrist = points[0]
    middle_mcp = points[9]

    palm_scale = _dist_3d(wrist, middle_mcp)
    if palm_scale < 1e-6:
        return False, 0.5
    ratio = _dist_3d(tip, index_mcp) / palm_scale

    if ratio >= _THUMB_EXTENDED_RATIO:
        margin = min(1.0, (ratio - _THUMB_EXTENDED_RATIO) / 0.40)
        return True, 0.7 + 0.3 * margin
    if ratio <= _THUMB_BENT_RATIO:
        margin = min(1.0, (_THUMB_BENT_RATIO - ratio) / max(_THUMB_BENT_RATIO, 1e-6))
        return False, 0.7 + 0.3 * margin
    # 死区：默认偏向弯曲，仅在接近伸直阈值时给中等置信度的"伸直"
    span = max(1e-6, _THUMB_EXTENDED_RATIO - _THUMB_BENT_RATIO)
    pos = (ratio - _THUMB_BENT_RATIO) / span  # 0..1
    if pos >= 0.85:
        return True, 0.6
    return False, 0.6


# ---------------------------------------------------------------------------- 非拇指（角度 + 距离辅助）
def _nonthumb_state(mcp, pip, tip, wrist) -> tuple[bool, float]:
    """对非拇指手指：先用 MCP-PIP-TIP 夹角主判定，死区再用 tip-to-wrist 距离辅助。"""
    angle = _angle_deg_3d(mcp, pip, tip)

    if angle >= _NONTHUMB_EXTENDED_DEG:
        margin = min(1.0, (angle - _NONTHUMB_EXTENDED_DEG) / max(1.0, 180.0 - _NONTHUMB_EXTENDED_DEG))
        return True, 0.7 + 0.3 * margin

    if angle <= _NONTHUMB_BENT_DEG:
        margin = min(1.0, (_NONTHUMB_BENT_DEG - angle) / max(1.0, _NONTHUMB_BENT_DEG))
        return False, 0.7 + 0.3 * margin

    # —— 死区：默认偏向弯曲 ——
    # 仅当 tip 到手腕距离显著超过 mcp 到手腕（说明确实伸出去了）且角度 ≥ 150°
    # 时，才接受"虽然不完全直但实质伸出"的判定。这能容纳指根有点弯但
    # 整根朝外的姿态（如"勾起的食指仍属伸出"）。
    mcp_dist = _dist_3d(mcp, wrist)
    tip_dist = _dist_3d(tip, wrist)
    if mcp_dist > 1e-6 and tip_dist / mcp_dist >= _REACH_RATIO_MIN and angle >= _REACH_ANGLE_MIN:
        return True, 0.6
    return False, 0.6


# ---------------------------------------------------------------------------- 几何工具
def _angle_deg_3d(a, b, c) -> float:
    """顶点 ``b`` 处 a-b-c 的 3D 夹角（度，0..180）。

    若 landmark 缺 ``z`` 属性（测试 mock），自动按 z=0 退化为 2D，结果与旧实现一致。
    """
    az = getattr(a, "z", 0.0)
    bz = getattr(b, "z", 0.0)
    cz = getattr(c, "z", 0.0)
    v1 = (a.x - b.x, a.y - b.y, az - bz)
    v2 = (c.x - b.x, c.y - b.y, cz - bz)
    n1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    n2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def _dist_3d(a, b) -> float:
    az = getattr(a, "z", 0.0)
    bz = getattr(b, "z", 0.0)
    dx = a.x - b.x
    dy = a.y - b.y
    dz = az - bz
    return math.sqrt(dx * dx + dy * dy + dz * dz)
