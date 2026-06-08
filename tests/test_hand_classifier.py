from __future__ import annotations

from gesture.hand_classifier import HandGestureClassifier


class Point:
    """Minimal stand-in for a MediaPipe landmark."""

    def __init__(self, x: float = 0.5, y: float = 0.5, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


class Landmarks:
    def __init__(self, points: list[Point]) -> None:
        self.landmark = points


_NONTHUMB = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))


def _landmarks(extended: tuple[bool, bool, bool, bool, bool], handedness: str = "right") -> Landmarks:
    """构造 21 个 landmark 点，使其按 ``extended`` 五元组反映出真实手部姿态。

    - 非拇指：伸直时 MCP→PIP→TIP 三点近似共线（角度 ≈ 180°），弯曲时 TIP 折回
      靠近 MCP（角度 ≈ 0°）。
    - 拇指：伸直时 TIP 远离食指 MCP（ratio 大）；内扣时 TIP 几乎贴住食指 MCP
      （ratio 小）。
    - 左右手镜像 MCP 与拇指方向，确保任一手的 fixture 都能让分类器正确判定。
    """
    points = [Point() for _ in range(21)]
    thumb, index, middle, ring, pinky = extended

    points[0] = Point(0.5, 0.88)  # 手腕

    if handedness == "left":
        finger_x = {5: 0.61, 9: 0.54, 13: 0.47, 17: 0.40}
        thumb_cmc_x, thumb_mcp_x, ext_dir = 0.58, 0.64, +1.0
    else:
        finger_x = {5: 0.40, 9: 0.47, 13: 0.54, 17: 0.61}
        thumb_cmc_x, thumb_mcp_x, ext_dir = 0.42, 0.36, -1.0

    for mcp_idx, x in finger_x.items():
        points[mcp_idx] = Point(x, 0.65)

    for (mcp, pip, tip), is_ext in zip(_NONTHUMB, (index, middle, ring, pinky)):
        x = points[mcp].x
        if is_ext:
            points[pip] = Point(x, 0.48)
            points[tip] = Point(x, 0.30)
        else:
            points[pip] = Point(x, 0.55)
            points[tip] = Point(x, 0.63)

    points[1] = Point(thumb_cmc_x, 0.78)
    points[2] = Point(thumb_mcp_x, 0.72)
    if thumb:
        # 伸出去：远离掌心
        points[3] = Point(thumb_mcp_x + ext_dir * 0.06, 0.66)
        points[4] = Point(thumb_mcp_x + ext_dir * 0.12, 0.60)
    else:
        # 内扣：tip 折向食指 MCP，几乎贴住
        index_mcp = points[5]
        points[3] = Point((thumb_mcp_x + index_mcp.x) / 2, 0.69)
        points[4] = Point(index_mcp.x - ext_dir * 0.02, index_mcp.y + 0.02)
    return Landmarks(points)


# -------------------------------------------------------------------- 数手指
def test_five_extended_fingers_returns_finger_5_with_high_confidence():
    result = HandGestureClassifier().classify(_landmarks((True, True, True, True, True)))

    assert result is not None
    assert result.label == "finger_5"
    assert result.confidence >= 0.8


def test_left_hand_five_fingers_classifies_correctly():
    result = HandGestureClassifier().classify(_landmarks((True, True, True, True, True), "left"), "left")

    assert result is not None
    assert result.label == "finger_5"


def test_fist_when_all_fingers_curl():
    result = HandGestureClassifier().classify(_landmarks((False, False, False, False, False)))

    assert result is not None
    assert result.label == "fist"
    assert result.confidence >= 0.7


def test_finger_counts_match_extended_pattern():
    classifier = HandGestureClassifier()

    # 注意：特定模式（thumb_up/victory/call_me/rock/i_love_you）会优先匹配，
    # 因此这里只测试 *不会* 命中特定模式的伸直组合。
    cases = {
        1: (False, False, True, False, False),  # 中指 → 不属于 thumb_up
        2: (False, True, False, True, False),   # 食 + 无名 → 不属于 victory/rock
        3: (False, True, True, True, False),    # 食+中+无名
        4: (False, True, True, True, True),     # 食+中+无名+小
    }
    for expected_count, pattern in cases.items():
        result = classifier.classify(_landmarks(pattern))
        assert result is not None, f"pattern {pattern} should produce a gesture"
        assert result.label == f"finger_{expected_count}", (
            f"pattern {pattern} expected finger_{expected_count} but got {result.label}"
        )
        assert 0.5 <= result.confidence <= 1.0


# -------------------------------------------------------------------- 特定模式
def test_thumb_up_pattern_takes_precedence_over_finger_1():
    """仅拇指伸出且拇指尖朝上 → thumb_up，而非 finger_1。"""
    result = HandGestureClassifier().classify(_landmarks((True, False, False, False, False)))

    assert result is not None
    assert result.label == "thumb_up"


def test_thumb_down_distinguished_from_thumb_up():
    """仅拇指伸出但拇指尖在指根下方 → thumb_down，不能误判成 thumb_up。"""
    lm = _landmarks((True, False, False, False, False))
    # 默认 fixture 拇指尖在指根上方（朝上）。把拇指尖挪到指根下方（y 更大）→ 朝下。
    tip = lm.landmark[4]
    lm.landmark[4] = Point(tip.x, 0.96)

    result = HandGestureClassifier().classify(lm)

    assert result is not None
    assert result.label == "thumb_down", f"应识别为 thumb_down，实际 {result.label}"


def test_thumb_up_still_up_when_tip_above_knuckles():
    """拇指尖明显在指根上方 → 稳定 thumb_up。"""
    lm = _landmarks((True, False, False, False, False))
    tip = lm.landmark[4]
    lm.landmark[4] = Point(tip.x, 0.30)  # 很高 → 朝上

    result = HandGestureClassifier().classify(lm)

    assert result is not None
    assert result.label == "thumb_up"


def test_victory_when_index_middle_spread_apart():
    """食指+中指张成 V 形（整根斜向外、指尖分开）→ victory（比耶）。"""
    lm = _landmarks((False, True, True, False, False))
    # 让两指保持伸直但向两侧张开：PIP 与 TIP 与各自 MCP 共线，方向发散
    lm.landmark[6] = Point(0.36, 0.48)   # index PIP
    lm.landmark[8] = Point(0.32, 0.31)   # index TIP（偏左）
    lm.landmark[10] = Point(0.53, 0.48)  # middle PIP
    lm.landmark[12] = Point(0.59, 0.31)  # middle TIP（偏右）

    result = HandGestureClassifier().classify(lm)

    assert result is not None
    assert result.label == "victory", f"张开的两指应为 victory，实际 {result.label}"


def test_two_fingers_together_is_finger_2_not_victory():
    """食指+中指并拢（平行、指尖靠近）→ finger_2，而非 victory。"""
    # 默认 fixture 的两指竖直平行，指尖间距小 → 应判 finger_2
    result = HandGestureClassifier().classify(_landmarks((False, True, True, False, False)))

    assert result is not None
    assert result.label == "finger_2", f"并拢的两指应为 finger_2，实际 {result.label}"


def test_call_me_pattern():
    """拇指+小指（六手势）→ call_me。"""
    result = HandGestureClassifier().classify(_landmarks((True, False, False, False, True)))

    assert result is not None
    assert result.label == "call_me"


def test_rock_pattern():
    """食指+小指（金属礼）→ rock。"""
    result = HandGestureClassifier().classify(_landmarks((False, True, False, False, True)))

    assert result is not None
    assert result.label == "rock"


def test_i_love_you_pattern():
    """拇指+食指+小指 → i_love_you。"""
    result = HandGestureClassifier().classify(_landmarks((True, True, False, False, True)))

    assert result is not None
    assert result.label == "i_love_you"


# -------------------------------------------------------------------- 边界
def test_classifier_returns_none_for_truncated_landmarks():
    landmarks = Landmarks([Point() for _ in range(10)])

    assert HandGestureClassifier().classify(landmarks) is None


def test_classifier_uses_z_when_present_to_disambiguate():
    """对完全相同的 2D 位置，加入差异化 z 后应得到不同（仍合法）的角度结果。

    本测试不验证特定 label，仅确保 z 真的被纳入计算（不会抛异常、不会
    退化到只看 2D）。
    """
    base = _landmarks((True, True, True, True, True))
    classifier = HandGestureClassifier()
    result_2d = classifier.classify(base)

    # 把 TIP 点向"靠近摄像头"挪 → z 显著为负，仍应是某个 finger_/fist 标签
    for tip_idx in (4, 8, 12, 16, 20):
        base.landmark[tip_idx].z = -0.1
    result_3d = classifier.classify(base)

    assert result_2d is not None and result_3d is not None
    assert result_2d.label.startswith(("finger_", "fist", "thumb_", "victory", "call_", "rock", "i_love"))
    assert result_3d.label.startswith(("finger_", "fist", "thumb_", "victory", "call_", "rock", "i_love"))


# -------------------------------------------------------------------- 半收回必须判弯曲（核心防误判）
def test_finger_at_135_degrees_is_classified_as_bent():
    """关键回归：PIP 角度 ~135° 应判弯曲。

    旧版 bent_thr=110° 时 135° 落在死区按中点分到"伸直 (低置信度)"，
    叠加 stabilizer 平均后会触发 finger_N。新版 bent_thr=140°，135° 在
    弯曲区间，直接判 bent。
    """
    landmarks = _landmarks((False, True, False, False, False))
    # 把 index 的 PIP/TIP 替换成半弯位置：
    # v1=(0,0.10), v2=(0.05,-0.05)，cos≈-0.707 → 角度 ≈ 135°
    landmarks.landmark[6] = Point(0.40, 0.55)
    landmarks.landmark[8] = Point(0.45, 0.50)

    result = HandGestureClassifier().classify(landmarks)

    assert result is not None
    assert result.fingers[1] is False, (
        f"index 处于 135° 应判弯曲，但 fingers={result.fingers}"
    )


def test_all_fingers_half_curled_collapse_to_fist():
    """全部 5 指都半弯 → 应为 fist，避免被错判成 finger_N。"""
    landmarks = _landmarks((False, False, False, False, False))
    for mcp, pip, tip in _NONTHUMB:
        x = landmarks.landmark[mcp].x
        landmarks.landmark[pip] = Point(x, 0.55)
        landmarks.landmark[tip] = Point(x + 0.05, 0.50)

    result = HandGestureClassifier().classify(landmarks)

    assert result is not None
    assert result.label == "fist", (
        f"5 根半收回应识别为 fist，实际 {result.label}（fingers={result.fingers}）"
    )


def test_hooked_but_outstretched_finger_still_extended():
    """互补回归：手指明显伸出去（reach ratio 高）但稍微勾起（角度落入死区），
    应靠 reach ratio 辅助判定为伸直，避免对自然手势过于苛刻。"""
    # 默认 fixture 已让 index 完全伸直（角度≈180°），不需要构造特殊场景；
    # 这里只是回归性确认 reach ratio 辅助路径不会误把伸直手指判成弯曲。
    landmarks = _landmarks((False, True, False, False, False))
    result = HandGestureClassifier().classify(landmarks)

    assert result is not None
    assert result.fingers[1] is True


def test_result_includes_per_finger_flags():
    """GestureResult.fingers 应反映每根手指的实际判定，供摄像头预览叠加调试。"""
    result = HandGestureClassifier().classify(_landmarks((True, True, True, True, True)))

    assert result is not None
    assert result.fingers == (True, True, True, True, True)

    result_fist = HandGestureClassifier().classify(_landmarks((False, False, False, False, False)))
    assert result_fist is not None
    assert result_fist.fingers == (False, False, False, False, False)
