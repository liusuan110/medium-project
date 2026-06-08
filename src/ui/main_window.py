"""主窗口与可视化仿真画布。

GUI 升级要点：
- RoomCanvas 改为带动画的房间俯视/正视图：地板、墙面、灯光呼吸 halo、空调出风波纹、
  风扇旋转扇叶、窗帘拉开动画、电视开机彩条/雪花。
- QTimer 30fps 驱动重绘，未启动设备不消耗 paint 时间。
- 顶部新增场景按钮组（回家 / 睡眠 / 影院 / 离家）。
- 设备卡片增加柔和阴影；色板升级为深蓝/琥珀/翡翠。
"""
from __future__ import annotations

import math
import random
import sys
import time

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config.devices import DEVICE_RULES

from auth.enrollment_worker import VoiceprintEnrollmentWorker
from auth.factory import create_voiceprint_authorizer
from config.runtime import load_runtime_settings
from core.command_parser import CommandParser
from core.device_controller import DeviceController
from core.models import Command, DeviceState, ExecutionResult, now_iso
from core.scheduler import Scheduler
from core.state_store import StateStore
from gesture.backends import available_gesture_backends
from gesture.gesture_worker import GestureWorker
from voice.backends import available_asr_backends
from voice.voice_worker import VoiceWorker

# 跨平台字体兜底：macOS 无 "Microsoft YaHei"，回退到系统默认会变成英文 Helvetica，中文糊。
# Linux 同理 "Microsoft YaHei" 大概率缺失，优先用思源 / Noto 系。
if sys.platform == "darwin":
    _FONT_UI = "PingFang SC"
    _FONT_MONO = "Menlo"
elif sys.platform.startswith("win"):
    _FONT_UI = "Microsoft YaHei"
    _FONT_MONO = "Consolas"
else:
    _FONT_UI = "Noto Sans CJK SC"
    _FONT_MONO = "DejaVu Sans Mono"


# 设备图标（emoji）—— Win/macOS 系统字体都能渲染，给卡片增加视觉锚点
DEVICE_ICONS = {
    "light":   "💡",
    "ac":      "❄️",
    "fan":     "🌀",
    "curtain": "🪟",
    "tv":      "📺",
}


# 定时目标：直接复用指令文本，由 CommandParser 解析为 Command
TIMER_TARGETS = [
    "全部关闭", "睡眠模式", "回家模式", "离家模式",
    "关闭灯光", "打开灯光", "关闭空调", "关闭风扇", "关闭电视",
]
# 定时时长预设：(显示文本, 秒数)。含 10 秒便于现场快速演示。
TIMER_DELAYS = [
    ("10 秒", 10), ("1 分钟", 60), ("5 分钟", 300),
    ("10 分钟", 600), ("30 分钟", 1800), ("60 分钟", 3600),
]


def _fmt_mmss(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def _fmt_delay(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600} 小时"
    if s >= 60:
        return f"{s // 60} 分钟"
    return f"{s} 秒"


# 第三元素：QPushButton 的 objectName，控制样式（"全部关闭"用红色以示区分）
SCENE_BUTTONS = [
    ("回家模式", "回家模式", "sceneButton"),
    ("睡眠模式", "睡眠模式", "sceneButton"),
    ("影院模式", "影院模式", "sceneButton"),
    ("离家模式", "离家模式", "sceneButton"),
    ("全部关闭", "全部关闭", "offButton"),
]
GESTURE_NAMES = {
    # —— 数指头（fallback）——
    "finger_1": "1 指：打开灯光",
    "finger_2": "2 指：关闭灯光",
    "finger_3": "3 指：打开风扇",
    "finger_4": "4 指：关闭空调",
    "finger_5": "5 指：回家模式",
    "fist":     "拳头：全部关闭",
    # —— 特定模式 ——
    "thumb_up":    "👍 拇指：调高亮度",
    "thumb_down":  "👎 拇指向下：调低亮度",
    "victory":     "✌️ 比耶：打开窗帘",
    "call_me":     "🤙 六手势：打开电视",
    "rock":        "🤘 摇滚：影院模式",
    "i_love_you":  "🤟 ILY：睡眠模式",
}


def _make_separator() -> QFrame:
    """工具栏分组的垂直细线分隔条。"""
    sep = QFrame()
    sep.setObjectName("toolbarSeparator")
    sep.setFrameShape(QFrame.VLine)
    sep.setFrameShadow(QFrame.Plain)
    sep.setFixedWidth(1)
    return sep


class RoomCanvas(QWidget):
    """带动画的仿真房间画布。"""

    def __init__(self, store: StateStore) -> None:
        super().__init__()
        self.store = store
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # 30 fps 动画相位
        self.phase = 0.0
        self._fan_angle = 0.0
        self._tv_noise_seed = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 fps

    def _tick(self) -> None:
        self.phase += 0.08
        if self.phase > 1e6:
            self.phase = 0.0
        # 风扇按当前档位决定转速
        fan = self.store.get("fan")
        if fan and fan.is_on:
            self._fan_angle = (self._fan_angle + 4.0 + 6.0 * fan.level) % 360.0
        self._tv_noise_seed = (self._tv_noise_seed + 1) % 1024
        self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        self._draw_background(painter)

        devices = {item.device_id: item for item in self.store.list_devices()}
        # 注意绘制顺序：先窗帘 / 电视（背景元素），再灯/空调/风扇（前景）
        self._draw_window_with_curtain(painter, devices.get("curtain"))
        self._draw_tv(painter, devices.get("tv"))
        self._draw_ac(painter, devices.get("ac"))
        self._draw_light(painter, devices.get("light"))
        self._draw_fan(painter, devices.get("fan"))
        painter.end()

    # ------------------------------------------------------------------ scene
    def _draw_background(self, painter: QPainter) -> None:
        w, h = self.width(), self.height()
        # 墙面渐变
        wall = QLinearGradient(0, 0, 0, h * 0.66)
        wall.setColorAt(0.0, QColor("#243049"))
        wall.setColorAt(1.0, QColor("#3a4a6b"))
        painter.fillRect(0, 0, w, int(h * 0.66), QBrush(wall))
        # 地板
        floor = QLinearGradient(0, h * 0.66, 0, h)
        floor.setColorAt(0.0, QColor("#6b4f3b"))
        floor.setColorAt(1.0, QColor("#3d2c20"))
        painter.fillRect(0, int(h * 0.66), w, int(h * 0.34), QBrush(floor))
        # 地板纹理（横线）
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1))
        for y in range(int(h * 0.66) + 12, h, 18):
            painter.drawLine(8, y, w - 8, y)
        # 踢脚线
        painter.setPen(QPen(QColor("#1a1f2c"), 3))
        painter.drawLine(0, int(h * 0.66), w, int(h * 0.66))

    # ------------------------------------------------------------------ light
    def _draw_light(self, painter: QPainter, state: DeviceState | None) -> None:
        if state is None:
            return
        cx = self.width() // 2
        ceiling = 16
        # 吊线
        painter.setPen(QPen(QColor("#c0c4cc"), 2))
        painter.drawLine(cx, ceiling, cx, ceiling + 36)
        if state.is_on:
            # 呼吸 halo
            breath = 1.0 + 0.18 * math.sin(self.phase * 1.6)
            radius = int((90 + state.level * 1.6) * breath)
            grad = QRadialGradient(cx, ceiling + 80, radius)
            warm = QColor(state.color)
            grad.setColorAt(0.0, QColor(warm.red(), warm.green(), warm.blue(), 220))
            grad.setColorAt(0.6, QColor(warm.red(), warm.green(), warm.blue(), 70))
            grad.setColorAt(1.0, QColor(warm.red(), warm.green(), warm.blue(), 0))
            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(cx - radius, ceiling + 80 - radius, radius * 2, radius * 2)
        # 灯罩
        bulb_color = QColor(state.color if state.is_on else "#9aa1ad")
        painter.setBrush(bulb_color)
        painter.setPen(QPen(QColor("#1a1f2c"), 2))
        painter.drawEllipse(cx - 38, ceiling + 36, 76, 56)
        # 文字
        painter.setPen(QColor("#f1f5f9"))
        painter.setFont(QFont(_FONT_UI, 10, QFont.Bold))
        painter.drawText(cx - 60, ceiling + 102, 120, 22, Qt.AlignCenter, f"灯光 {state.level}%")

    # ------------------------------------------------------------------ ac
    def _draw_ac(self, painter: QPainter, state: DeviceState | None) -> None:
        if state is None:
            return
        x, y, w_, h_ = 56, 96, 170, 60
        body = QLinearGradient(x, y, x, y + h_)
        body.setColorAt(0.0, QColor("#ffffff" if state.is_on else "#dde4ee"))
        body.setColorAt(1.0, QColor("#cfd8e3"))
        painter.setBrush(QBrush(body))
        painter.setPen(QPen(QColor("#2c3e50"), 2))
        painter.drawRoundedRect(x, y, w_, h_, 10, 10)
        # 出风格栅
        painter.setPen(QPen(QColor("#9aa5b1"), 1))
        for i in range(6):
            painter.drawLine(x + 14, y + 18 + i * 6, x + w_ - 14, y + 18 + i * 6)
        # 数字温度
        painter.setPen(QColor("#1c7ed6" if state.is_on else "#6c757d"))
        painter.setFont(QFont(_FONT_MONO, 16, QFont.Bold))
        painter.drawText(x, y + h_ + 4, w_, 28, Qt.AlignCenter, f"{state.level} ℃")
        # 出风波纹
        if state.is_on:
            painter.setPen(QPen(QColor(77, 171, 247, 160), 2))
            for k in range(3):
                offset = (math.sin(self.phase * 1.8 + k) * 8) + 14 + k * 14
                painter.drawArc(x + 10, y + h_ + 24, w_ - 20, int(offset), 30 * 16, 120 * 16)
        # 标签
        painter.setPen(QColor("#f1f5f9"))
        painter.setFont(QFont(_FONT_UI, 9))
        painter.drawText(x, y - 22, w_, 18, Qt.AlignCenter, "壁挂式空调")

    # ------------------------------------------------------------------ fan
    def _draw_fan(self, painter: QPainter, state: DeviceState | None) -> None:
        if state is None:
            return
        cx = self.width() - 130
        cy = self.height() - 230
        radius = 56
        # 支架
        painter.setPen(QPen(QColor("#212529"), 4))
        painter.drawLine(cx, cy + radius, cx, cy + radius + 90)
        painter.drawLine(cx - 36, cy + radius + 90, cx + 36, cy + radius + 90)
        # 圆框
        painter.setBrush(QColor("#e9ecef" if state.is_on else "#ced4da"))
        painter.setPen(QPen(QColor("#212529"), 2))
        painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)
        # 扇叶（3 片，旋转角随档位）
        if state.is_on or self._fan_angle != 0:
            painter.save()
            painter.translate(cx, cy)
            painter.rotate(self._fan_angle)
            for i in range(3):
                painter.rotate(120)
                blade = QPainterPath()
                blade.moveTo(0, 0)
                blade.cubicTo(18, -6, 40, -22, 48, 0)
                blade.cubicTo(40, 22, 18, 6, 0, 0)
                color = QColor(state.color)
                color.setAlpha(220 if state.is_on else 90)
                painter.setBrush(color)
                painter.setPen(QPen(QColor("#0b7a55"), 1))
                painter.drawPath(blade)
            painter.restore()
        # 中心
        painter.setBrush(QColor("#212529"))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(cx - 6, cy - 6, 12, 12)
        # 文字
        painter.setPen(QColor("#f1f5f9"))
        painter.setFont(QFont(_FONT_UI, 10, QFont.Bold))
        painter.drawText(cx - 60, cy + radius + 96, 120, 22, Qt.AlignCenter, f"风扇 {state.level} 档")

    # ------------------------------------------------------------------ curtain
    def _draw_window_with_curtain(self, painter: QPainter, state: DeviceState | None) -> None:
        if state is None:
            return
        # 窗户框（左上角）
        x, y, w_, h_ = 270, 70, 200, 130
        painter.setBrush(QColor("#a3d2ff"))  # 窗外天空
        painter.setPen(QPen(QColor("#1a1f2c"), 3))
        painter.drawRect(x, y, w_, h_)
        painter.drawLine(x + w_ // 2, y, x + w_ // 2, y + h_)
        painter.drawLine(x, y + h_ // 2, x + w_, y + h_ // 2)
        # 窗帘：两片，level=拉开度（越大越分得开）
        open_pct = max(0, min(100, state.level)) / 100.0
        max_offset = w_ // 2 - 8
        offset = int(max_offset * open_pct)
        cloth_color = QColor("#a78bfa")
        painter.setBrush(cloth_color)
        painter.setPen(QPen(QColor("#5b3aaf"), 2))
        # 左帘
        painter.drawRect(x - 6, y - 6, max_offset - offset + 12, h_ + 12)
        # 右帘
        right_x = x + w_ // 2 + offset - 6
        right_w = max_offset - offset + 12
        painter.drawRect(right_x, y - 6, right_w, h_ + 12)
        # 帘头横杆
        painter.setBrush(QColor("#3a2966"))
        painter.drawRect(x - 12, y - 14, w_ + 24, 8)
        # 文字
        painter.setPen(QColor("#f1f5f9"))
        painter.setFont(QFont(_FONT_UI, 9, QFont.Bold))
        status = "开启" if state.is_on else "关闭"
        painter.drawText(x, y + h_ + 6, w_, 18, Qt.AlignCenter, f"窗帘 {status} {state.level}%")

    # ------------------------------------------------------------------ tv
    def _draw_tv(self, painter: QPainter, state: DeviceState | None) -> None:
        if state is None:
            return
        # 在地板上摆放
        x = 80
        y = self.height() - 200
        w_, h_ = 180, 110
        # 电视柜
        painter.setBrush(QColor("#3d2b1f"))
        painter.setPen(QPen(QColor("#1a1f2c"), 2))
        painter.drawRect(x - 18, y + h_ + 6, w_ + 36, 18)
        # 边框
        painter.setBrush(QColor("#0b0d12"))
        painter.drawRoundedRect(x, y, w_, h_, 8, 8)
        # 屏幕
        screen_x, screen_y = x + 8, y + 8
        screen_w, screen_h = w_ - 16, h_ - 16
        if state.is_on:
            # 彩条 + 雪花点（合成）
            colors = ["#ffffff", "#ffd166", "#06d6a0", "#118ab2", "#ef476f", "#8338ec"]
            band_w = screen_w // len(colors)
            for i, c in enumerate(colors):
                painter.fillRect(screen_x + i * band_w, screen_y, band_w, screen_h, QColor(c))
            # 雪花点（基于种子，避免每帧完全乱跳）
            random.seed(self._tv_noise_seed)
            painter.setPen(QPen(QColor(0, 0, 0, 80), 1))
            for _ in range(40):
                px = screen_x + random.randint(0, screen_w - 1)
                py = screen_y + random.randint(0, screen_h - 1)
                painter.drawPoint(px, py)
            # 音量条
            bar_w = int((screen_w - 20) * (state.level / 100.0))
            painter.fillRect(screen_x + 10, screen_y + screen_h - 10, screen_w - 20, 4, QColor(255, 255, 255, 90))
            painter.fillRect(screen_x + 10, screen_y + screen_h - 10, bar_w, 4, QColor("#fb7185"))
        else:
            painter.fillRect(screen_x, screen_y, screen_w, screen_h, QColor("#1f242d"))
            painter.setPen(QColor("#6c757d"))
            painter.setFont(QFont(_FONT_UI, 12))
            painter.drawText(screen_x, screen_y, screen_w, screen_h, Qt.AlignCenter, "TV OFF")
        # 文字
        painter.setPen(QColor("#f1f5f9"))
        painter.setFont(QFont(_FONT_UI, 9, QFont.Bold))
        status = "播放" if state.is_on else "待机"
        painter.drawText(x, y + h_ + 28, w_, 18, Qt.AlignCenter, f"电视 {status} 音量{state.level}%")


class SpectrumView(QWidget):
    """实时频谱条：自绘 N 个频带，30fps 攻击/衰减动画 + 峰值保持。

    数据来自 VoiceWorker.spectrum_ready（每个频带 0..1）。为让视觉与数据率解耦，
    本控件自带 30fps 定时器：``set_bands`` 只更新"目标值"，定时器负责把当前显示值
    平滑逼近目标（快攻击、慢衰减），并维护一个缓慢下落的峰值标记。说话停止后频谱
    会自然回落，而非瞬间消失。
    """

    def __init__(self, n_bands: int = 28) -> None:
        super().__init__()
        self.setObjectName("spectrumView")
        self._n = n_bands
        self._target = [0.0] * n_bands
        self._cur = [0.0] * n_bands
        self._peak = [0.0] * n_bands
        self.setMinimumHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(33)

    def set_bands(self, bands) -> None:
        if bands and len(bands) == self._n:
            self._target = [max(0.0, min(1.0, float(b))) for b in bands]

    def clear(self) -> None:
        self._target = [0.0] * self._n

    def _animate(self) -> None:
        for i in range(self._n):
            target, cur = self._target[i], self._cur[i]
            # 快攻击、慢衰减：上升迅速跟随，下降平滑回落
            cur += (target - cur) * (0.6 if target > cur else 0.2)
            self._cur[i] = cur
            # 峰值缓慢下落
            self._peak[i] = cur if cur >= self._peak[i] else max(0.0, self._peak[i] - 0.012)
        # 目标缓慢归零，使停止说话后频谱自然下落
        self._target = [t * 0.90 for t in self._target]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        # 背景
        painter.fillRect(0, 0, w, h, QColor("#0b1020"))

        gap = 2
        bar_w = max(1, (w - gap * (self._n + 1)) / self._n)
        baseline = h - 4
        usable = h - 12

        for i in range(self._n):
            x = gap + i * (bar_w + gap)
            val = self._cur[i]
            bar_h = max(1.0, val * usable)
            top = baseline - bar_h
            # 频带条用 绿→琥珀→红 纵向渐变
            grad = QLinearGradient(0, baseline, 0, baseline - usable)
            grad.setColorAt(0.0, QColor("#10b981"))
            grad.setColorAt(0.55, QColor("#f59e0b"))
            grad.setColorAt(1.0, QColor("#ef4444"))
            painter.fillRect(QRectF(x, top, bar_w, bar_h), QBrush(grad))
            # 峰值标记（细横线）
            peak_y = baseline - max(1.0, self._peak[i] * usable)
            painter.fillRect(QRectF(x, peak_y - 1, bar_w, 1.5), QColor(251, 191, 36, 200))
        painter.end()


class DeviceCard(QFrame):
    """带滑块和开关按钮的设备卡片。

    - 顶部：设备名 + 当前数值（含单位）
    - 中部：状态标签 + 横向滑块（范围由 DEVICE_RULES 决定，单步等于设备 step）
    - 底部：开/关 按钮 + 范围/步长提示

    用户操作：
    - 拖动滑块：发 ``level_changed(device_id, level)`` —— 仅在松手或点击轨道时触发，
      避免拖拽过程产生大量 Command 与日志。
    - 点击按钮：发 ``toggled(device_id)``，由 MainWindow 翻转开关。
    """

    toggled = Signal(str)
    level_changed = Signal(str, int)

    def __init__(self, state: DeviceState) -> None:
        super().__init__()
        self.device_id = state.device_id
        self.rules = DEVICE_RULES.get(state.device_id, {})
        self.unit = self.rules.get("unit", "")
        self._is_dragging = False

        self.setObjectName("deviceCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        # ---- 第 1 行：图标 + 名称（左）+ 数值（右）----
        header = QHBoxLayout()
        header.setSpacing(8)
        self.icon = QLabel(DEVICE_ICONS.get(state.device_id, "●"))
        self.icon.setObjectName("cardIcon")
        self.title = QLabel(state.name)
        self.title.setObjectName("cardTitle")
        self.value_label = QLabel()
        self.value_label.setObjectName("cardValue")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(self.icon)
        header.addWidget(self.title)
        header.addStretch(1)
        header.addWidget(self.value_label)
        layout.addLayout(header)

        # ---- 第 2 行：状态点 + 状态文字 ----
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.status_dot = QLabel("●")
        self.status_dot.setObjectName("cardStatusDot")
        self.status = QLabel()
        self.status.setObjectName("cardStatus")
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status)
        status_row.addStretch(1)
        layout.addLayout(status_row)

        # ---- 第 3 行：滑块 ----
        self.slider = QSlider(Qt.Horizontal)
        min_level = int(self.rules.get("min_level", 0))
        max_level = int(self.rules.get("max_level", 100))
        step = int(self.rules.get("step", 1))
        self.slider.setMinimum(min_level)
        self.slider.setMaximum(max_level)
        self.slider.setSingleStep(step)
        self.slider.setPageStep(step)
        self.slider.setValue(state.level)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_is_dragging", True))
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_value_changed)
        layout.addWidget(self.slider)

        # ---- 第 4 行：范围提示（左）+ 开/关按钮（右）----
        footer = QHBoxLayout()
        self.range_label = QLabel(f"{min_level}–{max_level}{self.unit} · 步长 {step}")
        self.range_label.setObjectName("cardHint")
        self.toggle_button = QPushButton()
        self.toggle_button.setObjectName("cardToggle")
        self.toggle_button.setCursor(Qt.PointingHandCursor)
        self.toggle_button.clicked.connect(lambda: self.toggled.emit(self.device_id))
        footer.addWidget(self.range_label)
        footer.addStretch(1)
        footer.addWidget(self.toggle_button)
        layout.addLayout(footer)

        # 给卡片一个最小高度，保证四行内容（图标行/状态行/滑块/底栏）始终放得下，
        # 窗口缩小也不会把文字挤成一条。
        self.setMinimumHeight(132)
        # 注：不使用 QGraphicsDropShadowEffect —— 它在窗口缩放重渲时会把 QLabel
        # 文字裁成一条（Qt 已知问题）。改用 QSS 边框/背景表达层次。

        self.update_state(state)

    # ------------------------------------------------------------------ refresh
    def update_state(self, state: DeviceState) -> None:
        self.status.setText("已开启" if state.is_on else "已关闭")
        self.value_label.setText(f"{state.level}{self.unit}")
        self.toggle_button.setText("关闭" if state.is_on else "打开")
        self.status_dot.setProperty("on", bool(state.is_on))
        # 同步滑块位置时屏蔽信号，避免又把自己派出去
        self.slider.blockSignals(True)
        self.slider.setValue(state.level)
        self.slider.blockSignals(False)
        # 动态属性 → QSS 让开启的卡片显眼（卡片自身 + 状态点都重渲）
        self.setProperty("isOn", bool(state.is_on))
        for widget in (self, self.status_dot):
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)

    # ------------------------------------------------------------------ slider
    def _on_value_changed(self, value: int) -> None:
        # 拖动中只刷新数值显示；不在拖动状态（点击轨道一次性跳值）直接派发
        self.value_label.setText(f"{value}{self.unit}")
        if not self._is_dragging:
            self.level_changed.emit(self.device_id, value)

    def _on_slider_released(self) -> None:
        self._is_dragging = False
        self.level_changed.emit(self.device_id, self.slider.value())


class MainWindow(QMainWindow):
    command_received = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("可视化智能语音交互控制系统")
        self.resize(1180, 720)
        # 窗口最小尺寸：放宽以便在小屏幕也能自由缩放
        self.setMinimumSize(880, 560)

        self.runtime_settings = load_runtime_settings()
        self.store = StateStore()
        self.parser = CommandParser()
        self.controller = DeviceController(self.store)
        self.voice_worker: VoiceWorker | None = None
        self.gesture_worker: GestureWorker | None = None
        self.enroll_worker: VoiceprintEnrollmentWorker | None = None
        self.cards: dict[str, DeviceCard] = {}
        # 定时调度器 + 每秒 tick
        self.scheduler = Scheduler()
        self._timer_chips: dict[int, QPushButton] = {}
        self.voiceprint, self._voiceprint_backend = create_voiceprint_authorizer(self.runtime_settings)

        self.canvas = RoomCanvas(self.store)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入测试指令，例如：打开灯光 / 回家模式")
        self.voice_label = QLabel("语音识别：未启动")
        self.partial_label = QLabel("")           # G4：实时部分识别（仅 Vosk 后端有效）
        self.partial_label.setObjectName("partialLabel")
        self.gesture_label = QLabel("手势识别：未启动")
        # G1：状态灯
        self.voice_state_dot = QLabel("●")
        self.voice_state_dot.setObjectName("voiceStateDot")
        self.voice_state_dot.setProperty("state", "idle")
        self.voice_state_text = QLabel("待机")
        self.voice_state_text.setObjectName("voiceStateText")
        # G2：电平表
        self.audio_meter = QProgressBar()
        self.audio_meter.setObjectName("audioMeter")
        self.audio_meter.setRange(0, 100)
        self.audio_meter.setValue(0)
        self.audio_meter.setTextVisible(False)
        self.audio_meter.setFixedHeight(8)
        self.audio_meter.setMinimumWidth(120)
        # K：实时频谱条
        self.spectrum_view = SpectrumView(n_bands=28)
        self.voice_backend_combo = QComboBox()
        self.gesture_backend_combo = QComboBox()
        self.preview_check = QCheckBox("摄像头预览")
        self.preview_check.setChecked(self.runtime_settings.show_camera_preview)
        self.camera_preview = QLabel()
        self.camera_preview.setObjectName("cameraPreview")
        # 用 minimumSize 而非 fixedSize，避免锁死整个窗口的最小宽度
        self.camera_preview.setMinimumSize(200, 150)
        self.camera_preview.setMaximumHeight(220)
        self.camera_preview.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.camera_preview.setAlignment(Qt.AlignCenter)
        self.camera_preview.setText("摄像头预览")
        self.camera_preview.setVisible(self.preview_check.isChecked())
        self.voiceprint_check = QCheckBox("声纹校验")
        self.voiceprint_check.setChecked(self.runtime_settings.voiceprint_enabled)
        self.voiceprint_check.setToolTip(
            "开启后语音监听前会用声纹模板校验说话人，未通过则不下发指令"
        )
        self.enroll_button = QPushButton("录入声纹")
        self.enroll_button.setToolTip(
            f"按提示朗读多段同样的短语（默认用户：{self.runtime_settings.voiceprint_user}）；段数越多越稳"
        )
        # 录制段数选择：段数越多，均值/方差/个性化半径估计越准
        self.enroll_count_combo = QComboBox()
        self.enroll_count_combo.setToolTip("声纹录制段数：越多越稳，但耗时越长")
        for n in (3, 5, 8, 10):
            self.enroll_count_combo.addItem(f"{n} 段", n)
        default_n = self.runtime_settings.voiceprint_enroll_samples
        idx = self.enroll_count_combo.findData(default_n)
        self.enroll_count_combo.setCurrentIndex(idx if idx >= 0 else 1)
        # 定时控件
        self.timer_target_combo = QComboBox()
        for text in TIMER_TARGETS:
            self.timer_target_combo.addItem(text)
        self.timer_delay_combo = QComboBox()
        for label, secs in TIMER_DELAYS:
            self.timer_delay_combo.addItem(label, secs)
        self.add_timer_button = QPushButton("添加定时")
        self.add_timer_button.setObjectName("timerAddButton")
        self.add_timer_button.setCursor(Qt.PointingHandCursor)

        self._build_ui()
        self._wire_events()
        self._apply_style()
        self.log("系统已启动，可手动输入或点击场景按钮验证完整控制链路")
        self.log(
            f"运行配置：语音后端={self.runtime_settings.asr_backend}，"
            f"手势后端={self.runtime_settings.gesture_backend}，摄像头={self.runtime_settings.camera_index}"
        )
        _vp_name = {"resemblyzer": "深度声纹 d-vector（Resemblyzer）", "mfcc": "MFCC+马氏距离"}.get(
            self._voiceprint_backend, self._voiceprint_backend
        )
        self.log(f"声纹后端：{_vp_name}（模型首次使用约需 10 余秒加载，已后台预热）")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(14)

        # ---- 顶部工具栏：按功能分组 [语音 | 手势 | 输入 | 开关 ] ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)
        self.voice_button = QPushButton("启动语音")
        self.gesture_button = QPushButton("启动手势")
        self.submit_button = QPushButton("执行指令")
        self._populate_backend_combos()

        toolbar.addWidget(self.voice_button)
        toolbar.addWidget(self.voice_backend_combo)
        toolbar.addWidget(_make_separator())
        toolbar.addWidget(self.gesture_button)
        toolbar.addWidget(self.gesture_backend_combo)
        toolbar.addWidget(_make_separator())
        toolbar.addWidget(self.input, 1)
        toolbar.addWidget(self.submit_button)
        toolbar.addWidget(_make_separator())
        toolbar.addWidget(self.enroll_button)
        toolbar.addWidget(self.enroll_count_combo)
        toolbar.addWidget(self.voiceprint_check)
        toolbar.addWidget(self.preview_check)
        outer.addLayout(toolbar)

        # ---- 场景按钮行 ----
        scene_bar = QHBoxLayout()
        scene_bar.setSpacing(8)
        scene_label = QLabel("场景")
        scene_label.setObjectName("sectionLabel")
        scene_bar.addWidget(scene_label)
        for label, cmd, object_name in SCENE_BUTTONS:
            btn = QPushButton(label)
            btn.setObjectName(object_name)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, t=cmd: self.run_demo_command(t))
            scene_bar.addWidget(btn)
        scene_bar.addStretch(1)
        outer.addLayout(scene_bar)

        # ---- 定时行：目标 + 时长 + 添加；右侧为待执行倒计时胶囊 ----
        timer_bar = QHBoxLayout()
        timer_bar.setSpacing(8)
        timer_title = QLabel("定时")
        timer_title.setObjectName("sectionLabel")
        timer_bar.addWidget(timer_title)
        timer_bar.addWidget(self.timer_target_combo)
        timer_bar.addWidget(self.timer_delay_combo)
        timer_bar.addWidget(self.add_timer_button)
        self.timers_row = QHBoxLayout()
        self.timers_row.setSpacing(6)
        self.timers_row.addStretch(1)
        timer_bar.addLayout(self.timers_row, 1)
        outer.addLayout(timer_bar)

        # ---- 内容区：左 Canvas 装饰外框 + 右 sidebar ----
        content = QHBoxLayout()
        content.setSpacing(14)

        canvas_frame = QFrame()
        canvas_frame.setObjectName("canvasFrame")
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(2, 2, 2, 2)
        canvas_layout.addWidget(self.canvas)
        content.addWidget(canvas_frame, 2)

        # 侧栏放进可滚动容器：窗口高度不足时整列滚动，而不是把内容挤裁掉
        side_container = QWidget()
        side_container.setObjectName("sideContainer")
        side = QVBoxLayout(side_container)
        side.setSpacing(10)
        side.setContentsMargins(0, 0, 8, 0)  # 右侧留出滚动条空间

        # 设备卡片网格
        devices_label = QLabel("设备")
        devices_label.setObjectName("sectionLabel")
        side.addWidget(devices_label)
        device_grid = QGridLayout()
        device_grid.setSpacing(10)
        for idx, state in enumerate(self.store.list_devices()):
            card = DeviceCard(state)
            card.toggled.connect(self.toggle_device)
            card.level_changed.connect(self.set_device_level)
            self.cards[state.device_id] = card
            device_grid.addWidget(card, idx // 2, idx % 2)
        side.addLayout(device_grid)

        # 状态分组：语音 / 手势 / 摄像头
        status_label = QLabel("状态")
        status_label.setObjectName("sectionLabel")
        side.addWidget(status_label)

        # G1+G2：语音状态行（状态灯 + 文本 + 电平表）
        voice_status_row = QHBoxLayout()
        voice_status_row.setSpacing(8)
        voice_status_row.addWidget(self.voice_state_dot)
        voice_status_row.addWidget(self.voice_state_text)
        voice_status_row.addWidget(self.audio_meter, 1)
        side.addLayout(voice_status_row)

        # K：实时频谱
        side.addWidget(self.spectrum_view)

        side.addWidget(self.voice_label)
        side.addWidget(self.partial_label)
        side.addWidget(self.gesture_label)
        side.addWidget(self.camera_preview)

        # 日志分组
        log_label = QLabel("操作日志")
        log_label.setObjectName("sectionLabel")
        side.addWidget(log_label)
        self.log_view.setMinimumHeight(120)
        side.addWidget(self.log_view, 1)

        side_scroll = QScrollArea()
        side_scroll.setObjectName("sideScroll")
        side_scroll.setWidget(side_container)
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setMinimumWidth(340)
        content.addWidget(side_scroll, 1)
        outer.addLayout(content, 1)

    def _populate_backend_combos(self) -> None:
        for key, label in available_asr_backends().items():
            self.voice_backend_combo.addItem(label, key)
        voice_index = self.voice_backend_combo.findData(self.runtime_settings.asr_backend)
        self.voice_backend_combo.setCurrentIndex(max(0, voice_index))

        for key, label in available_gesture_backends().items():
            self.gesture_backend_combo.addItem(label, key)
        gesture_index = self.gesture_backend_combo.findData(self.runtime_settings.gesture_backend)
        self.gesture_backend_combo.setCurrentIndex(max(0, gesture_index))

    def _wire_events(self) -> None:
        self.submit_button.clicked.connect(self.handle_manual_input)
        self.input.returnPressed.connect(self.handle_manual_input)
        self.voice_button.clicked.connect(self.toggle_voice)
        self.gesture_button.clicked.connect(self.toggle_gesture)
        self.command_received.connect(self.handle_command)
        self.preview_check.toggled.connect(self.camera_preview.setVisible)
        self.enroll_button.clicked.connect(self.start_voiceprint_enrollment)
        self.add_timer_button.clicked.connect(self._on_add_timer)
        # 每秒推进定时调度
        self._sched_qtimer = QTimer(self)
        self._sched_qtimer.timeout.connect(self._tick_schedules)
        self._sched_qtimer.start(1000)

    # ------------------------------------------------------------------ logic
    def run_demo_command(self, text: str) -> None:
        self.input.setText(text)
        self.handle_manual_input()

    def toggle_device(self, device_id: str) -> None:
        """点击卡片开关按钮：根据当前状态翻转开关。"""
        state = self.store.get(device_id)
        if state is None:
            return
        action = "turn_off" if state.is_on else "turn_on"
        command = Command(
            raw_text=f"[卡片开关] {state.name}",
            type="device_control",
            device=device_id,
            action=action,
            source="manual",
        )
        self.handle_command(command)

    def set_device_level(self, device_id: str, level: int) -> None:
        """拖动卡片滑块：发 set_level Command，由 DeviceController 做边界裁剪与 is_on 推导。"""
        state = self.store.get(device_id)
        if state is None:
            return
        command = Command(
            raw_text=f"[卡片滑块] {state.name} → {level}",
            type="device_control",
            device=device_id,
            action="set_level",
            source="manual",
            level=level,
        )
        self.handle_command(command)

    def handle_manual_input(self) -> None:
        text = self.input.text().strip()
        command = self.parser.parse(text, source="manual")
        self.input.clear()
        self.handle_command(command)

    def handle_command(self, command: Command | None) -> None:
        # 带定时的指令交给调度器，到点再执行
        if command is not None and command.delay_seconds:
            self.schedule_command(command, command.delay_seconds, command.raw_text or "定时任务")
            return
        self._execute_now(command)

    def _execute_now(self, command: Command | None) -> None:
        result = self.controller.execute(command)
        self._refresh_devices(result)
        self.log(result.message)

    # ------------------------------------------------------------------ 定时
    def _on_add_timer(self) -> None:
        text = self.timer_target_combo.currentText()
        seconds = int(self.timer_delay_combo.currentData())
        command = self.parser.parse(text, source="manual")
        if command is None:
            self.log(f"定时目标无法解析：{text}")
            return
        self.schedule_command(command, seconds, text)

    def schedule_command(self, command: Command, delay_seconds: float, label: str) -> None:
        now = time.monotonic()
        task = self.scheduler.add(command, delay_seconds, now, label)
        self._add_timer_chip(task, now)
        self.log(f"已设置定时：{_fmt_delay(delay_seconds)}后 → {label}")

    def _add_timer_chip(self, task, now: float) -> None:
        chip = QPushButton()
        chip.setObjectName("timerChip")
        chip.setCursor(Qt.PointingHandCursor)
        chip.setToolTip("点击取消该定时")
        chip.clicked.connect(lambda _checked=False, tid=task.task_id: self._cancel_timer(tid))
        self._timer_chips[task.task_id] = chip
        # 插到末尾 stretch 之前
        self.timers_row.insertWidget(self.timers_row.count() - 1, chip)
        self._update_chip(task, max(0.0, task.fire_at - now))

    def _update_chip(self, task, remaining: float) -> None:
        chip = self._timer_chips.get(task.task_id)
        if chip is not None:
            chip.setText(f"{task.label} · {_fmt_mmss(remaining)}  ✕")

    def _remove_chip(self, task_id: int) -> None:
        chip = self._timer_chips.pop(task_id, None)
        if chip is not None:
            self.timers_row.removeWidget(chip)
            chip.deleteLater()

    def _cancel_timer(self, task_id: int) -> None:
        if self.scheduler.cancel(task_id):
            self._remove_chip(task_id)
            self.log("已取消一个定时任务")

    def _tick_schedules(self) -> None:
        now = time.monotonic()
        for task in self.scheduler.due(now):
            self._remove_chip(task.task_id)
            self.log(f"⏰ 定时触发：{task.label}")
            self._execute_now(task.command)
        for task, remaining in self.scheduler.pending(now):
            self._update_chip(task, remaining)

    def _refresh_devices(self, result: ExecutionResult) -> None:
        for state in self.store.list_devices():
            if state.device_id in self.cards:
                self.cards[state.device_id].update_state(state)
        self.canvas.update()
        if result.command:
            if result.command.source == "voice":
                self.voice_label.setText(f"语音识别：{result.command.raw_text}")
            if result.command.source == "gesture":
                self.gesture_label.setText(f"手势识别：{result.command.raw_text}")

    # ------------------------------------------------------------------ workers
    def toggle_voice(self) -> None:
        if self.voice_worker and self.voice_worker.isRunning():
            self.voice_worker.stop()
            self.voice_button.setEnabled(False)
            return
        backend_name = str(self.voice_backend_combo.currentData())
        user = self.runtime_settings.voiceprint_user
        use_voiceprint = self.voiceprint_check.isChecked()
        if use_voiceprint and not self.voiceprint.has_template(user):
            self.log(f"声纹校验已勾选但用户 {user} 尚未录入模板，请先点击“录入声纹”")
            use_voiceprint = False
        self.voice_worker = VoiceWorker(
            backend_name=backend_name,
            settings=self.runtime_settings,
            voiceprint_authorizer=self.voiceprint if use_voiceprint else None,
            voiceprint_user=user if use_voiceprint else None,
        )
        self.voice_worker.command_detected.connect(self.command_received.emit)
        self.voice_worker.recognized.connect(self._on_voice_recognized)
        self.voice_worker.partial_recognized.connect(self._on_voice_partial)
        self.voice_worker.state_changed.connect(self._on_voice_state_changed)
        self.voice_worker.audio_level.connect(self._on_voice_level)
        self.voice_worker.spectrum_ready.connect(self.spectrum_view.set_bands)
        self.voice_worker.log.connect(self.log)
        self.voice_worker.finished.connect(self._voice_finished)
        self.voice_worker.start()
        self.voice_button.setText("停止语音")
        self.voice_button.setEnabled(True)

    def _voice_finished(self) -> None:
        self.voice_button.setText("启动语音")
        self.voice_button.setEnabled(True)
        if self.voice_label.text() == "语音识别：未启动":
            self.voice_label.setText("语音识别：已停止")
        self._on_voice_state_changed("idle")
        self.audio_meter.setValue(0)
        self.partial_label.setText("")
        self.spectrum_view.clear()

    # ------------------------------------------------------------------ voice signals (G1/G2/G4)
    _VOICE_STATE_LABELS = {
        "idle": "待机",
        "calibrating": "校准中",
        "listening": "聆听中",
        "speech": "录音中",
        "recognizing": "识别中",
        "error": "异常",
    }

    def _on_voice_recognized(self, text: str) -> None:
        self.voice_label.setText(f"语音识别：{text}")
        self.partial_label.setText("")

    def _on_voice_partial(self, text: str) -> None:
        # 流式中间结果：用浅色文字提示，最终识别后清空
        self.partial_label.setText(f"听到：{text}…" if text else "")

    def _on_voice_state_changed(self, state: str) -> None:
        label = self._VOICE_STATE_LABELS.get(state, state)
        self.voice_state_text.setText(label)
        # 通过动态属性切换 QSS 颜色
        self.voice_state_dot.setProperty("state", state)
        style = self.voice_state_dot.style()
        if style is not None:
            style.unpolish(self.voice_state_dot)
            style.polish(self.voice_state_dot)
        if state in ("idle", "error"):
            self.audio_meter.setValue(0)

    def _on_voice_level(self, level: float) -> None:
        self.audio_meter.setValue(int(level * 100))

    def toggle_gesture(self) -> None:
        if self.gesture_worker and self.gesture_worker.isRunning():
            self.gesture_worker.stop()
            self.gesture_button.setEnabled(False)
            return
        backend_name = str(self.gesture_backend_combo.currentData())
        self.gesture_worker = GestureWorker(backend_name=backend_name, settings=self.runtime_settings)
        self.gesture_worker.command_detected.connect(self.command_received.emit)
        self.gesture_worker.recognized.connect(
            lambda name: self.gesture_label.setText(f"手势识别：{GESTURE_NAMES.get(name, name)}")
        )
        self.gesture_worker.frame_ready.connect(self._update_camera_preview)
        self.gesture_worker.log.connect(self.log)
        self.gesture_worker.finished.connect(self._gesture_finished)
        self.gesture_worker.start()
        self.gesture_button.setText("停止手势")
        self.gesture_button.setEnabled(True)

    def _gesture_finished(self) -> None:
        self.gesture_button.setText("启动手势")
        self.gesture_button.setEnabled(True)
        if self.gesture_label.text() == "手势识别：未启动":
            self.gesture_label.setText("手势识别：已停止")

    def log(self, message: str) -> None:
        self.log_view.appendPlainText(f"[{now_iso()}] {message}")

    def _update_camera_preview(self, rgb_frame) -> None:
        if not self.preview_check.isChecked():
            return
        height, width, channels = rgb_frame.shape
        bytes_per_line = channels * width
        image = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.camera_preview.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.camera_preview.setPixmap(pixmap)

    # ------------------------------------------------------------------ voiceprint
    def start_voiceprint_enrollment(self) -> None:
        if self.enroll_worker and self.enroll_worker.isRunning():
            self.log("声纹录入正在进行中，请按提示完成")
            return
        if self.voice_worker and self.voice_worker.isRunning():
            self.log("请先停止语音监听再录入声纹（共用麦克风）")
            return
        user = self.runtime_settings.voiceprint_user
        sample_count = int(self.enroll_count_combo.currentData())
        self.enroll_worker = VoiceprintEnrollmentWorker(
            authorizer=self.voiceprint,
            user_id=user,
            sample_count=sample_count,
            sample_rate=self.runtime_settings.sample_rate,
            denoise=self.runtime_settings.denoise_enabled,
        )
        self.enroll_worker.progress.connect(self.log)
        self.enroll_worker.finished_ok.connect(self._enroll_done_ok)
        self.enroll_worker.finished_error.connect(self._enroll_done_error)
        self.enroll_worker.finished.connect(lambda: self.enroll_button.setEnabled(True))
        self.enroll_button.setEnabled(False)
        self.log(f"开始录入声纹（用户：{user}，共 {sample_count} 段），保持环境安静")
        self.enroll_worker.start()

    def _enroll_done_ok(self, template) -> None:
        self.log(
            f"声纹注册成功：用户 {template.user_id}（采集 {template.sample_count} 段语音），"
            f"现在勾选“声纹校验”再启动语音即可生效"
        )

    def _enroll_done_error(self, message: str) -> None:
        self.log(message)

    def closeEvent(self, event) -> None:  # noqa: N802
        # 先全部发停止信号（让各 worker 退出阻塞读），再统一 wait，避免串行 wait 拖长退出时间
        workers = [self.voice_worker, self.gesture_worker, self.enroll_worker]
        for worker in workers:
            if worker and worker.isRunning():
                try:
                    worker.stop()
                except Exception:
                    pass
        for worker in workers:
            if worker and worker.isRunning():
                if not worker.wait(3000):
                    # 摄像头/麦克风读阻塞时 wait 可能超时；用 terminate 兜底避免 Qt
                    # 在解构期间报 "Destroyed while thread is still running"
                    worker.terminate()
                    worker.wait(500)
        super().closeEvent(event)

    # ------------------------------------------------------------------ style
    def _apply_style(self) -> None:
        """统一的设计语言。

        配色思路：
        - 背景三档：#0a0f1c 主背景 / #161d2f 面板 / #1d2640 卡片
        - 主操作 #3b82f6（蓝）/ 加强 #f59e0b（琥珀，已开启 / 场景）/ 危险 #ef4444
        - 文字四档：#f8fafc / #e2e8f0 / #94a3b8 / #64748b
        - 圆角 8/12 px、阴影 20-24 px、间距 8/10/14 px
        """
        self.setStyleSheet(
            """
            /* ---------- 基础 ---------- */
            QMainWindow { background: #0a0f1c; }
            QWidget { color: #e2e8f0; }
            QLabel { color: #e2e8f0; font-size: 13px; }

            /* ---------- 通用按钮 ---------- */
            QPushButton {
                background: #3b82f6;
                color: white;
                border: 0;
                border-radius: 8px;
                padding: 8px 16px;
                font-weight: 600;
                font-size: 13px;
            }
            QPushButton:hover    { background: #60a5fa; }
            QPushButton:pressed  { background: #1d4ed8; }
            QPushButton:disabled { background: #1e293b; color: #475569; }

            /* 场景按钮（暖色） */
            QPushButton#sceneButton { background: #f59e0b; color: #1a1a1a; }
            QPushButton#sceneButton:hover   { background: #fbbf24; }
            QPushButton#sceneButton:pressed { background: #d97706; }

            /* 全部关闭（红） */
            QPushButton#offButton { background: #ef4444; }
            QPushButton#offButton:hover   { background: #f87171; }
            QPushButton#offButton:pressed { background: #dc2626; }

            /* 定时：添加按钮（青绿）+ 倒计时胶囊 */
            QPushButton#timerAddButton { background: #0ea5e9; }
            QPushButton#timerAddButton:hover { background: #38bdf8; }
            QPushButton#timerChip {
                background: #134e4a;
                color: #5eead4;
                border: 1px solid #0f766e;
                border-radius: 12px;
                padding: 4px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#timerChip:hover {
                background: #7f1d1d;
                color: #fecaca;
                border: 1px solid #b91c1c;
            }

            /* 卡片开关 */
            QPushButton#cardToggle {
                background: #334155;
                color: #e2e8f0;
                padding: 5px 18px;
                font-size: 12px;
                font-weight: 600;
                min-width: 64px;
                border-radius: 6px;
            }
            QPushButton#cardToggle:hover { background: #475569; }
            QFrame#deviceCard[isOn="true"] QPushButton#cardToggle {
                background: #f59e0b;
                color: #1a1a1a;
            }
            QFrame#deviceCard[isOn="true"] QPushButton#cardToggle:hover {
                background: #fbbf24;
            }

            /* ---------- 输入控件 ---------- */
            QLineEdit, QComboBox {
                border: 1px solid #2a3551;
                border-radius: 8px;
                padding: 7px 12px;
                background: #161d2f;
                color: #f8fafc;
                selection-background-color: #3b82f6;
                font-size: 13px;
            }
            QLineEdit:focus, QComboBox:focus { border: 1px solid #3b82f6; }
            QComboBox::drop-down { width: 22px; border: 0; }
            QComboBox::down-arrow { image: none; width: 0; height: 0; }
            QComboBox QAbstractItemView {
                background: #161d2f;
                border: 1px solid #2a3551;
                color: #f8fafc;
                selection-background-color: #3b82f6;
                selection-color: white;
                padding: 4px;
                outline: 0;
            }

            QPlainTextEdit {
                font-family: 'Consolas', 'Menlo', 'DejaVu Sans Mono', monospace;
                font-size: 11px;
                background: #0b1020;
                color: #cbd5e1;
                border: 1px solid #2a3551;
                border-radius: 8px;
                padding: 10px;
                selection-background-color: #3b82f6;
            }

            QLabel#cameraPreview {
                background: #0b1020;
                border: 1px solid #2a3551;
                border-radius: 8px;
                color: #64748b;
                font-size: 12px;
            }

            /* ---------- 设备卡片 ---------- */
            QFrame#deviceCard {
                background: #1d2640;
                border: 1px solid #2a3551;
                border-radius: 12px;
            }
            QFrame#deviceCard[isOn="true"] {
                border: 1px solid #f59e0b;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2a2520, stop:1 #20243d);
            }

            QLabel#cardIcon { font-size: 18px; padding: 0 2px; }
            QLabel#cardTitle {
                font-size: 14px;
                font-weight: 700;
                color: #f1f5f9;
            }
            QFrame#deviceCard[isOn="true"] QLabel#cardTitle { color: #fbbf24; }

            QLabel#cardValue {
                font-size: 18px;
                font-weight: 800;
                color: #94a3b8;
                font-family: 'Consolas', 'Menlo', monospace;
            }
            QFrame#deviceCard[isOn="true"] QLabel#cardValue { color: #fbbf24; }

            QLabel#cardStatus {
                color: #64748b;
                font-size: 11px;
            }
            QFrame#deviceCard[isOn="true"] QLabel#cardStatus { color: #cbd5e1; }

            QLabel#cardStatusDot { font-size: 10px; color: #475569; }
            QLabel#cardStatusDot[on="true"] { color: #10b981; }

            QLabel#cardHint {
                color: #475569;
                font-size: 10px;
                font-family: 'Consolas', 'Menlo', monospace;
            }

            /* ---------- 滑块 ---------- */
            QSlider::groove:horizontal {
                height: 4px;
                background: #2a3551;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f59e0b, stop:1 #fbbf24);
                border-radius: 2px;
            }
            QSlider::add-page:horizontal {
                background: #1a2238;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #fbbf24;
                width: 14px;
                margin: -6px 0;
                border-radius: 8px;
                border: 2px solid #0a0f1c;
            }
            QSlider::handle:horizontal:hover {
                background: #fde68a;
                width: 16px;
                margin: -7px 0;
                border-radius: 9px;
            }

            /* ---------- 状态灯 + 文本 ---------- */
            QLabel#voiceStateDot { font-size: 20px; padding: 0 4px; }
            QLabel#voiceStateDot[state="idle"]        { color: #475569; }
            QLabel#voiceStateDot[state="calibrating"] { color: #fbbf24; }
            QLabel#voiceStateDot[state="listening"]   { color: #38bdf8; }
            QLabel#voiceStateDot[state="speech"]      { color: #10b981; }
            QLabel#voiceStateDot[state="recognizing"] { color: #f97316; }
            QLabel#voiceStateDot[state="error"]       { color: #ef4444; }
            QLabel#voiceStateText {
                color: #e2e8f0;
                font-size: 12px;
                font-weight: 600;
                min-width: 64px;
                letter-spacing: 1px;
            }
            QLabel#partialLabel {
                color: #94a3b8;
                font-style: italic;
                font-size: 12px;
                padding-left: 4px;
            }

            /* ---------- 电平表 ---------- */
            QProgressBar#audioMeter {
                background: #0b1020;
                border: 1px solid #2a3551;
                border-radius: 4px;
            }
            QProgressBar#audioMeter::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #10b981, stop:0.6 #fbbf24, stop:1 #ef4444);
                border-radius: 3px;
            }

            /* ---------- 复选框 ---------- */
            QCheckBox { color: #cbd5e1; font-size: 12px; spacing: 6px; }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 4px;
                background: #161d2f;
                border: 1px solid #2a3551;
            }
            QCheckBox::indicator:checked {
                background: #3b82f6;
                border: 1px solid #3b82f6;
            }
            QCheckBox::indicator:hover { border: 1px solid #3b82f6; }
            QCheckBox:disabled { color: #475569; }

            /* ---------- 分组小标题 ---------- */
            QLabel#sectionLabel {
                color: #64748b;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 2px;
                padding: 4px 0 2px 0;
            }

            /* 工具栏分隔条 */
            QFrame#toolbarSeparator {
                background: #2a3551;
                max-width: 1px;
                margin: 6px 4px;
            }

            /* Canvas 外框 */
            QFrame#canvasFrame {
                background: #161d2f;
                border: 1px solid #2a3551;
                border-radius: 12px;
            }

            /* K：实时频谱 */
            QWidget#spectrumView {
                border: 1px solid #2a3551;
                border-radius: 8px;
            }

            /* 侧栏滚动区：透明背景 + 纤细滚动条 */
            QScrollArea#sideScroll { background: transparent; border: 0; }
            QScrollArea#sideScroll > QWidget > QWidget { background: transparent; }
            QWidget#sideContainer { background: transparent; }
            QScrollBar:vertical {
                background: transparent;
                width: 8px;
                margin: 0;
            }
            QScrollBar::handle:vertical {
                background: #2a3551;
                border-radius: 4px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover { background: #3b4566; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
            """
        )
