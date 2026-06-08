# 可视化智能语音交互控制系统

中级项目课课程工程：基于 Python、PySide6、百度智能云语音识别、Vosk、OpenCV 与 MediaPipe，实现语音 + 手势双模式控制的可视化智能家居仿真系统。

## 功能概览

- 可视化 GUI：显示灯光、空调、风扇等设备状态、识别结果和操作日志。
- 统一指令链路：手动输入、语音识别、手势识别都转换为 `Command`，再由控制器更新状态。
- 可插拔语音后端：保留百度云短语音，新增 Vosk 离线识别后端接口。
- 可插拔手势后端：保留可解释规则分类器，新增 MediaPipe Gesture Recognizer 后端接口。
- 设备边界控制：灯光限制在 0-100%，空调限制在 16-30℃，风扇限制在 0-3 档。
- 答辩兜底：保留手动输入和演示指令按钮，即使网络、麦克风、摄像头不可用也能展示核心链路。

## 快速开始（macOS / Windows）

首次运行建议先创建虚拟环境并安装依赖：

```bash
cd /Users/liusuan/Desktop/visual_voice_control
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

macOS / Linux：

```bash

```scripts/run_app.sh

Windows：
```bat
scripts\run_app.bat
```

启动脚本会先运行 `scripts/dev_launcher.py`，检查 Python、必需依赖、`.env`、语音/手势模型路径与麦克风/摄像头提示，再启动 GUI。只做诊断不打开 GUI：

```bash
scripts/run_app.sh --check-only
```

也可以直接使用启动器：

```bash
.venv/bin/python scripts/dev_launcher.py
```

## 运行时配置

复制 `.env.example` 为 `.env`，按需要选择后端：

```text
ASR_BACKEND=baidu       # baidu / vosk
GESTURE_BACKEND=rule    # rule / mediapipe
VOSK_MODEL_PATH=
GESTURE_MODEL_PATH=
CAMERA_INDEX=0
RECORD_SECONDS=3.0
GESTURE_COOLDOWN_SECONDS=2.0
GESTURE_STABLE_FRAMES=5
GESTURE_MIN_VOTES=3
SHOW_CAMERA_PREVIEW=false
```

默认保留原来的百度云短语音方案；如果要离线演示，将 `ASR_BACKEND` 改为 `vosk`，下载中文 Vosk 模型后把模型目录填入 `VOSK_MODEL_PATH`。

手势默认使用 MediaPipe landmarks 规则分类器：先由 MediaPipe 检测手部关键点，再统计伸直手指数，映射到 5 个控制功能。如果要接入 MediaPipe Gesture Recognizer 官方 `.task` 模型，将 `GESTURE_BACKEND` 改为 `mediapipe`，把模型路径填入 `GESTURE_MODEL_PATH`，并设置 `GESTURE_ALLOW_TASKS=true`。

手势后端选择建议：

- `rule`：默认后端，MediaPipe landmarks + 本项目手指数规则分类。
- `mediapipe`：官方 Gesture Recognizer `.task` 模型实验后端，默认关闭以避免不稳定环境误触发崩溃。

## 百度语音配置

使用 `ASR_BACKEND=baidu` 时，继续在 `.env` 填入百度智能云应用配置：

```text
BAIDU_APP_ID=你的 App ID
BAIDU_API_KEY=你的 API Key
BAIDU_SECRET_KEY=你的 Secret Key
BAIDU_CUID=visual_voice_control_demo
```

未配置密钥时，程序不会崩溃；点击“启动语音”会在日志中提示配置缺失，手动输入仍可完整演示。GUI 顶部可以在“百度云短语音”和“Vosk 离线识别”之间切换。

## 答辩演示步骤

1. 运行 ``scripts/run_app.sh 或 `scripts\run_app.bat` 启动 GUI。
2. 点击演示指令“打开灯光”，观察灯光状态、房间可视化和日志同步变化。
3. 点击“调高亮度”，观察灯光数值递增且不会超过 100%。
4. 点击“关闭空调”，观察空调状态变为关闭。
5. 点击“打开风扇”，观察风扇恢复到默认 2 档。
6. 可选：配置百度密钥或 Vosk 模型后启动语音，说出“打开灯光”“关闭空调”等指令。
7. 可选：启动手势，依次演示伸直 1-5 根手指的五类映射；勾选“摄像头预览”可查看实时画面。

## 演示指令

- 打开灯光 / 关闭灯光 / 调高亮度 / 调低亮度
- 打开空调 / 关闭空调 / 调高空调 / 调低空调
- 打开风扇 / 关闭风扇 / 加大风力 / 减小风力

## 手势映射

- 伸直 1 根手指：打开灯光
- 伸直 2 根手指：关闭灯光
- 伸直 3 根手指：打开风扇
- 伸直 4 根手指：关闭空调
- 伸直 5 根手指：回家模式

## 测试

Windows：

```bat
.venv\Scripts\python.exe -m pytest
set PYTHONPYCACHEPREFIX=%cd%\.pycache
.venv\Scripts\python.exe -m compileall -q src tests scripts
```

macOS / Linux：

```bash
.venv/bin/python -m pytest
PYTHONPYCACHEPREFIX="$PWD/.pycache" .venv/bin/python -m compileall -q src tests scripts
```

当前测试覆盖指令解析、设备边界、手势映射、状态通知、启动器诊断、Vosk mock 识别结果、手势后端统一输出和低置信度过滤。

## 故障排查

- `No module named pytest`：请使用 `.venv\Scripts\python.exe -m pytest` 或 `.venv/bin/python -m pytest`，不要直接使用系统 Python。
- PyAudio 安装失败：先演示 GUI、手动输入、单元测试；语音模块可后续单独配置。
- 百度密钥缺失：填写 `.env`；未填写时程序会提示但不会崩溃。
- Vosk 模型缺失：下载中文模型，设置 `VOSK_MODEL_PATH`；未设置时只影响离线语音后端。
- MediaPipe `.task` 模型缺失：设置 `GESTURE_MODEL_PATH`；未设置时自动使用规则手势后端。
- 摄像头打开失败：检查摄像头权限或是否被其他软件占用；手动输入仍可完成主体演示。

## 目录结构

```text
src/
  main.py
  auth/
  config/
  core/
  gesture/
    backends/
  ui/
  voice/
    backends/
tests/
docs/
scripts/
  dev_launcher.py
  run_app.sh
  run_app.bat
```

## 开源项目借鉴

详见 `docs/open_source_references.md`。本项目采用库级接入：语音侧保留百度云并新增 Vosk 离线后端；手势侧保留规则分类器，并为 MediaPipe Gesture Recognizer 预留模型后端。
