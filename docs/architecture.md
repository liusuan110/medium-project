# 系统架构总览

## 1. 模块依赖图

```mermaid
graph TD
    UI[ui.main_window<br/>PySide6 GUI + RoomCanvas]
    Parser[core.command_parser]
    Ctrl[core.device_controller]
    Store[core.state_store]
    Models[core.models<br/>Command/DeviceState/ExecutionResult]
    Voice[voice.voice_worker<br/>QThread]
    VBackend[voice.backends<br/>Baidu/Vosk]
    ASR[voice.baidu_asr]
    Rec[voice.audio_recorder]
    TTS[voice.tts<br/>pyttsx3]
    Gesture[gesture.gesture_worker<br/>QThread]
    GBackend[gesture.backends<br/>Rule/MediaPipe Tasks]
    HC[gesture.hand_classifier<br/>MediaPipe]
    GMap[gesture.gesture_mapper]
    Auth[auth.voiceprint]
    Cfg[config.devices / command_map / scenes]

    UI --> Parser
    UI --> Ctrl
    UI --> Voice
    UI --> Gesture
    UI --> TTS
    UI --> Store

    Voice --> VBackend
    VBackend --> Rec
    VBackend --> ASR
    Voice --> Parser
    Voice -.声纹校验.-> Auth

    Gesture --> GBackend
    GBackend --> HC
    Gesture --> GMap
    GMap --> Parser

    Parser --> Cfg
    Parser --> Models
    Ctrl --> Store
    Ctrl --> Cfg
    Store --> Models
```

## 2. 数据流（一条语音指令的生命周期）

```mermaid
sequenceDiagram
    participant User
    participant Mic as 麦克风
    participant Worker as VoiceWorker(QThread)
    participant ASR as ASR后端
    participant P as CommandParser
    participant C as DeviceController
    participant S as StateStore
    participant UI as MainWindow

    User->>Mic: 说"回家模式"
    Mic-->>Worker: PCM 流
    Worker->>ASR: recognize(recorder)
    ASR-->>Worker: "回家模式"
    Worker->>P: parse(text, source=voice)
    P-->>Worker: Command(type=scene, scene_id=home)
    Worker-->>UI: command_detected (Signal)
    UI->>C: execute(command)
    C->>C: 展开 SCENES["home"].steps
    loop 每一步
        C->>S: update DeviceState
        S-->>UI: listener / 拉取最新
    end
    C-->>UI: ExecutionResult(message="已执行回家模式…")
    UI->>UI: 重绘 RoomCanvas + 卡片 + 日志
    UI->>UI: TTS speak(message)
```

## 3. 状态机（单个设备）

```mermaid
stateDiagram-v2
    [*] --> Off
    Off --> On: turn_on
    On --> Off: turn_off
    On --> On: increase / decrease (level 边界内)
    Off --> On: increase (从 default_on_level - step 起步)
    On --> Off: decrease 到 min_level (min_level == 0 时)
```

## 4. 文件树

```text
src/
  main.py                 程序入口（QApplication + MainWindow）
  ui/
    main_window.py        GUI 主窗口、RoomCanvas 仿真画布、动画 30fps
  core/
    models.py             Command / DeviceState / ExecutionResult / SceneResult 数据类
    command_parser.py     口语→Command（场景优先 → 设备控制）
    device_controller.py  Command→StateStore 状态变更（含场景顺序展开）
    state_store.py        全局状态管理 + 监听器
  config/
    devices.py            设备元数据与边界（5 个设备）
    command_map.py        别名表（设备/动作/手势）
    runtime.py            运行时后端、模型路径、摄像头与录音配置
    scenes.py             复合场景脚本（4 个场景）
  voice/
    backends/             ASR 后端抽象：百度云 / Vosk 离线
    audio_recorder.py     麦克风采集 + 简单降噪
    baidu_asr.py          百度语音 REST 调用
    voice_worker.py       后台监听 QThread
    tts.py                pyttsx3 离线播报（新增）
    settings.py           读取 .env 配置
  gesture/
    backends/             手势后端抽象：规则分类器 / MediaPipe Tasks
    hand_classifier.py    MediaPipe Hands → 手势分类
    gesture_mapper.py     手势→中文指令文本
    gesture_worker.py     摄像头后台 QThread
  auth/
    voiceprint.py         声纹特征 + 模板比对（扩展题）
docs/                     本目录：架构 + 设计 + 实验 + 声纹分析报告
tests/                    pytest 单元测试
scripts/                  跨平台启动脚本与开发诊断器
```

## 5. 关键约束

- 边界：灯光 0–100%、空调 16–30 ℃、风扇 0–3 档、窗帘 0–100%、电视音量 0–100%。
- 线程：UI 在主线程；语音/手势用 `QThread`；TTS 用 `threading.Thread` 队列；任何异常仅 `log.emit`，不抛回主线程。
- 配置缺失（`.env` 未填）时，语音/手势模块给出提示或回退，不影响手动输入演示。
