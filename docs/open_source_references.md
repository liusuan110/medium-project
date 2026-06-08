# 开源项目借鉴说明

本项目采用“库级接入 + 本地适配层”的方式借鉴成熟项目：调用稳定库能力，不复制大段源码，所有识别结果统一转换为项目内的 `Command` 链路。

## MediaPipe

- 项目：MediaPipe / MediaPipe Tasks。
- 用途：手部关键点检测、Gesture Recognizer 手势分类。
- 许可证：Apache License 2.0。
- 接入方式：默认继续使用本项目可解释的 landmarks 规则分类器，统计伸直手指数并映射到 5 个功能；当 `.env` 配置 `GESTURE_BACKEND=mediapipe`、`GESTURE_ALLOW_TASKS=true` 和 `GESTURE_MODEL_PATH` 后，使用 MediaPipe Gesture Recognizer `.task` 模型。
- 借鉴点：后端抽象、置信度过滤、稳定帧确认、模型文件外置、摄像头不可用时降级。
- 标签策略：默认规则后端输出 `finger_1` 到 `finger_5`；官方 Gesture Recognizer 后端只将 `Open_Palm`、`Victory`、`Pointing_Up` 等可确定标签映射回本项目的手指数标签。

## Vosk

- 项目：Vosk API。
- 用途：离线中文语音识别，适合无网络课程演示。
- 许可证：Apache License 2.0。
- 接入方式：`.env` 配置 `ASR_BACKEND=vosk` 和 `VOSK_MODEL_PATH` 后启用；模型目录不进入仓库，由用户单独下载。
- 借鉴点：流式识别、限定命令词表、离线兜底。

## faster-whisper

- 项目：faster-whisper。
- 用途：后续可选高准确率转写后端。
- 许可证：MIT License。
- 当前状态：暂不阻塞主线；后续可在 `voice/backends/` 下新增后端，并复用 `AsrBackend` 接口。

## 百度智能云短语音

- 用途：保留原课程项目云端 ASR 能力。
- 接入方式：现有 REST 调用被包装成 `BaiduAsrBackend`，仍从 `.env` 读取 `BAIDU_APP_ID`、`BAIDU_API_KEY`、`BAIDU_SECRET_KEY`。

## 设计原则

- 不把第三方模型或大体积资源提交到仓库。
- 第三方失败时只写 GUI 日志，不让主窗口崩溃。
- 所有后端输出先归一化，再进入 `CommandParser` / `GestureMapper`。
- 课程答辩场景优先保证手动输入和演示按钮始终可用。
