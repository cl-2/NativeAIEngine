# NativeAIEngine

面向 HarmonyOS 和 Android 的端侧 AI 语音助手。项目复用 C++ 推理与会话核心，接入实时语音识别、语音打断、本地 GGUF 和语音合成。两端分别在 nova 14 和红米 K70 上验证了离线语音对话。

## 已实现能力

| 能力 | 实现 |
| --- | --- |
| 实时语音识别 | sherpa-onnx Online ASR，实时显示部分识别结果，最终结果触发当前轮回复 |
| 播报打断 | 平台 AEC、Silero VAD 和能量门控协同检测用户插话，由状态机停止旧轮播放并交接音频 |
| 本地播报 | HarmonyOS 使用 sherpa-onnx TTS 和 AudioRenderer，Android 使用系统 TTS |
| 本地与远端模型 | llama.cpp 在设备上运行 GGUF，可在设置中接入 Ollama 或 OpenAI 兼容服务 |
| 推理诊断 | HarmonyOS 提供端侧延迟与内存指标、语音回归、本地 GGUF 回归，以及 MindSpore Lite CPU / NNRT 对照入口 |

## 系统架构

```mermaid
flowchart LR
    MIC[麦克风 16 kHz] --> CAP[AudioCapturer\nVOICE_COMMUNICATION]
    CAP --> AP[Native 音频管线]
    AP --> ASR[sherpa-onnx\nOnline ASR]
    AP --> VAD[Silero VAD\n+ 自适应能量门]
    ASR --> PARTIAL[ArkTS UI\n实时 partial/final]
    PARTIAL --> ROUTE[能力路由]
    ROUTE --> LOCAL[llama.cpp\n本地 GGUF]
    ROUTE --> REMOTE[用户配置的\nOpenAI 兼容接口]
    LOCAL --> ANSWER[完整回复]
    REMOTE --> ANSWER
    ANSWER --> TTS[sherpa-onnx TTS Worker]
    TTS --> PLAYER[AudioRenderer]
    PLAYER -. 系统通信链路/AEC .-> CAP
    VAD -->|确认真人连续发声| CANCEL[取消旧轮 LLM/TTS\n提交新轮语音]
```

上图为 HarmonyOS 链路。ArkTS 通过 N-API 接入 Native 层，ASR 与 TTS 分别运行在 Worker 中。Android 通过 JNI 接入 C++ 核心，使用 Oboe 采集音频，并使用 Android 的 AEC 和 TTS。

### 一轮正常对话

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as ASR/VAD
    participant R as 路由与 LLM
    participant T as TTS
    U->>A: 连续说话
    A-->>U: partial 文本持续更新
    A->>R: VAD 结束后提交 final 文本
    R-->>U: LLM 文本流式显示
    R->>T: 完整回复生成完成
    T-->>U: 流式合成并播放
    T->>A: 播放结束，回到监听
```


### TTS 中途打断

```mermaid
sequenceDiagram
    participant P as TTS 播放
    participant C as 通信录音/AEC
    participant V as Barge-in VAD
    participant S as 对话状态机
    P->>C: 外放回声进入麦克风
    C->>V: AEC 后的录音帧
    V->>V: 连续人声 + 自适应能量门
    alt 仅 TTS 回声或轻微环境音
        V-->>P: 不打断、不提交 ASR
    else 真人持续发声
        V->>S: 硬打断事件
        S->>P: 取消并清空旧轮播放
        S->>S: 将预留音频交接给 ASR
    end
```

平台通信录音抑制回声，VAD 和能量门控共同确认插话。状态机取消旧轮，保留的音频交给 ASR；超时的部分识别结果会被清理。

## LLM 路由

```mermaid
flowchart TD
    Q[用户文本] --> MODE{模式}
    MODE -->|纯本地| L[本机 GGUF]
    MODE -->|指定远端| R[用户配置的远端模型]
    MODE -->|智能路由| P{内容类型}
    P -->|隐私 / 设备任务 / 普通对话| L
    P -->|事实型问题且远端可用| R
    P -->|实时问题| X[明确拒绝猜测\n提示需要检索]
    P -->|隐私但本地模型未安装| X
    R -->|失败；非智能模式且本地可用| L
```

本地模型为 Qwen2.5-0.5B-Instruct Q4_K_M，约 398–491 MB（两个校验过的下载源），运行时执行大小与 SHA-256 校验。Native 上下文为 1024 tokens；为降低端侧 prefill，应用侧默认只保留最近 2 轮压缩历史，本地 prompt 预算约 300 tokens，单次输出上限 160 tokens。

智能路由在 HarmonyOS 上按本地规则选路。规则命中的隐私请求留在设备上，实时事实问题会提示需要检索。

## 真机性能基线

最新的测试口径、优化对照与复测方法见 [性能优化记录](performance-records/README.md)。

2026-08-03 在 nova 14（12 GB RAM、arm64-v8a、HarmonyOS `TLR-AL00 6.1.0.117(SP8C00E115R10P4)`）上测得。构建为 Debug HAP，本地模型为 Qwen2.5-0.5B-Instruct Q4_K_M。

| 指标 | 实测结果 | 说明 |
| --- | ---: | --- |
| 本地 GGUF 自然回复 decode | 15.2–17.4 token/s | 同一真机 5 次自然对话样本 |
| 紧凑 prompt 首 token | 1.16–1.24 s | 真实 GGUF 固定输出回归，4 次 Native TTFT |
| 完整语音栈 RSS | 约 1.32–1.35 GB | ASR/TTS/VAD/GGUF 已加载的自然对话会话 |
| 常规 TTS 生成 RTF | 多数 0.80–0.93 | 不包含短片段/预热异常值；RTF < 1 才能持续实时产出 |
| 确定性语音回归 | 33/33 通过 | 验证状态机事件和回调不变量 |
| 真实 GGUF 回归 | 4/4 通过，重复回复 0 | 验证请求隔离、结束回调与跨轮复用 |

## 工程结构

```text
entry/src/main/ets/
├─ pages/Index.ets               页面、会话与 LLM 路由编排
├─ workers/AsrWorker.ets         录音与 ASR Worker
├─ workers/TtsWorker.ets         TTS 与 AudioRenderer Worker
└─ utils/                        模型生命周期、回归、内存和安全存储

entry/src/main/cpp/
├─ napi_init.cpp                 N-API 与实时语音主链路
├─ audio/                        状态机、AEC/降噪辅助和管线类型
├─ inference/                    MindSpore Lite 推理与 VAD 对照
├─ llm/                          GGUF、本地/远端 LLM 抽象
├─ metrics/                      指标与基准采集
└─ third_party/llama.cpp/        llama.cpp Git submodule

src/core/                        跨平台 C++ 音频、推理与会话核心
platforms/android/               Android Kotlin 界面、JNI 和构建入口
```

## 构建与运行

### HarmonyOS 环境

- DevEco Studio，并安装 HarmonyOS SDK `6.0.2(22)`
- Node、JBR、Hvigor 使用 DevEco Studio 随附版本
- Python 3（仅模型准备脚本需要）
- arm64 HarmonyOS 手机；当前 `module.json5` 声明的产品形态为 `phone`

首次克隆时需同步第三方子模块：

```bash
git clone --recurse-submodules <repository-url>
```

已经克隆的仓库可执行：

```bash
git submodule update --init --recursive
```

CMake 会为锁定版本的 llama.cpp 应用仓库内的 OHOS 构建补丁。

### HarmonyOS 模型准备

ASR、TTS 和 VAD 模型体积较大，不提交到 Git。先检查本地文件：

```powershell
python scripts/download_models.py --check
```

如项目 Release 已发布对应模型包，可运行：

```powershell
python scripts/download_models.py
```

核心模型应位于 `entry/src/main/resources/rawfile/models/`，构建时会进入 HAP。离线 GGUF 不需要打入 HAP，可在应用的模型设置页下载、断点续传、校验或删除。

### HarmonyOS 构建

最简单的方式是使用 DevEco Studio 打开项目、同步依赖并运行 `entry`。命令行等价调用为：

```powershell
<DevEco-Studio>\tools\node\node.exe `
  <DevEco-Studio>\tools\hvigor\bin\hvigorw.js `
  --mode module -p product=default -p module=entry@default `
  -p buildMode=debug assembleHap
```

安装到真机前，在 DevEco Studio 中生成本机调试签名。

### Android

在仓库根目录运行现有模型准备脚本，获取语音模型，随后运行 Android 依赖准备脚本：

```powershell
python scripts/download_models.py
./platforms/android/setup_sherpa.ps1
```

在 Android Studio 打开 `platforms/android`，使用 JDK 17 或 21，安装 Android SDK 35、NDK `27.0.12077973` 和 CMake `3.22.1`，运行 `app`。本地 GGUF 通过应用设置页导入。

### 远端模型（可选）

在模型设置中填写服务地址、模型名和所需的 API Key。OpenAI 兼容接口使用 `/v1/chat/completions`；Android Debug 版支持通过 HTTP 联调局域网 Ollama。

## 测试

HarmonyOS 开发者面板提供确定性语音回归和真实 GGUF 回归。前者使用合成事件验证正常对话、打断、静音和状态恢复，后者调用本机模型检查请求隔离、结束回调和重复回复。真机声学验证覆盖连续对话、播放中插话和播报结束后恢复监听。

## 第三方组件与许可

项目使用 llama.cpp、sherpa-onnx、ONNX Runtime 等第三方组件。各组件及模型适用其各自的许可证。
