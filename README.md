# NativeAIEngine

面向 HarmonyOS 和 Android 的端侧 AI 语音助手。项目复用 C++ 推理与会话核心，接入实时语音识别、语音打断、本地 GGUF 和语音合成。两端分别在 nova 14 和红米 K70 上验证了离线语音对话。

## 当前真机性能

华为 nova 14（麒麟 8000、12 GB RAM），HarmonyOS `7.0.0.111`，Debug HAP，CPU 推理。使用 INT8 Paraformer、Qwen2.5-0.5B-Instruct Q4_K_M（1024 token 上下文）、Matcha + Vocos 16 kHz。2026-12-17 按统一协议完整测量并冻结基线。

| 指标 | 当前结果 | 测试口径 |
| --- | ---: | --- |
| 开麦 / 识别器就绪 P50 | **147 ms / 2.58 s** | 重启进程、资源已安装，5 次；提前采音与模型加载分别计量 |
| ASR 字错误率 / 解码 P50 | **3.15% / 242 ms** | 500 条冻结语音，Paraformer 预优化 ONNX |
| GGUF 热态 TTFT P50 / P95 | **1.355 / 1.375 s** | 128 输入 token、无前缀复用，3 次预热、30 次计时 |
| GGUF Prefill / Decode 吞吐 | **94.8 / 35.4 token/s** | 同上，正常贪心回复 |
| GGUF 长负载 Prefill / Decode | **79.4 / 30.2 token/s** | 768 输入 + 256 固定输出，3 次计时 |
| GGUF 追问 TTFT P50 | **300 ms** | KV 前缀复用，2 对 AB/BA 追问，配对输出 10/10 一致 |
| GGUF 模型文件 / 采样峰值 PSS | **379.4 / 511.4 MiB** | 独立文本内存轮（128/768 输入） |
| TTS 初始化 / 热态首段 PCM | **3.30 s / 676 ms** | Matcha 固定文本，1 次冷态、3 次热态 |
| TTS 热态 RTF P50 | **0.098** | 同一固定文本，独立 TTS 合成播放 |
| 文本提交至首段 PCM P50 | **4.00 s** | 3 次真实长回复，含 GGUF 冷加载 |
| 完整语音栈采样峰值 PSS | **1263.5 MiB** | 单独的真实长回复内存轮 |

固定意图独立评估（400 条）准确率 **85.0%**、完全匹配率 **74.75%**、处理 P50 **1 ms**。开放对话采用 GGUF。可选 MNN CPU 评估后端使用 Qwen2.5-0.5B HQQ INT4，在 nova 14 CPU 4 线程、128 输入 token 的独立热态测试中，TTFT P50 / P95 达到 **561 / 574 ms**（30 次，2026-12-13）。[运行时基线与同场景对照](performance-records/2026-12-13-nova14-runtime-baseline.md)。

[标准真机回归口径](performance-records/standard-test-protocol.md) · [本次冻结基线](performance-records/2026-12-17-nova14-standard-baseline.md) · [历史性能优化记录](performance-records/README.md)

## 已实现能力

| 能力 | 实现 |
| --- | --- |
| 实时语音识别 | 录音与识别器并行启动，缓存早到的 PCM；支持流式 Zipformer 与 VAD 分段的 Paraformer |
| 播报打断 | 平台 AEC、Silero VAD 和能量门控协同检测用户插话，由状态机停止旧轮播放并交接音频 |
| 本地播报 | HarmonyOS 支持 Matcha + Vocos / VITS，按回复增量合成播放；Android 使用系统 TTS |
| 本地与远端模型 | llama.cpp 在设备上运行 GGUF，可在设置中接入 Ollama 或 OpenAI 兼容服务 |
| 推理诊断 | HarmonyOS 提供延迟与内存指标、语音与 GGUF 回归、固定 ASR / 意图数据集评估，以及 MindSpore Lite CPU / NNRT 对照入口 |

## 系统架构

```mermaid
flowchart LR
    MIC[麦克风 16 kHz] --> CAP[AudioCapturer\nVOICE_COMMUNICATION]
    CAP --> AP[Native 音频管线]
    AP --> ASR[sherpa-onnx\nStreaming / Paraformer]
    AP --> VAD[Silero VAD\n+ 自适应能量门]
    ASR --> PARTIAL[ArkTS UI\n识别文本]
    PARTIAL --> ROUTE[能力路由]
    ROUTE --> LOCAL[llama.cpp\n本地 GGUF]
    ROUTE --> REMOTE[用户配置的\nOpenAI 兼容接口]
    LOCAL --> ANSWER[回复文本增量]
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
    A-->>U: 流式模型更新 partial 文本
    A->>R: VAD 结束后提交 final 文本
    R-->>U: LLM 文本流式显示
    R->>T: 连续语音模式按句提交增量
    T-->>U: 合成并播放已生成的语句
    R->>T: 提交余下文本并关闭文本流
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

可选的 Matcha 中文/英文 TTS 使用 16 kHz Vocos。下载 [声学模型与前端文件](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-en.tar.bz2) 和 [Vocos 16 kHz](https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-16khz-univ.onnx)，解压后将声码器放到声学模型同级目录，并执行：

```powershell
python scripts/download_models.py --matcha-dir .local/models/matcha-icefall-zh-en
```

重新构建 HAP 后，应用会在 Matcha 配套文件安装成功时优先使用它，否则继续使用 VITS。两套模型同包用于对照，当前增加约 142 MiB 安装包体积。

当前 Paraformer 性能配置需要在调试设备沙箱准备 `models/asr/paraformer/model.int8.onnx`、`tokens.txt` 和真机预优化的 `model.optimized.onnx`。以冻结数据集运行 `python scripts/device_dataset_eval.py --suite asr --asr-model paraformer-preopt` 可完成模型部署及预优化回归；基础安装包提供原 Zipformer ASR。具体准备与数据口径见 [语音优化记录](performance-records/2026-12-15-nova14-asr-intent-optimization.md)。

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

性能版本对比使用固定真机回归脚本（同一设备、固定数据及负载、模型和构建指纹）。首次完整成功运行冻结基线，后续自动产生差异报告。

```powershell
python scripts/device_performance_eval.py
```

已构建最新签名 HAP 时可加 `--skip-build`。测试条件、采集公式和基线管理见 [标准真机回归口径](performance-records/standard-test-protocol.md)。

HarmonyOS 开发者面板提供确定性语音回归和真实 GGUF 回归。前者使用合成事件验证正常对话、打断、静音和状态恢复，后者调用本机模型检查请求隔离、结束回调和重复回复。真机声学验证覆盖连续对话、播放中插话和播报结束后恢复监听。

## 第三方组件与许可

项目使用 llama.cpp、sherpa-onnx、ONNX Runtime 等第三方组件。各组件及模型适用其各自的许可证。
