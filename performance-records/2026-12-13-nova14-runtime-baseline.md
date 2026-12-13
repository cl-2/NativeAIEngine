# nova 14 推理与语音性能基线

日期为 2026-12-13。设备为华为 nova 14（麒麟 8000、12 GB RAM、arm64-v8a），固件为 `TLR-AL00 7.0.0.111(SP16C00E111R10P2)`。测试以重启 App 进程定义冷开麦及冷加载，系统页缓存保留。

本次 nova 14 的普通签名包在沙箱安装 Small CTC 和 ORT 产物后，使用 Small Zipformer CTC ORT → llama.cpp 本地 GGUF → Melo TTS。MNN 是同一 App 入口的单独诊断后端。下列结果分别来自 ASR 对照、LLM 诊断和一次普通 App 完整通话。

## 语音识别

同一签名 HAP、CPU 2 线程、16 kHz 单声道，每条录音分别对三种 ASR 配置冷启动一次。4 条固定录音覆盖「你好」「请回答收到」「请用三句话［停顿约 400 ms］介绍你自己」「武汉长江大桥位于哪里」。采用同一台电脑外放和手机麦克风，复用同一套 Silero VAD、AEC 与定稿策略。

| 指标 | 原 Zipformer Transducer | Small CTC ONNX | Small CTC ORT | 原模型 → ORT |
| --- | ---: | ---: | ---: | ---: |
| 点击「连续」到首次 PCM 就绪 P50 | 9576.5 ms | 2189.5 ms | **678.5 ms** | **−92.9%** |
| 识别器创建 P50 | 9388.5 ms | 1996 ms | **502 ms** | **−94.7%** |
| 开口到首条中间稿 P50，估算 | 673.5 ms | 969 ms | 962 ms | +288.5 ms |
| 说完到提交 P50，估算 | 884 ms | 856 ms | 942 ms | +58 ms |
| 录音就绪 PSS P50 | 446.09 MiB | 150.55 MiB | **140.46 MiB** | **−68.5%** |
| 最终文本与参考一致 | 4/4 | 4/4 | 4/4 | 本轮均通过 |

Small CTC 单独替换模型后开麦从 9.58 秒降至 2.19 秒。保持同一份 CTC 权重和词表，再切 ORT 产物后降至 0.68 秒，降幅约 69.0%。三种路径的 12 条请求各提交一次。首字幕与句尾延迟通过 PC 播放时点和手机日志估算，PSS 为播放前的进程快照。4 条外放用例只用于回归，早期不同外放条件下也观察到小模型首词误识别。

## 本地 LLM

同一诊断入口，Qwen2.5-0.5B、CPU 4 线程、CPU 4–7。GGUF 用 Q4_K_M、关闭重排、F16 KV，MNN 用 HQQ INT4 group 128、CPU low precision、默认 KV。应用短测固定 128 个 ChatML token（输入哈希 `461075150`），贪心、最多生成 64 个 token。每后端 3 个进程，每进程 3 次预热、10 次有效短测。Native 长测为 768 token Prefill + 256 步逐 token Decode，使用固定 token 序列。TTFT 截止到第一个完整 UTF-8 文本片段返回 ArkTS。

| 指标 | 12-12 GGUF | 12-12 MNN | 12-13 GGUF | 12-13 MNN |
| --- | ---: | ---: | ---: | ---: |
| 热态应用 TTFT P50 / P95 | 1841 / 1890 ms | 564 / 580 ms | 1850 / 1931 ms | **561 / 574 ms** |
| 热态 Native 首个可显示片段 P50 | 1836 ms | 557 ms | 1846 ms | **556 ms** |
| 128-token Prefill P50 | 1833 ms | 556 ms | 1843 ms | **555 ms** |
| 768+256 Prefill / Decode | 66.6 / 30.7 token/s | 216.6 / 53.8 token/s | 66.7 / 31.5 token/s | **216.9 / 53.7 token/s** |
| 含模型加载的首次请求 P50 | 2.751 s | 1.216 s | 2.770 s | **1.273 s** |
| 进程每轮采样峰值 PSS 中位数 | 1242.7 MiB | 1024.6 MiB | 609.5 MiB | **381.2 MiB** |
| 运行所需 LLM 模型文件 | 468.64 MiB | 514.93 MiB | 468.64 MiB | 514.93 MiB |

同日两种 LLM 后端对照时，热态 TTFT P50 约降 69.7%，长输入 Prefill 吞吐约为 3.25 倍。跨日 PSS 同时受到语音生命周期变化的影响。新版纯文字启动按需加载语音模型，12-12 包含启动语音预热。用 ASR ORT 常驻、录音停止、TTS 未启动的单轮条件重测，GGUF / MNN 的采样峰值为 698.9 / 475.4 MiB。

普通 HAP 使用 ASR ORT → 本地 GGUF → Melo TTS 完整跑一轮「请回答收到」，进程从空闲 49.2 MiB 上升到录音就绪 142.2 MiB，整轮采样峰值为 **1029.0 MiB**。识别定稿到首段 TTS PCM 入队 9.77 秒，含本轮冷模型加载与文本生成。这组是通话单轮，表内两组为文字推理。

## 实现和复测

### Small Zipformer CTC

通过 [sherpa-onnx 官方模型目录](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-ctc/zipformer-ctc-models.html) 获取 `sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01` 的 `model.int8.onnx` 与 `tokens.txt`，在签名调试 App 沙箱下放到 `models/asr/small-ctc/`。打开聊天页，使用「ASR 对照」选择模型，点「连续」，旁边会显示开麦耗时。需在停止录音后切换。

[ArkTS 页面](../entry/src/main/ets/pages/Index.ets) 把选择传给 [ASR Worker](../entry/src/main/ets/workers/AsrWorker.ets)，后者通过 N-API 调用 [StartAssistant](../entry/src/main/cpp/napi_init.cpp)。原 Transducer 配置 encoder、decoder、joiner 和 beam search。Small CTC 将单文件填入 `model_config.zipformer2_ctc.model`，使用 `greedy_search`。切换时释放上一套识别器，同模型再次开麦复用识别器。进入「聆听」前，Worker 先把首块 PCM 送给 Native。结果由既有状态机定稿和转交 LLM。

### ASR 的 ORT 预优化图

在目标机用 ORT 1.18、CPU 2 线程，对原 INT8 ONNX 创建 Session，图优化级别设为 `ORT_ENABLE_ALL`，通过 `SetOptimizedModelFilePath` 和 `AddSessionConfigEntry(..., "session.save_model_format", "ORT")` 写出 `model.optimized.ort`。核心调用顺序如下，省略状态检查与资源释放。

```cpp
api->CreateSessionOptions(&options);
api->SetIntraOpNumThreads(options, 2);
api->SetInterOpNumThreads(options, 2);
api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL);
api->AddSessionConfigEntry(options, "session.save_model_format", "ORT");
api->SetOptimizedModelFilePath(options, outputPath);
api->CreateSession(env, onnxPath, options, &session);
```

将产物放到同一沙箱目录。Native 检查本次已验证文件的大小与 ORT 文件头，通过 sherpa-onnx 加载，文件不可用时用原 ONNX。产物为 26,964,992 字节，SHA-256 为 `49eee59fa5babd6d4d35982ee5935f697ff778426ee64b304b456a65ecd0b64b`。原模型加词表 25.13 MiB，ORT 加词表 25.73 MiB。两个变体加同一词表合计 50.85 MiB。经过验证的文件放到调试沙箱用以下方式。

```powershell
$bundle = 'com.example.ohosnativeaiengine'
$dir = 'data/storage/el2/base/haps/entry/files/models/asr/small-ctc'
hdc shell -b $bundle "mkdir -p $dir"
foreach ($name in 'model.int8.onnx', 'tokens.txt', 'model.optimized.ort') {
  hdc file send -b $bundle (Resolve-Path $name).Path "$dir/$name"
}
```

在该目录添加空文件 `force-onnx` 可复跑 Small CTC ONNX，移除后恢复 ORT。每次调整后重启 App。用 `OHOS_VOICE_READY` 日志核对点击与就绪，用 `recognizer created OK` 与前一条创建日志核对识别器耗时。用 `hidumper --mem <pid>` 记录录音就绪 PSS。ORT Profiler 将原图文件读入和解析合报约 162 ms，Session 初始化约 2247 ms。原 ONNX 关闭图优化的 Session 创建约 976 ms，同机加载优化 ORT 的独立测量约 469 ms。加载收益来自预先完成图准备与更适合运行时的序列化。将产物用于其他目标机前，应按对应 CPU 和 ORT 版本重新验证。 [ORT 图优化说明](https://onnxruntime.ai/docs/performance/graph-optimizations.html)

### MNN-LLM 诊断

采用 [Qwen2.5-0.5B-Instruct-MNN](https://huggingface.co/taobao-mnn/Qwen2.5-0.5B-Instruct-MNN) 已导出的 HQQ INT4 模型，固定版本 `7369abfd510674fba129a2e367c4a22873eeeb58`，包含 `llm.mnn`、`llm.mnn.weight`、`llm_config.json`、`tokenizer.mtok` 和 BF16 embedding。MNN Runtime 固定在 `b0239771b07b317a258fbc384683bbd540741406`，arm64-v8a Release，使用 Arm82 CPU 路径。诊断包将 `libMNN.so` 链入 Native，通过本地标记选择后端。

同一 ArkTS `LocalLlmRuntimeController.generate()` 进入 N-API 后，诊断分支调用 `MNN::Transformer::Llm::createLLM(config)` 和 `load()`，每轮 `reset()` 后调用 `tokenizer_encode()` 与 `response()`。C++ 将流式输出拼成完整 UTF-8 片段，复用既有 N-API 回调。长测直接走 `forward()`，Prefill 按 128 token 分块，Decode 每步 1 token，复用本轮 KV。诊断源码插桩和模型工件保存在本地测试环境。权重格式、CPU 内核与导出图一起变化，本轮数据量化的是整条方案的收益。会议事实提取质量仍需独立验收。

本地正式语音链路的模型和必要词典共约 **675.10 MiB**。计入小模型 ONNX 回退文件后约 **700.22 MiB**。旧 ASR 和其他实验资产仍单独计量。
