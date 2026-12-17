# nova 14 · 流式回复与 Matcha TTS

**结论**　保留按标点分段的流式回复和 Matcha + Vocos 16 kHz。相比上一版 VITS，长回复的首段 PCM 更早进入播放器，实时率有明显余量。本轮 5 个真机回复全部播完，未触发 250 ms 写入间隙告警。音质由人工听测，尚未做独立音频质量评分。

## 固定测试口径

nova 14（麒麟 8000、12 GB RAM、arm64-v8a），固件 `TLR-AL00 7.0.0.111(SP16C00E111R10P2)`，Debug HAP。CPU、TTS 4 线程，GGUF 本机路由，LLM 上下文 1024、batch 128、4 线程。每次重启应用，开启连续通话，等 ASR 与 TTS 预加载完成后，使用键盘提交提示词。长句为「请用八句话介绍武汉，每句话详细一点。」，短句为「请用一句话介绍你自己。」。LLM 在请求内加载，TTS 已加载；未锁频、未固定生成种子。基线为 12-16 同设备、相同长提示词、4 线程 VITS（44.1 kHz）的历史记录，回复内容及音频长度不同。

| 指标 | VITS 长回复（1 次） | Matcha 长回复（3 次） | Matcha 短回复（2 次） |
| --- | ---: | ---: | ---: |
| TTS 初始化 | 5.763 s | 3.484–3.639 s | 3.534–3.588 s |
| 首段提交到首个 PCM 写入 | 4.645 s | 0.576–1.016 s | 0.901–0.934 s |
| 文本请求到首个 PCM 写入 | 7.950 s | 3.634–3.931 s | 3.654–3.662 s |
| 合成 RTF | 1.323 | 0.259–0.440 | 0.295–0.298 |
| 首个 PCM 早于 LLM 完成 | 12.419 s | 10.427–12.789 s | 晚于完成 27–74 ms |
| 播放写入间隙 ≥250 ms | 5 次（最长 3835 ms） | 0 次 | 0 次 |
| 完整播放 | 1/1 | 3/3 | 2/2 |
| 播完时进程 RSS（非峰值） | 1487.7 MiB | 1358.7–1370.2 MiB | |

同一批 5 次开麦的首次 PCM 时间为 133/133/153/147/149 ms（P50 147 ms），识别器就绪为 2318/2423/2462/2481/2308 ms（P50 2423 ms），包含提前采音后的补喂。

RTF = 本轮所有原生 TTS 生成耗时之和 / PCM 样本数换算出的音频时长，排除队列容量等待。首个 PCM 指播放器首次成功写入 PCM。历史对照的长句输出 231 字、PCM 34.59 s；本轮长句输出 242/250/302 字、PCM 44.79/47.04/56.79 s。上述结果属于同场景趋势对照，无固定文本、同日交替模型的严格 A/B；写入间隙也不能直接替代耳听停顿。

## 实现与代价

- `StreamingReplySpeech.ts` 接收 LLM 增量，首短句优先合成，后续按完整句提交。结束时提交剩余文本，播放 epoch 隔离旧轮次。
- `TtsWorker.ets` 顺序生成并异步写入 PCM，按待播放时长回压，支持部分写入及取消后丢弃旧回调。现有本地模拟回归（分句、尾段、短首包、部分写入、回压、旧回调）全部通过。
- `napi_init.cpp` 使用 Sherpa-ONNX `model.matcha`，三步声学模型生成 Mel 特征，Vocos 生成 16 kHz PCM，前端配套词典、eSpeak 数据和文本规则。`SpeechModelInstaller.ts` 按文件清单验证安装，完成后启用 Matcha。
- Matcha 声学模型 75,717,082 B，声码器 53,882,848 B，完整配套 149,225,271 B。两套 TTS 临时同包使 HAP 增大约 142 MiB，实际只加载选中的一套。初始化仍需约 3.5 s，连续通话在 ASR 就绪后预加载 TTS；本轮未测冷态第一句及内存峰值。

## 复测

使用官方 [zh-en 模型包](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-en.tar.bz2) 和 [16 kHz Vocos](https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-16khz-univ.onnx)，解压后放同一目录。

```powershell
python scripts/download_models.py --matcha-dir .local/models/matcha-icefall-zh-en
```

重新构建、安装，开启连续通话并等 `OHOS_TTS_PRELOAD: ready=1`。分别输入上述两条提示词，用 `hdc shell hilog` 检查 `OHOS_FLOW: sendTextMsg`、`OHOS_REPLY_SPEECH: synthesize`、`first PCM written`、`LLM complete`、`renderer write gap` 和 `sentences played`。原始本地日志为 `.local/tts-matcha-nova14-long0.log`、`long1.log`、`long2.log`、`short2.log`、`short3.log`（后三者及 long1 均使用相同 `tts-matcha-nova14-` 前缀）；历史 VITS 日志为 `.local/tts-latency-nova14-final.log`。
