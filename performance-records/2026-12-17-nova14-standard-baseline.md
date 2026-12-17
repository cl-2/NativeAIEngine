# nova 14 · 标准口径 v1 首次冻结基线

设备 nova 14，麒麟 8000、12 GB RAM、固件 `TLR-AL00 7.0.0.111(SP16C00E111R10P2)`。CPU GGUF 4 线程、1K 上下文，Paraformer 2 线程、Matcha + Vocos 4 线程。完整运行 500 条语音、400 条意图、固定 LLM 负载与 KV 复用回归、固定文本 TTS、5 次真实通话与独立内存轮。无锁频，按固定负载、冷/热态和进程边界分别计量。所有步骤完成，KV 配对输出 10/10 一致。

| 指标 | 首次 v1 基线 |
| --- | ---: |
| 开麦 / 识别器就绪 P50 | 147 ms / 2584 ms |
| ASR CER / 整句正确率 | 3.15% / 72.6% |
| ASR 解码 P50 / RTF | 242.3 ms / 0.051 |
| 意图准确率 / EM / 参数 F1 | 85.0% / 74.75% / 68.37% |
| 128-token TTFT P50 / P95 | 1355 / 1375 ms |
| 128-token Prefill / 实际 Decode 吞吐 | 94.84 / 35.36 token/s |
| 768+256 Prefill / 固定 Decode 吞吐 | 79.35 / 30.24 token/s |
| 追问 TTFT（关闭/开启复用） | 1340.5 / 300.5 ms |
| GGUF 独立采样峰值 PSS | 511.4 MiB |
| TTS 初始化 / 冷态首 PCM | 3304 / 3708 ms |
| TTS 热态首 PCM / RTF | 676 ms / 0.098 |
| TTS 热态写入间隙 ≥250 ms | 平均 0.67 次/轮 |
| 真实长回复文本提交至首 PCM P50 | 4005 ms |
| 真实长回复首 PCM 提前 LLM 完成 P50 | 10998 ms |
| 完整语音栈采样峰值 PSS | 1263.5 MiB |

短测 TTFT P50/P95 来自 30 个样本，固定长度长测来自 3 个计时样本。TTS RTF 是固定文本且没有并发 LLM 的播放场景；历史同时运行 LLM 的 RTF 需分开理解。完整语音 PSS 取单独长回复记忆轮的离散采样最大值。LLM 测试阶段的 system_h 温度从 36.9 °C 升至 45.0 °C，后续比较需保留和校验温度信息。

本次运行原始报告、逐条结果和构建及模型指纹位于本地 `performance/standard/20261217-164252-5c3d9b/`，冻结文件为 `performance/standard/baseline-v1.json`。具体执行方式见 [标准真机回归口径](standard-test-protocol.md)。
