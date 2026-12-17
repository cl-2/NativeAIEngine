# nova 14 · GGUF Prefill 与 KV 前缀复用

设备为 nova 14，麒麟 8000，12 GB RAM，固件 `TLR-AL00 7.0.0.111(SP16C00E111R10P2)`。Qwen2.5-0.5B-Instruct Q4_K_M（SHA-256 `750f8f144f0504208add7897f01c7d2350a7363d8855eab59e137a1041e90394`），CPU 4 线程、默认调度、1024 token 上下文、固定 128-token ChatML、贪心解码，系统页缓存保留，未锁频。

## 保留的优化

- ARM Dot Product 内核在 Prefill 多 token 矩阵乘中共享四列权重解包结果。先接入 FFN Up/Gate 的 Q5_0，再接入 Down 的 Q6_K；保留原 GGUF 压缩布局和累加顺序，单 token Decode、尾列及不支持的形状走原内核。
- GGUF 每轮按模板重新分词，以 token ID 最长共同前缀复用已有 KV，回收分叉后的缓存，计算新后缀。完全重复输入时重算最后一个 token 取得 logits；清空会话、取消、失败及模型释放会使缓存失效。

| 指标 | 原版 | Up/Gate 四列 | 最终 Up/Gate + Q6_K Down |
| --- | ---: | ---: | ---: |
| 128-token 热态 TTFT P50 | 1809 ms | 1451.5 ms | **1340 ms** |
| 128-token Prefill P50 | 1804.0 ms | 1446.1 ms | **1335.0 ms** |
| Prefill 吞吐（128 / P50） | 71.0 token/s | 88.5 token/s | **95.9 token/s** |
| 进程采样峰值 PSS | 505.1–506.1 MiB | 505.6–507.0 MiB | **506.6 MiB** |
| 生成与对应基线一致 | 26/26 | 26/26 | 13/13 |

前两组为各 12 次固定 128-token 热态计时；最终组为 9 次固定输入、4 条其他回归，此表的 TTFT 和 Prefill 使用固定输入子集重新计算（13 条混合样本的 TTFT P50 为 1338.5 ms），PSS 为独立文本评估期间的采样峰值，不是完整语音栈峰值。逐条质量回归表示输出一致性，不能替代任务正确率。每次使用已加载模型，无前缀命中。12-13 的独立 768+256 Decode 指标仍见 [运行时基线](2026-12-13-nova14-runtime-baseline.md)，12-15 本轮没有重测该负载。

KV 前缀复用另在同一签名包上以 AB/BA 跑两对追加追问，关闭与开启复用 TTFT P50 为 **1453 ms / 302 ms**，10/10 配对输出一致。实际收益取决于命中 token 数，不适用于首轮完整输入。

实现位于 `cmake/patches/llama-cpp-ohos-q5-prefill.patch`、`entry/src/main/cpp/llm/GgufLlmEngine.cpp` 及会话清空入口。原始真机日志、回归结果和实验留档位于本地 `performance/gguf-ttft/`。

## 12-17 最终版本复测

移除未采用的构建实验后，以新签名 HAP 在同设备复跑上述 9 条固定 128-token 请求。模型 SHA-256 不变，文件大小为 397,807,936 B（379.4 MiB），每条生成 48 token，输出与 12-15 对应样本 **9/9 逐条一致**。

| 指标 | 12-15 | 12-17 当前版本 |
| --- | ---: | ---: |
| TTFT P50 | 1340 ms | **1359 ms** |
| Prefill P50 | 1335.0 ms | **1350.9 ms** |
| Prefill 吞吐 | 95.9 token/s | **94.8 token/s** |
| Decode 吞吐平均 | | **35.2 token/s**（34.7–35.9） |
| 进程峰值 RSS | | 603.1 MiB |

Decode 指首 token 后生成剩余 token 的速率，使用应用导出的原生指标，非独立 768+256 长负载。两次延迟轻微差异属于分时运行观测值；本轮没有重新采样 PSS。原始数据位于本地 `.local/release-trim-device-check/`。
