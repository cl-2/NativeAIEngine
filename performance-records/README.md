# 性能优化记录

项目首页展示最新验收指标。这里按日期保存历史基线、版本对照、实现位置和复测口径，每次更新首页指标都保留被替换的数据；各条记录注明设备、模型、后端和测试场景。

## 当前版本与复测

- [标准口径 v1 冻结基线](2026-12-17-nova14-standard-baseline.md)（当前验收指标、固定负载与独立 PSS 采样）
- [标准真机回归口径与一键脚本](standard-test-protocol.md)（测试条件、采集方法与基线管理）

## 历史优化记录

| 日期 | 记录 | 范围 |
| --- | --- | --- |
| 2026-08-03 | [早期语音基线](2026-08-03-nova14-voice-baseline.md) | nova 14 上的初版语音链路 |
| 2026-12-13 | [ASR 冷启动、LLM 1K 对照与语音内存](2026-12-13-nova14-runtime-baseline.md) | Small Zipformer、ASR ORT、MNN-LLM 诊断与完整语音样本 |
| 2026-12-15 | [语音与意图优化复盘](2026-12-15-nova14-asr-intent-optimization.md) | Paraformer、并行开麦、MNN 意图掉点、分类抽参与内存代价 |
| 2026-12-15 | [GGUF Prefill 与 KV 前缀复用](2026-12-15-nova14-gguf-prefill.md) | ARM 量化点积、热态 TTFT 与前缀命中 |
| 2026-12-17 | [nova 14 · 流式回复与 Matcha TTS](2026-12-17-nova14-streaming-tts.md) | 首段延迟、RTF、播放间隙与模型准备 |
