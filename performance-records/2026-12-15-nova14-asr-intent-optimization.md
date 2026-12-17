# nova 14 语音与意图优化复盘

截至 2026-12-15，保留 **Paraformer + 并行开麦**作为语音方案，固定意图选择 **专用分类 + 原文抽参**。专用路径已通过真机文本回归，目前接在评估入口。开放对话继续使用独立的 LLM 路径，MNN 保留为可选 CPU 评估后端。

## 尝试与决定

| 问题 | 尝试和结果 | 决定 |
| --- | --- | --- |
| 原 ASR 冷开麦慢 | Small CTC + 预优化 ORT 把 4 条外放用例的开麦 P50 从 9.58 s 降到 0.68 s。扩大到 500 条后，CER 从 4.43% 升到 10.14%，小模型的 ONNX 和 ORT 结果持平 | 原 ASR 留作对照，质量优先时选 Paraformer |
| Paraformer 初始化仍慢 | 直接使用 `.ort` 被 Sherpa Paraformer 的格式校验拒绝。用 ORT 预优化后保存为 ONNX，初始化从 3.81 s 降到 2.39 s，500 条转录逐条一致 | 有有效预优化图时复用，失败时用原始 ONNX |
| 用户点击后就开始说话 | 同一次点击启动录音与 ASR 初始化，按顺序缓存 PCM，模型就绪后补喂。签名包真机单次验证 **148 ms** 可收音，**2.06 s** 加载和补喂完成，覆盖说话早于模型就绪及加载中取消 | 保留并行开麦。缓存上限 15 s，约 480 KB |
| LLM 首段输出慢 | nova 14 上 Vulkan 实测未优于 CPU。固定 128 个输入 token 的 CPU 热态诊断中，Qwen2.5-0.5B 从 GGUF 切到 MNN W4 后，TTFT P50 从 **1.850 s 到 0.561 s**，同日采样峰值 PSS 中位数从 **609.5 到 381.2 MiB** | 保留 MNN 性能路线，固定意图质量独立评估 |
| MNN W4 固定意图掉点 | 72 条开发样本上，仅改运行时精度时输出逐条相同，仅提高输出层精度或拆成两次生成均未解决。W8 把 EM 从 22.22% 提至 37.50%，FP16 达 41.67%，W8 权重增加约 247 MB。真机使用专用分类后仍让 MNN 抽参，参数 F1 仅 0.052 | 固定类别由专用模型预测，参数从原句按槽位截取，由程序生成结构化结果 |

同仓库的历史基线见 [12-13 性能基线](2026-12-13-nova14-runtime-baseline.md)。本地原始记录位于 `performance/paraformer-ort/`、`performance/asr-parallel-open/` 和 `performance/mnn-intent-quality/`。

## 冻结数据集真机收益

华为 nova 14，麒麟 8000，12 GB RAM，固件 `TLR-AL00 7.0.0.111(SP16C00E111R10P2)`。ASR 直接喂入 500 条固定 PCM；意图独立跑 400 条冻结文本。分类器由同一语料的 4,213 条训练样本拟合，按 ID 和归一化后的完全相同文本排除冻结集及独立开发集。

| 指标 | 原始基线 | MNN 意图对照 | 当前结果 |
| --- | ---: | ---: | ---: |
| 意图准确率 | GGUF 53.00% | 44.00% | **85.00%** |
| 完全匹配率（类别与全部参数） | 44.50% | 21.50% | **74.75%** |
| 参数 F1 | 0.3184 | 0.0782 | **0.6837** |
| 单条意图处理 P50 | 5140 ms | 1704.5 ms | **1 ms** |
| ASR 字错误率 | 原 ASR 4.43% | | **Paraformer 3.15%** |
| ASR 整句准确率 | 57.8% | | **72.6%** |
| ASR 单条解码 P50 | 785 ms | | **238 ms** |

专用模型加载 64 ms，预测 P95 为 21 ms。意图计时从文本输入到结构化结果；上表的 ASR 指标来自原始 Paraformer ONNX 评估。预优化图的质量和实际收音时间使用独立对照记录。当前两套数据分别验证 ASR 与意图，完整语音指令成功率还未评估。 原始报告与逐条结果位于本地 `performance/device-eval/20261215-155318-495c7e(分类抽参)/`。

## 内存与使用代价

- **磁盘**。分类和抽参共约 17.4 MiB；Paraformer 单份约 217 MiB，原始图与预优化图都保留时约 433 MiB；MNN W4 模型文件约 515 MiB。原始和优化后的 Paraformer 运行时只选一份。
- **进程内存**。本轮结束后读取 App 空闲 PSS 约 49 MiB。分类抽参的权重数组约 17.2 MiB，含词表和临时对象先按新增 **20～30 MiB** 做预算。该增量是估算，评估脚本未采 PSS。脚本中 ASR 结束后才加载分类抽参，且该路径不初始化 MNN。新版完整通话的加载、解码和 TTS 并发峰值仍无实测。
- **任务边界**。专用模型覆盖已训练的类别及能在原句定位的参数。新意图需要补语料和参数定义，相对时间、指代和缺参数由业务层处理。接入对话前需要用真实口语、ASR 错字及闲聊误判验证，涉及操作时应校验意图与必填参数，必要时询问确认。

## 复测

将已下载的 Paraformer `model.int8.onnx`、`tokens.txt` 放到 `.local/models/paraformer/`，准备冻结 ASR 与意图测试数据（见 `scripts/device_dataset_eval.py --help`）。Paraformer 预优化在目标设备完成。固定意图模型需先通过语料生成权重。

```powershell
python scripts/device_dataset_eval.py --suite asr --asr-model paraformer-preopt
python scripts/export_extractive_intent.py
python scripts/device_dataset_eval.py --suite intent --llm extractive
```

设备评估会保留冻结基线，逐条结果和对比报告写入 `performance/device-eval/`。本地已有包含专用路径的签名 HAP 时，可加 `--skip-build` 跳过构建，脚本仍会把 HAP 安装到手机。
