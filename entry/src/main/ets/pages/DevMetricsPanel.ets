/**
 * DevMetricsPanel.ets - 性能监控面板
 *
 * 功能:
 *   - 实时指标卡片（RTF/ASR/VAD/TTS/LLM）
 *   - 趋势图（6 种指标切换）
 *   - 基准测试快照（ArkTS 侧）
 *   - 原生 C++ 压测（BenchmarkEngine）
 *   - 前后对比
 */

import nativeLib from 'libnative_lib.so';
import { common } from '@kit.AbilityKit';
import { MetricsCollector, MetricTypeId } from '../utils/MetricsCollector';
import { BenchmarkRunner } from '../utils/BenchmarkRunner';
import { fileIo } from '@kit.CoreFileKit';
import { photoAccessHelper } from '@kit.MediaLibraryKit';
import {
  ModelFootprint,
  RuntimeMemoryManager,
  RuntimeMemorySnapshot
} from '../utils/RuntimeMemoryManager';
import { MemoryScenarioReport, MemoryScenarioRunner } from '../utils/MemoryScenarioRunner';
import { DeviceDatasetRunner } from '../utils/DeviceDatasetRunner';
import { VoiceRegressionReport, VoiceRegressionRunner } from '../utils/VoiceRegressionRunner';
import {
  LocalLlmRegressionReport,
  LocalLlmRegressionRunner
} from '../utils/LocalLlmRegressionRunner';
import {
  MindSporeBenchmarkCase,
  MindSporeBenchmarkReport,
  EdgeDetectorNnrtReport,
  MindSporeLiteSmokeReport,
  MindSporeLiteSmokeRunner,
  MindSporeNnrtReport,
  MindSporeNnrtSustainedCase,
  MindSporePrecisionReport,
  MindSporePtqReport,
  MindSporeWeightInt8NnrtReport,
  MindSporeSustainedCase,
  MindSporeSustainedReport,
  VadParityReport,
  VadStabilityReport,
  VisualDetection,
  VisualDetectionReport
} from '../utils/MindSporeLiteSmokeRunner';

const PRIMARY_COLOR: string = '#6366F1';

interface ChartTab {
  label: string;
  typeId: number;
  color: string;
  unit: string;
}

interface DiagnosticsExport {
  session: DiagnosticsSession;
  metrics: Object;
  memoryStages: RuntimeMemorySnapshot[];
  memoryScenarios: MemoryScenarioReport[];
  voiceRegressions: VoiceRegressionReport[];
  localLlmRegressions: LocalLlmRegressionReport[];
}

interface DiagnosticsSession {
  id: string;
  startedAt: number;
  exportedAt: number;
}

interface MetricExportFallback {
  exportParseError: string;
  rawMetrics: string;
}

const CHART_TABS: ChartTab[] = [
  { label: 'RTF', typeId: 0, color: '#6366F1', unit: '' },
  { label: 'ASR', typeId: 1, color: '#F59E0B', unit: 'ms' },
  { label: 'VAD', typeId: 2, color: '#10B981', unit: 'ms' },
  { label: 'TTS', typeId: 4, color: '#EF4444', unit: 'ms' },
  { label: 'LLM', typeId: 8, color: '#8B5CF6', unit: 'ms' },
  { label: 'Buf', typeId: 6, color: '#06B6D4', unit: '%' },
  { label: 'TTFT', typeId: 13, color: '#F97316', unit: 'ms' },
  { label: 'Tok/s', typeId: 14, color: '#14B8A6', unit: '' },
  { label: 'TTS RTF', typeId: 16, color: '#EC4899', unit: '' },
  { label: 'RSS', typeId: 18, color: '#64748B', unit: 'MB' },
];

@Component
export struct DevMetricsPanel {
  @Link showPanel: boolean;
  @Link isExpanded: boolean;

  @State panelX: number = 16;
  @State panelY: number = 80;
  private dragBaseX: number = 0;
  private dragBaseY: number = 0;

  @State metrics: number[] = new Array<number>(21).fill(0);
  @State summaries: Record<string, Object> = {};
  @State chartTabIdx: number = 0;
  @State chartData: number[] = [];
  @State exportLog: string = '';
  @State hasData: boolean = false;
  @State memoryStages: RuntimeMemorySnapshot[] = [];
  @State modelFootprintText: string = '';
  @State scenarioRunning: boolean = false;
  @State voiceRegressionRunning: boolean = false;
  @State localLlmRegressionRunning: boolean = false;
  @State mindSporeRunning: boolean = false;
  @State visualImageUri: string = '';
  @State visualImageWidth: number = 0;
  @State visualImageHeight: number = 0;
  @State visualDetections: VisualDetection[] = [];

  private pollTimer: number = -1;

  aboutToAppear(): void {
    this.refreshAll();
    this.pollTimer = setInterval(() => {
      if (this.showPanel && this.isExpanded) this.refreshAll();
    }, 1000);
  }

  aboutToDisappear(): void {
    if (this.pollTimer >= 0) { clearInterval(this.pollTimer); this.pollTimer = -1; }
  }

  private refreshAll(): void {
    let anyData: boolean = false;
    const keyMetrics: number[] = [0, 1, 2, 4, 8];
    for (let i: number = 0; i < 21; i++) {
      try {
        const v: number = MetricsCollector.getLatest(i);
        this.metrics[i] = v;
      } catch (_) { this.metrics[i] = 0; }
    }
    for (let i: number = 0; i < keyMetrics.length; i++) {
      if (this.metrics[keyMetrics[i]] > 0) { anyData = true; break; }
    }
    for (let i: number = 0; i < 21; i++) {
      try {
        const s: Object = MetricsCollector.getSummary(i);
        const r = s as Record<string, Object>;
        if ((r['count'] as number) > 0 && (r['latest'] as number) > 0) {
          this.summaries[i.toString()] = s;
        }
      } catch (_) {}
    }
    this.hasData = anyData;
    this.refreshMemoryData();
    this.refreshChart();
  }

  private refreshMemoryData(): void {
    const all: RuntimeMemorySnapshot[] = RuntimeMemoryManager.getRecentSnapshots();
    this.memoryStages = all.slice(Math.max(0, all.length - 6));
    const footprint: ModelFootprint = RuntimeMemoryManager.getModelFootprint();
    this.modelFootprintText = 'ASR(INT8) ' + footprint.asrMb.toFixed(0) + 'MB · VAD ' +
      footprint.vadMb.toFixed(1) + 'MB · TTS ' + footprint.ttsMb.toFixed(0) +
      'MB · LLM(Q4_K_M) ' + footprint.llmMb.toFixed(0) + 'MB';
  }

  private refreshChart(): void {
    const tab: ChartTab = CHART_TABS[this.chartTabIdx];
    try {
      const pts: Array<Object> = MetricsCollector.getLatestPoints(tab.typeId, 60) as Array<Object>;
      const d: number[] = [];
      for (let i: number = 0; i < pts.length; i++) {
        d[i] = (pts[i] as Record<string, Object>)['v'] as number;
      }
      this.chartData = d;
    } catch (_) { this.chartData = []; }
  }

  private getAvg(typeId: number): number {
    const s: Object = this.summaries[typeId.toString()];
    if (s) {
      const r: Record<string, Object> = s as Record<string, Object>;
      const latest: number = (r['latest'] as number) || 0;
      if (latest <= 0) return 0;
      return (r['avg'] as number) || 0;
    }
    return 0;
  }

  build(): void {
    Column() {
      if (this.showPanel && this.isExpanded) this.PanelContent()
    }
    .width(this.showPanel && this.isExpanded ? 320 : 0)
    .height(this.showPanel && this.isExpanded ? 480 : 0)
    .backgroundColor('#FFFFFF').borderRadius(16)
    .shadow({ radius: 20, offsetX: 0, offsetY: 6, color: 'rgba(0,0,0,0.18)' })
    .position({ x: this.panelX, y: this.panelY })
  }

  @Builder
  PanelContent(): void {
    Column() {
      // ===== 标题栏 =====
      Row() {
        Circle().width(8).height(8).fill(this.hasData ? '#10B981' : '#9CA3AF')
        Text(this.hasData ? '● 监控中' : '○ 无数据').fontSize(10).fontColor('#6B7280').margin({ left: 4 })
        Blank()
        Text('性能仪表盘').fontSize(13).fontWeight('600').fontColor('#374151')
        Blank()
        Text('⏺').fontSize(16).width(26).height(26).textAlign(TextAlign.Center)
          .backgroundColor('#F3F4F6').borderRadius(13)
          .onClick(() => { this.isExpanded = false; })
        Text('✕').fontSize(14).fontColor('#9CA3AF').width(26).height(26)
          .textAlign(TextAlign.Center).margin({ left: 4 })
          .backgroundColor('#F3F4F6').borderRadius(13)
          .onClick(() => { this.showPanel = false; this.isExpanded = false; })
      }
      .width('100%').height(34).alignItems(VerticalAlign.Center)
      .padding({ left: 8, right: 8 })
      .gesture(
        PanGesture()
          .onActionStart(() => { this.dragBaseX = this.panelX; this.dragBaseY = this.panelY; })
          .onActionUpdate((e: GestureEvent) => {
            this.panelX = this.dragBaseX + e.offsetX;
            this.panelY = this.dragBaseY + e.offsetY;
          })
      )

      Scroll() {
        Column() {
          this.MetricCards()
          this.MemorySection()
          this.ChartTabs()
          this.ChartSection()
          this.ActionButtons()
          this.BenchmarkSection()
          this.NativeBenchmarkSection()
          this.VoiceRegressionSection()
          this.MindSporeLiteSection()

          if (this.exportLog) {
            Text(this.exportLog).fontSize(9).fontColor('#6B7280').margin({ top: 4 }).width('100%')
          }
        }.width('100%').padding({ left: 8, right: 8, bottom: 8 })
      }.layoutWeight(1)
    }
    .width('100%').height('100%')
  }

  @Builder
  MemorySection(): void {
    Column() {
      Row() {
        Text('分阶段内存').fontSize(10).fontColor('#6B7280').fontWeight('500')
        Blank()
        Text('手动快照').fontSize(9).fontColor(PRIMARY_COLOR)
          .onClick((): void => {
            RuntimeMemoryManager.capture('手动快照');
            this.refreshMemoryData();
          })
      }.width('100%').margin({ top: 6 })
      Text(this.modelFootprintText).fontSize(8).fontColor('#9CA3AF')
        .width('100%').margin({ top: 2, bottom: 2 })
      ForEach(this.memoryStages, (item: RuntimeMemorySnapshot): void => {
        Row() {
          Text(item.stage).fontSize(8).fontColor('#6B7280').layoutWeight(1)
            .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
          Text(item.rssMb.toFixed(0) + 'MB').fontSize(8).fontColor('#1F2937').width(42)
          Text((item.asrLoaded ? 'A' : '-') + (item.ttsLoaded ? 'T' : '-') +
            (item.llmLoaded ? 'L' : '-')).fontSize(8).fontColor('#6366F1').width(28)
        }.width('100%').height(17)
      }, (item: RuntimeMemorySnapshot): string => item.timestamp.toString() + item.stage)
      if (this.memoryStages.length === 0) {
        Text('等待阶段快照…').fontSize(8).fontColor('#D1D5DB').width('100%')
      }
      Text('量化评估：结合 LLM 文件大小、TTFT 与 Tok/s 对比，不自动替换模型')
        .fontSize(8).fontColor('#F59E0B').width('100%').margin({ top: 2 })
      Button() {
        Text(this.scenarioRunning ? '内存场景压测运行中…' : '运行内存场景压测（约1–3分钟）')
          .fontSize(9).fontColor('#FFFFFF')
      }
      .width('100%').height(28).margin({ top: 5 })
      .backgroundColor(this.scenarioRunning ? '#9CA3AF' : '#6366F1').borderRadius(7)
      .enabled(!this.scenarioRunning && !this.localLlmRegressionRunning)
      .onClick((): void => this.runMemoryScenario())
    }
    .width('100%')
    .padding({ left: 5, right: 5, top: 3, bottom: 3 })
    .backgroundColor('#F8F9FC')
    .borderRadius(8)
  }

  @Builder
  MetricCards(): void {
    Row({ space: 4 }) {
      this.MiniCard('RTF',  this.metrics[0].toFixed(3), this.getAvg(0).toFixed(3), this.getAvg(0) > 0)
      this.MiniCard('ASR',  this.metrics[1].toFixed(0) + 'ms', this.getAvg(1).toFixed(0) + 'ms', this.getAvg(1) > 0)
      this.MiniCard('VAD',  this.metrics[2].toFixed(1) + 'ms', this.getAvg(2).toFixed(1) + 'ms', this.getAvg(2) > 0)
      this.MiniCard('TTS',  (this.metrics[4] / 1000).toFixed(2) + 's', (this.getAvg(4) / 1000).toFixed(2) + 's', this.getAvg(4) > 0)
    }.width('100%').margin({ top: 4 })
    Row({ space: 4 }) {
      this.MiniCard('TTFT', this.metrics[13].toFixed(0) + 'ms', this.getAvg(13).toFixed(0) + 'ms', this.getAvg(13) > 0)
      this.MiniCard('Tok/s', this.metrics[14].toFixed(1), this.getAvg(14).toFixed(1), this.getAvg(14) > 0)
      this.MiniCard('TTS RTF', this.metrics[16].toFixed(2), this.getAvg(16).toFixed(2), this.getAvg(16) > 0)
      this.MiniCard('RSS', this.metrics[18].toFixed(0) + 'MB', this.getAvg(18).toFixed(0) + 'MB', this.getAvg(18) > 0)
    }.width('100%').margin({ top: 4 })
    Row({ space: 4 }) {
      this.MiniCard('LLM',  this.metrics[8].toFixed(0) + 'ms', this.getAvg(8).toFixed(0) + 'ms', this.getAvg(8) > 0)
      this.MiniCard('Buf',  (this.metrics[6] * 100).toFixed(0) + '%',  (this.getAvg(6) * 100).toFixed(0) + '%',  this.getAvg(6) > 0)
      this.MiniCard('Pipe', this.metrics[9].toFixed(1) + 'ms', this.getAvg(9).toFixed(1) + 'ms', this.getAvg(9) > 0)
      this.MiniCard('DC',   this.metrics[10].toFixed(0) + 'us', this.getAvg(10).toFixed(0) + 'us', this.getAvg(10) > 0)
    }.width('100%').margin({ top: 4 })
  }

  @Builder
  ChartTabs(): void {
    Row({ space: 4 }) {
      ForEach(CHART_TABS, (tab: ChartTab, idx: number) => {
        Text(tab.label)
          .fontSize(10).fontWeight(this.chartTabIdx === idx ? '700' : '400')
          .fontColor(this.chartTabIdx === idx ? '#FFFFFF' : '#6B7280')
          .backgroundColor(this.chartTabIdx === idx ? tab.color : '#F3F4F6')
          .borderRadius(10).padding({ left: 8, right: 8, top: 3, bottom: 3 })
          .onClick(() => { this.chartTabIdx = idx; this.refreshChart(); })
      }, (tab: ChartTab, idx: number): string => 'ct_' + idx)
    }.width('100%').margin({ top: 6 })
  }

  @Builder
  ChartSection(): void {
    this.MiniChart(
      CHART_TABS[this.chartTabIdx].label +
        (CHART_TABS[this.chartTabIdx].unit ? '(' + CHART_TABS[this.chartTabIdx].unit + ')' : ''),
      this.chartData, CHART_TABS[this.chartTabIdx].color
    )
  }

  @Builder
  ActionButtons(): void {
    Row({ space: 8 }) {
      Button() {
        Text('重置').fontSize(10).fontColor('#EF4444')
      }.height(28).layoutWeight(1).backgroundColor('#FEF2F2').borderRadius(8)
        .onClick(() => { MetricsCollector.resetAll(); this.refreshAll(); })
      Button() {
        Text('导出').fontSize(10).fontColor(PRIMARY_COLOR)
      }.height(28).layoutWeight(1).backgroundColor('#EEF2FF').borderRadius(8)
        .onClick(() => { this.doExport(); })
      Button() {
        Text('报告').fontSize(10).fontColor('#10B981')
      }.height(28).layoutWeight(1).backgroundColor('#ECFDF5').borderRadius(8)
        .onClick(() => { this.showReport(); })
    }.width('100%').margin({ top: 6 })
    Row({ space: 8 }) {
      Text('TTS线程').fontSize(9).fontColor('#6B7280').layoutWeight(1)
      Button('2线程').height(26).fontSize(9).backgroundColor('#F3F4F6').fontColor('#374151')
        .onClick(() => { this.selectTtsThreads(2); })
      Button('4线程').height(26).fontSize(9).backgroundColor('#EEF2FF').fontColor(PRIMARY_COLOR)
        .onClick(() => { this.selectTtsThreads(4); })
    }.width('100%').margin({ top: 4 })
  }

  @Builder
  BenchmarkSection(): void {
    Text('ArkTS 快照基准').fontSize(10).fontColor('#6B7280').fontWeight('500').margin({ top: 6 })
    Row({ space: 8 }) {
      Button() {
        Text('取快照').fontSize(10).fontColor('#10B981')
      }.height(28).layoutWeight(1).backgroundColor('#ECFDF5').borderRadius(8)
        .onClick(() => { this.runBenchmark(); })
      Button() {
        Text('前后对比').fontSize(10).fontColor('#6366F1')
      }.height(28).layoutWeight(1).backgroundColor('#EEF2FF').borderRadius(8)
        .onClick(() => { this.showComparison(); })
    }.width('100%').margin({ top: 4 })
  }

  @Builder
  NativeBenchmarkSection(): void {
    Text('C++ 原生压测').fontSize(10).fontColor('#6B7280').fontWeight('500').margin({ top: 6 })
    Row({ space: 8 }) {
      Button() {
        Text('跑压测').fontSize(10).fontColor('#8B5CF6')
      }.height(28).layoutWeight(1).backgroundColor('#F5F3FF').borderRadius(8)
        .onClick(() => { this.runNativeBench(); })
      Button() {
        Text('对比上次').fontSize(10).fontColor('#10B981')
      }.height(28).layoutWeight(1).backgroundColor('#ECFDF5').borderRadius(8)
        .onClick(() => { this.showNativeComparison(); })
    }.width('100%').margin({ top: 4 })
  }

  @Builder
  VoiceRegressionSection(): void {
    Text('语音逻辑回归').fontSize(10).fontColor('#6B7280').fontWeight('500').margin({ top: 6 })
    Button() {
      Text(this.voiceRegressionRunning ? '正在运行…' : '运行确定性回归')
        .fontSize(10).fontColor('#0F766E')
    }.height(28).width('100%').backgroundColor('#CCFBF1').borderRadius(8)
      .enabled(!this.voiceRegressionRunning && !this.scenarioRunning &&
        !this.localLlmRegressionRunning)
      .onClick((): void => this.runVoiceRegression())
    Button() {
      Text(this.localLlmRegressionRunning ? '真实 GGUF 回归运行中…' : '运行真实 GGUF 回归（约10～30秒）')
        .fontSize(10).fontColor('#7C3AED')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F5F3FF').borderRadius(8)
      .enabled(!this.localLlmRegressionRunning && !this.voiceRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runLocalLlmRegression())
  }

  @Builder
  MindSporeLiteSection(): void {
    Text('MindSpore Lite').fontSize(10).fontColor('#6B7280').fontWeight('500').margin({ top: 6 })
    Button() {
      Text(this.mindSporeRunning ? 'MindSpore 推理中...' : '运行 MindSpore Lite 推理验证')
        .fontSize(10).fontColor('#0369A1')
    }.height(28).width('100%').backgroundColor('#E0F2FE').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeLiteSmokeTest())
    Button() {
      Text(this.mindSporeRunning ? 'MindSpore 对比测试中...' : '对比 1/2/4 线程与 FP16（约2秒）')
        .fontSize(10).fontColor('#6D28D9')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F5F3FF').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeLiteBenchmark())
    Button() {
      Text(this.mindSporeRunning ? 'MindSpore 持续压测中...' : '持续压测 2/4线程 FP16（约1分钟）')
        .fontSize(10).fontColor('#B45309')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFFBEB').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeLiteSustainedBenchmark())
    Button() {
      Text('CPU 4线程 Trace 压测（60秒）')
        .fontSize(10).fontColor('#B45309')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFFBEB').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeLiteSustainedBenchmark(true))
    Button() {
      Text(this.mindSporeRunning ? '多图片精度回归中...' : '多图片 FP32/FP16 精度回归')
        .fontSize(10).fontColor('#047857')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#ECFDF5').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeLitePrecisionRegression())
    Button() {
      Text(this.mindSporeRunning ? 'PTQ 对比中...' : 'PTQ 回退：FP32 / 权重 INT8 对比')
        .fontSize(10).fontColor('#9A3412')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFF7ED').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporePtqComparison())
    Button() {
      Text(this.mindSporeRunning ? 'Weight INT8 NPU 验证中...' : 'Weight INT8：NNRT/NPU 兼容性')
        .fontSize(10).fontColor('#075985')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F0F9FF').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runWeightInt8NnrtComparison())
    Button() {
      Text(this.mindSporeRunning ? '检测模型 NPU 验证中...' : 'Full INT8 检测：CPU / NNRT 对比')
        .fontSize(10).fontColor('#7C2D12')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFF7ED').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runEdgeDetectorNnrtComparison())
    Button() {
      Text(this.mindSporeRunning ? '图片检测中...' : '选择图片：FP32 目标检测')
        .fontSize(10).fontColor('#166534')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F0FDF4').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.pickVisualDetectionImage())
    Button() {
      Text(this.mindSporeRunning ? '样图回归中...' : '内置样图：检测链路回归')
        .fontSize(10).fontColor('#075985')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F0F9FF').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runBundledVisualDetection())
    if (this.visualImageUri.length > 0) {
      Stack({ alignContent: Alignment.TopStart }) {
        Image(this.visualImageUri)
          .width('100%').height(260).objectFit(ImageFit.Fill)
        ForEach(this.visualDetections, (item: VisualDetection): void => {
          Column() {
            Text(item.label + ' ' + (item.score * 100).toFixed(0) + '%')
              .fontSize(8).fontColor('#FFFFFF').backgroundColor('#CC16A34A')
          }
          .width(((item.right - item.left) / this.visualImageWidth * 100).toFixed(2) + '%')
          .height(((item.bottom - item.top) / this.visualImageHeight * 100).toFixed(2) + '%')
          .border({ width: 2, color: '#22C55E' })
          .alignItems(HorizontalAlign.Start)
          .position({
            x: (item.left / this.visualImageWidth * 100).toFixed(2) + '%',
            y: (item.top / this.visualImageHeight * 100).toFixed(2) + '%'
          })
        }, (item: VisualDetection): string => item.classId + ':' + item.left.toFixed(1) + ':' + item.top.toFixed(1))
      }
      .width('100%').height(260).margin({ top: 6 }).clip(true)
    }
    Button() {
      Text(this.mindSporeRunning ? 'NNRT 回归与压测中...' : 'NNRT/NPU：5图回归 + 持续压测（约30秒）')
        .fontSize(10).fontColor('#0F766E')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F0FDFA').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runMindSporeNnrtComparison())
    Button() {
      Text(this.mindSporeRunning ? 'VAD 对齐验证中...' : '真实 VAD：ORT / MindSpore 数值对齐')
        .fontSize(10).fontColor('#7C2D12')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFF7ED').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runVadParity())
    Button() {
      Text(this.mindSporeRunning ? 'VAD 算子替换验证中...' : 'VAD：LSTM 展开后 NNRT 回归')
        .fontSize(10).fontColor('#9A3412')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#FFF7ED').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runVadNoLstmParity())
    Button() {
      Text(this.mindSporeRunning ? '录音验证中...' : '真人录音 VAD 对齐（5秒）')
        .fontSize(10).fontColor('#6D28D9')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F5F3FF').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runVadMicParity())
    Button() {
      Text(this.mindSporeRunning ? 'VAD 稳定性压测中...' : 'VAD：初始化复用 + 稳定性压测（30秒）')
        .fontSize(10).fontColor('#166534')
    }.height(28).width('100%').margin({ top: 4 }).backgroundColor('#F0FDF4').borderRadius(8)
      .enabled(!this.mindSporeRunning && !this.localLlmRegressionRunning && !this.scenarioRunning)
      .onClick((): void => this.runVadStability())
  }

  // ======================== 操作 ========================

  private doExport(): void {
    try {
      const ctx = getContext();
      const perfDir: string = ctx.filesDir + '/perf';
      try { fileIo.mkdirSync(perfDir); } catch (_e) {}
      const now: number = new Date().getTime();
      MemoryScenarioRunner.init(ctx.filesDir);
      VoiceRegressionRunner.init(ctx.filesDir);
      LocalLlmRegressionRunner.init(ctx.filesDir);
      const rawMetrics: string = MetricsCollector.exportJson();
      let metrics: Object;
      try {
        metrics = JSON.parse(rawMetrics) as Object;
      } catch (parseError) {
        // Never lose the scenario report just because a legacy native metric
        // export contains malformed JSON. The next native build fixes it.
        const fallback: MetricExportFallback = {
          exportParseError: String(parseError),
          rawMetrics,
        };
        metrics = fallback as Object;
      }
      const payload: DiagnosticsExport = {
        session: {
          id: MetricsCollector.getSessionId(),
          startedAt: MetricsCollector.getSessionStartedAt(),
          exportedAt: now,
        },
        metrics,
        memoryStages: RuntimeMemoryManager.getRecentSnapshots(),
        memoryScenarios: MemoryScenarioRunner.getHistory(),
        voiceRegressions: VoiceRegressionRunner.getHistory(),
        localLlmRegressions: LocalLlmRegressionRunner.getHistory(),
      };
      const path: string = perfDir + '/diagnostics_' + now + '.json';
      const file = fileIo.openSync(path, fileIo.OpenMode.CREATE | fileIo.OpenMode.WRITE_ONLY);
      fileIo.writeSync(file.fd, JSON.stringify(payload));
      fileIo.closeSync(file);
      this.exportLog = '已导出 diagnostics_' + now + '.json';
    } catch (e) {
      this.exportLog = '导出失败: ' + String(e);
    }
    setTimeout(() => { this.exportLog = ''; }, 3000);
  }

  private showReport(): void {
    const report: string = nativeLib.getBenchmarkReport() as string;
    AlertDialog.show({
      title: '性能报告',
      message: report,
      autoCancel: true,
      confirm: { value: '关闭', action: (): void => {} },
    });
  }

  private runBenchmark(): void {
    const ts: string = new Date().toLocaleTimeString();
    const record = BenchmarkRunner.captureSnapshot('基准_' + ts);
    const m = record.metrics;
    let info: string = '快照已保存\n';
    const keys: string[] = Object.keys(m);
    for (let i: number = 0; i < keys.length; i++) {
      const v = m[keys[i]];
      if (v && v.count > 0) {
        info += ' [' + keys[i] + '] avg=' + v.avg.toFixed(3) + ' (n=' + v.count + ')';
      }
    }
    this.exportLog = info;
    setTimeout(() => { this.exportLog = '可点"前后对比"查看'; }, 4000);
  }

  private showComparison(): void {
    const report: string = BenchmarkRunner.compare('', '');
    AlertDialog.show({
      title: '性能对比',
      message: report,
      autoCancel: true,
      confirm: { value: '关闭', action: (): void => {} },
    });
  }

  private runNativeBench(): void {
    this.exportLog = 'C++ 压测中 (1000帧)...';
    try {
      const result = BenchmarkRunner.runNativeBenchmark('压测_' + new Date().toLocaleTimeString());
      this.exportLog = 'RSS:' + result.memory.rss_mb.toFixed(0) + 'MB '
        + 'Pipe:' + result.pipeline_benchmark.latency_ms.avg.toFixed(3) + 'ms '
        + '帧/秒:' + result.pipeline_benchmark.throughput.frames_per_sec.toFixed(0);
    } catch (e) {
      this.exportLog = '压测失败: ' + String(e);
    }
    setTimeout(() => { this.exportLog = '可点"对比上次"查看详情'; }, 5000);
  }

  private runMemoryScenario(): void {
    if (this.scenarioRunning || this.localLlmRegressionRunning) return;
    this.scenarioRunning = true;
    this.exportLog = '内存场景压测开始：请勿对话、切换模型或退出应用…';
    try {
      MemoryScenarioRunner.init(getContext().filesDir);
      MemoryScenarioRunner.run((status: string): void => {
        this.exportLog = status;
      }).then((report: MemoryScenarioReport): void => {
        this.scenarioRunning = false;
        this.refreshAll();
        if (!report.success) {
          this.exportLog = '场景压测失败：' + report.error;
          return;
        }
        const llmBefore: number = report.samples[0]?.rssMedianMb || 0;
        const llmLoaded: number = report.samples[1]?.rssMedianMb || 0;
        const llmReleased: number = report.samples[3]?.rssMedianMb || 0;
        const ttsLoaded: number = report.samples[4]?.rssMedianMb || 0;
        const ttsReleased: number = report.samples[5]?.rssMedianMb || 0;
        const llmFirstToken: number = report.localRuns[0]?.firstTokenMs || 0;
        const ttsColdFirst: number = report.ttsRuns[0]?.firstChunkMs || 0;
        const ttsWarmFirst: number = report.ttsRuns[1]?.firstChunkMs || 0;
        this.exportLog = '完成：LLM +' + (llmLoaded - llmBefore).toFixed(1) + 'MB，释放 ' +
          (llmLoaded - llmReleased).toFixed(1) + 'MB；TTS +' +
          (ttsLoaded - llmReleased).toFixed(1) + 'MB，释放 ' +
          (ttsLoaded - ttsReleased).toFixed(1) + 'MB；LLM首Token ' + llmFirstToken +
          'ms，TTS首包 冷/热 ' + ttsColdFirst + '/' + ttsWarmFirst +
          'ms。结果已保存 memory_scenarios.json';
      }).catch((e: Error): void => {
        this.scenarioRunning = false;
        this.exportLog = '场景压测异常：' + String(e);
      });
    } catch (e) {
      this.scenarioRunning = false;
      this.exportLog = '场景压测启动失败：' + String(e);
    }
  }

  private runVoiceRegression(): void {
    if (this.voiceRegressionRunning || this.localLlmRegressionRunning) return;
    this.voiceRegressionRunning = true;
    this.exportLog = '正在校验语音状态机、端云路由和车控安全策略…';
    try {
      VoiceRegressionRunner.init(getContext().filesDir);
      VoiceRegressionRunner.run().then((report: VoiceRegressionReport): void => {
        this.exportLog = (report.success ? '通过：' : '失败：') + report.passed + '通过 / ' +
          report.failed + '失败；' + (report.persisted ? '结果已写入 voice_regressions.json' :
            '磁盘保存失败，但本次结果仍可随诊断导出：' + report.persistError);
        this.voiceRegressionRunning = false;
        setTimeout((): void => { this.exportLog = ''; }, 6000);
      }).catch((e: Error): void => {
        this.exportLog = '语音逻辑回归异常：' + String(e);
        this.voiceRegressionRunning = false;
      });
    } catch (e) {
      this.exportLog = '语音逻辑回归异常：' + String(e);
      this.voiceRegressionRunning = false;
    }
  }

  private runLocalLlmRegression(): void {
    if (this.localLlmRegressionRunning) return;
    this.localLlmRegressionRunning = true;
    const directory: string = getContext().filesDir;
    if (DeviceDatasetRunner.hasJob(directory)) {
      DeviceDatasetRunner.run(directory, (status: string): void => {
        this.exportLog = status;
      }).catch((error: Error): void => {
        this.exportLog = error.message;
      }).finally((): void => { this.localLlmRegressionRunning = false; });
      return;
    }
    this.exportLog = '真实 GGUF 回归开始：期间请勿语音对话或切换模型…';
    try {
      LocalLlmRegressionRunner.init(getContext().filesDir);
      LocalLlmRegressionRunner.run((status: string): void => {
        this.exportLog = status;
      }).then((report: LocalLlmRegressionReport): void => {
        this.localLlmRegressionRunning = false;
        this.refreshAll();
        const disk: string = report.persisted ? '结果已写入 local_llm_regressions.json' :
          '保存失败：' + report.persistError;
        this.exportLog = (report.success ? '真实GGUF通过：' : '真实GGUF失败：') +
          report.passed + '通过 / ' + report.failed + '失败，重复=' +
          report.duplicateResponses + '；' + disk;
      }).catch((e: Error): void => {
        this.localLlmRegressionRunning = false;
        this.exportLog = '真实 GGUF 回归异常：' + String(e);
      });
    } catch (e) {
      this.localLlmRegressionRunning = false;
      this.exportLog = '真实 GGUF 回归启动失败：' + String(e);
    }
  }

  private runMindSporeLiteSmokeTest(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在准备 MindSpore Lite 模型...';
    MindSporeLiteSmokeRunner.run(getContext() as common.UIAbilityContext)
      .then((report: MindSporeLiteSmokeReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = 'MindSpore Lite 失败：' + report.error;
          return;
        }
        const top1: string = report.top5.length > 0 ?
          report.top5[0].label + ' ' + (report.top5[0].score * 100).toFixed(1) + '%' : '无结果';
        this.exportLog = 'MindSpore 图片推理成功：解码 ' + report.imageDecodeMs.toFixed(1) +
          'ms，预处理 ' + report.preprocessMs.toFixed(1) + 'ms，模型加载 ' + report.buildMs.toFixed(1) +
          'ms，冷推理 ' + report.coldPredictMs.toFixed(1) + 'ms，热推理均值 ' +
          report.warmPredictAvgMs.toFixed(1) + 'ms，Top1=' + top1;
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'MindSpore Lite 异常：' + String(e);
      });
  }

  private runMindSporeLiteBenchmark(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在对比 MindSpore Lite 线程数和 FP16...';
    MindSporeLiteSmokeRunner.runBenchmark(getContext() as common.UIAbilityContext)
      .then((report: MindSporeBenchmarkReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || report.cases.length === 0) {
          this.exportLog = 'MindSpore 对比失败：' + report.error;
          return;
        }
        let fastest: MindSporeBenchmarkCase = report.cases[0];
        let consistent: number = 0;
        for (let i: number = 0; i < report.cases.length; i++) {
          if (report.cases[i].warmPredictAvgMs < fastest.warmPredictAvgMs) fastest = report.cases[i];
          if (report.cases[i].top1SameAsBaseline) consistent++;
        }
        this.exportLog = 'MindSpore 对比完成：最快 ' + fastest.threadCount + '线程/' +
          (fastest.fp16 ? 'FP16' : 'FP32') + '，热推理 ' + fastest.warmPredictAvgMs.toFixed(1) +
          'ms；Top1=' + fastest.top1Label + '；结果一致 ' + consistent + '/' + report.cases.length;
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'MindSpore 对比异常：' + String(e);
      });
  }

  private runMindSporeLiteSustainedBenchmark(fixedCpuTrace: boolean = false): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = fixedCpuTrace ? 'MindSpore CPU 4线程 Trace 压测中...' :
      'MindSpore 持续压测中：2线程 FP16 → 4线程 FP16...';
    MindSporeLiteSmokeRunner.runSustainedBenchmark(getContext() as common.UIAbilityContext,
      fixedCpuTrace ? 60000 : 30000, fixedCpuTrace ? [4] : [2, 4])
      .then((report: MindSporeSustainedReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || report.cases.length === 0) {
          this.exportLog = 'MindSpore 持续压测失败：' + report.error;
          return;
        }
        let fastest: MindSporeSustainedCase = report.cases[0];
        for (let i: number = 1; i < report.cases.length; i++) {
          if (report.cases[i].pipeline.p95Ms < fastest.pipeline.p95Ms) fastest = report.cases[i];
        }
        this.exportLog = '持续压测完成：' + fastest.threadCount + '线程 FP16，吞吐 ' +
          fastest.throughputFps.toFixed(1) + 'FPS，Pipeline P95=' + fastest.pipeline.p95Ms.toFixed(1) +
          'ms，漂移=' + fastest.driftPercent.toFixed(1) + '%，Top1异常=' + fastest.top1Mismatches;
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'MindSpore 持续压测异常：' + String(e);
      });
  }

  private runMindSporeLitePrecisionRegression(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = 'MindSpore 多图片回归中：FP32 → FP16...';
    MindSporeLiteSmokeRunner.runPrecisionRegression(getContext() as common.UIAbilityContext)
      .then((report: MindSporePrecisionReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || report.sampleCount === 0) {
          this.exportLog = 'MindSpore 多图片回归失败：' + report.error;
          return;
        }
        this.exportLog = '多图片回归完成：Top1一致 ' + report.top1ConsistentCount + '/' +
          report.sampleCount + '，Top5平均重合=' + (report.averageTop5Overlap * 100).toFixed(1) +
          '%，最大误差=' + report.maxAbsDiff.toFixed(4) + '，FP32/FP16=' +
          report.fp32PredictAvgMs.toFixed(1) + '/' + report.fp16PredictAvgMs.toFixed(1) + 'ms';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'MindSpore 多图片回归异常：' + String(e);
      });
  }

  private runMindSporePtqComparison(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = 'PTQ 对比中：全 INT8 门禁失败后验证权重 INT8 回退...';
    MindSporeLiteSmokeRunner.runPtqComparison(getContext() as common.UIAbilityContext)
      .then((report: MindSporePtqReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || report.validationSampleCount === 0) {
          this.exportLog = 'PTQ 对比失败：' + report.error;
          return;
        }
        this.exportLog = 'PTQ 流程验证完成：模型缩小 ' + report.compressionRatio.toFixed(2) +
          'x，Top1一致 ' + report.top1ConsistentCount + '/' + report.validationSampleCount +
          '，Top5重合=' + (report.averageTop5Overlap * 100).toFixed(1) + '%，FP32/INT8=' +
          report.fp32PredictAvgMs.toFixed(1) + '/' + report.int8PredictAvgMs.toFixed(1) +
          'ms（5 张验证图，不代表正式精度）';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'PTQ 对比异常：' + String(e);
      });
  }

  private runMindSporeNnrtComparison(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = 'NNRT 验证中：5图精度回归，随后 CPU/NPU 各压测15秒...';
    MindSporeLiteSmokeRunner.runNnrtComparison(getContext() as common.UIAbilityContext)
      .then((report: MindSporeNnrtReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || report.sustainedCases.length < 2) {
          this.exportLog = 'NNRT 验证失败：' + report.error;
          return;
        }
        if (!report.nnrtBuildSuccess) {
          this.exportLog = 'NNRT 设备=' + (report.selectedDevice || '无') + '；模型未上 NPU：' + report.error;
          return;
        }
        const cpuCase: MindSporeNnrtSustainedCase = report.sustainedCases[0];
        const nnrtCase: MindSporeNnrtSustainedCase = report.sustainedCases[1];
        this.exportLog = 'NNRT=' + report.selectedDevice + '；5图Top1=' +
          report.top1ConsistentCount + '/' + report.validationSampleCount + '；CPU/NNRT=' +
          report.cpuPredictAvgMs.toFixed(1) + '/' + report.nnrtPredictAvgMs.toFixed(1) +
          'ms；持续P95=' + cpuCase.pipeline.p95Ms.toFixed(1) + '/' + nnrtCase.pipeline.p95Ms.toFixed(1) +
          'ms，漂移=' + cpuCase.driftPercent.toFixed(1) + '%/' + nnrtCase.driftPercent.toFixed(1) + '%';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'NNRT 验证异常：' + String(e);
      });
  }

  private runWeightInt8NnrtComparison(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在验证精修 Weight INT8 的 NNRT/NPU 兼容性...';
    MindSporeLiteSmokeRunner.runWeightInt8NnrtComparison(getContext() as common.UIAbilityContext)
      .then((report: MindSporeWeightInt8NnrtReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = 'Weight INT8 NNRT 不可用：' + report.error;
          return;
        }
        this.exportLog = 'Weight INT8 NNRT=' + report.selectedDevice + '，Top1=' +
          report.top1ConsistentCount + '/' + report.validationSampleCount + '，CPU/NPU=' +
          report.cpuPredictAvgMs.toFixed(1) + '/' + report.nnrtPredictAvgMs.toFixed(1) +
          'ms，加速=' + report.speedup.toFixed(2) + 'x';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'Weight INT8 NNRT 异常：' + String(e);
      });
  }

  private runEdgeDetectorNnrtComparison(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在验证 Full INT8 检测模型的 NNRT/NPU 兼容性...';
    MindSporeLiteSmokeRunner.runEdgeDetectorNnrtComparison(getContext() as common.UIAbilityContext)
      .then((report: EdgeDetectorNnrtReport): void => {
        this.mindSporeRunning = false;
        if (!report.success || !report.cpuSuccess) {
          this.exportLog = '检测模型 CPU 基准失败：' + report.error;
          return;
        }
        const npuText: string = report.nnrtSuccess ?
          '；NPU=' + report.nnrtPredictAvgMs.toFixed(1) + 'ms' : '；NPU不兼容，保持CPU';
        this.exportLog = '检测 CPU：FP32=' + report.fp32PredictAvgMs.toFixed(1) +
          'ms，INT8=' + report.cpuPredictAvgMs.toFixed(1) + 'ms，倍率=' +
          report.cpuSpeedup.toFixed(2) + 'x' + npuText;
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'Full INT8 检测 NNRT 异常：' + String(e);
      });
  }

  private pickVisualDetectionImage(): void {
    if (this.mindSporeRunning) return;
    const options: photoAccessHelper.PhotoSelectOptions = new photoAccessHelper.PhotoSelectOptions();
    options.MIMEType = photoAccessHelper.PhotoViewMIMETypes.IMAGE_TYPE;
    options.maxSelectNumber = 1;
    const picker: photoAccessHelper.PhotoViewPicker = new photoAccessHelper.PhotoViewPicker();
    picker.select(options)
      .then((selection: photoAccessHelper.PhotoSelectResult): void => {
        if (!selection.photoUris || selection.photoUris.length === 0) return;
        this.visualImageUri = selection.photoUris[0];
        this.visualDetections = [];
        this.mindSporeRunning = true;
        this.exportLog = '正在执行 Native 预处理、FP32 推理、解码和 NMS...';
        MindSporeLiteSmokeRunner.runVisualDetection(
          getContext() as common.UIAbilityContext, this.visualImageUri)
          .then((report: VisualDetectionReport): void => {
            this.mindSporeRunning = false;
            if (!report.success) {
              this.exportLog = '图片检测失败：' + report.error;
              return;
            }
            this.visualImageWidth = report.width;
            this.visualImageHeight = report.height;
            this.visualDetections = report.detections;
            this.exportLog = '检测完成：' + report.detections.length + ' 个目标，预处理/推理=' +
              report.preprocessMs.toFixed(1) + '/' + report.predictMs.toFixed(1) + 'ms，Build=' +
              report.buildMs.toFixed(1) + 'ms';
          })
          .catch((e: Error): void => {
            this.mindSporeRunning = false;
            this.exportLog = '图片检测异常：' + String(e);
          });
      })
      .catch((e: Error): void => {
        this.exportLog = '选择图片失败：' + String(e);
      });
  }

  private runBundledVisualDetection(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在用内置样图验证 Native 预处理、推理、解码和 NMS...';
    MindSporeLiteSmokeRunner.runBundledVisualDetection(getContext() as common.UIAbilityContext)
      .then((report: VisualDetectionReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = '内置样图检测失败：' + report.error;
          return;
        }
        const labels: string[] = [];
        for (let i: number = 0; i < report.detections.length && i < 5; i++) {
          labels.push(report.detections[i].label + ' ' +
            (report.detections[i].score * 100).toFixed(0) + '%');
        }
        this.exportLog = '样图检测通过：' + labels.join('，') + '；预处理/推理=' +
          report.preprocessMs.toFixed(1) + '/' + report.predictMs.toFixed(1) + 'ms';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = '内置样图检测异常：' + String(e);
      });
  }

  private runVadParity(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在用相同音频帧对齐 ORT 与 MindSpore VAD 的概率和循环状态...';
    MindSporeLiteSmokeRunner.runVadParity(getContext() as common.UIAbilityContext)
      .then((report: VadParityReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = 'VAD 对齐失败：' + report.error;
          return;
        }
        const nnrtResult: string = report.nnrtSuccess ?
          ('；NNRT=' + report.nnrtDecisionMatches + '/' + report.frameCount + '，' +
            report.nnrtAverageMs.toFixed(2) + 'ms') :
          ('；NNRT 不兼容：' + report.nnrtError);
        this.exportLog = 'VAD 对齐通过：判定 ' + report.decisionMatches + '/' + report.frameCount +
          '，概率最大误差=' + report.maxProbabilityDifference.toExponential(2) +
          '，ORT/MS=' + report.ortAverageMs.toFixed(2) + '/' + report.mindSporeAverageMs.toFixed(2) +
          'ms' + nnrtResult;
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'VAD 对齐异常：' + String(e);
      });
  }

  private runVadMicParity(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '请在 5 秒内说一句话，例如“你好，这是端侧 VAD 测试”...';
    MindSporeLiteSmokeRunner.runVadMicParity(getContext() as common.UIAbilityContext, 5000)
      .then((report: VadParityReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = '真人录音 VAD 对齐失败：' + report.error;
          return;
        }
        const speechResult: string = report.ortSpeechFrames > 0 ?
          ('语音帧 ORT/MS=' + report.ortSpeechFrames + '/' + report.mindSporeSpeechFrames) :
          '未检测到语音，请靠近麦克风重测';
        this.exportLog = '录音 ' + (report.audioDurationMs / 1000).toFixed(1) + 's，判定一致 ' +
          report.decisionMatches + '/' + report.frameCount + '，' + speechResult +
          '，最大概率误差=' + report.maxProbabilityDifference.toExponential(2) +
          '，ORT/MS=' + report.ortAverageMs.toFixed(2) + '/' +
          report.mindSporeAverageMs.toFixed(2) + 'ms';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = '真人录音 VAD 验证异常：' + String(e);
      });
  }

  private runVadNoLstmParity(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在验证 LSTM 展开后的 VAD CPU/NPU 数值与决策...';
    MindSporeLiteSmokeRunner.runVadNoLstmParity(getContext() as common.UIAbilityContext)
      .then((report: VadParityReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = 'VAD LSTM 展开 CPU 回归失败：' + report.error;
          return;
        }
        if (!report.nnrtSuccess) {
          if (report.fallbackSuccess) {
            this.exportLog = 'NNRT 不兼容，已自动回退 ' + report.fallbackBackend.toUpperCase() +
              '：决策=' + report.fallbackDecisionMatches + '/' + report.frameCount +
              '，平均=' + report.fallbackAverageMs.toFixed(3) + 'ms';
          } else {
            this.exportLog = 'VAD CPU 回归通过，但自动回退失败：' + report.fallbackReason;
          }
          return;
        }
        this.exportLog = 'VAD LSTM 展开成功：CPU/NPU 决策=' + report.decisionMatches + '/' +
          report.nnrtDecisionMatches + '/' + report.frameCount + '，CPU/NPU=' +
          report.mindSporeAverageMs.toFixed(3) + '/' + report.nnrtAverageMs.toFixed(3) + 'ms';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'VAD LSTM 展开验证异常：' + String(e);
      });
  }

  private runVadStability(): void {
    if (this.mindSporeRunning) return;
    this.mindSporeRunning = true;
    this.exportLog = '正在后台持续复用同一个 VAD 模型，检查延迟、输出和内存...';
    MindSporeLiteSmokeRunner.runVadStability(getContext() as common.UIAbilityContext, 30000)
      .then((report: VadStabilityReport): void => {
        this.mindSporeRunning = false;
        if (!report.success) {
          this.exportLog = 'VAD 稳定性压测失败：' + report.error;
          return;
        }
        this.exportLog = 'VAD 稳定性通过：初始化 ' + report.initCalls + ' 次，推理 ' +
          report.iterations + ' 次，Avg/P99=' + report.averageMs.toFixed(3) + '/' +
          report.p99Ms.toFixed(3) + 'ms，输出漂移=' + report.outputMismatches +
          '，RSS峰值增长=' + (report.rssPeakMb - report.rssLoadedMb).toFixed(1) + 'MB';
      })
      .catch((e: Error): void => {
        this.mindSporeRunning = false;
        this.exportLog = 'VAD 稳定性压测异常：' + String(e);
      });
  }

  private selectTtsThreads(numThreads: number): void {
    try {
      const applied: number = nativeLib.setTtsNumThreads(numThreads);
      this.exportLog = 'TTS 已切换为 ' + applied + ' 线程；请用相同文本各测试3轮，对比 TTS RTF';
    } catch (e) {
      this.exportLog = 'TTS 线程切换失败: ' + String(e);
    }
  }

  private showNativeComparison(): void {
    const report: string = BenchmarkRunner.compareLastTwo();
    AlertDialog.show({
      title: 'C++ 压测对比',
      message: report,
      autoCancel: true,
      confirm: { value: '关闭', action: (): void => {} },
    });
  }

  @Builder
  MiniCard(label: string, latest: string, avg: string, hasAvg: boolean): void {
    Column() {
      Text(latest).fontSize(12).fontWeight('700').fontColor('#1F2937')
      Text(label).fontSize(8).fontColor('#9CA3AF')
      if (hasAvg) {
        Text('avg ' + avg).fontSize(7).fontColor('#6B7280').margin({ top: 1 })
      }
    }
    .layoutWeight(1).alignItems(HorizontalAlign.Center)
    .padding({ top: 5, bottom: 5 }).backgroundColor('#F8F9FC').borderRadius(8)
  }

  private chartCtx: CanvasRenderingContext2D = new CanvasRenderingContext2D();

  @Builder
  MiniChart(title: string, data: number[], color: string): void {
    Column() {
      Row() {
        Text(title).fontSize(10).fontColor('#6B7280').fontWeight('500')
        Blank()
        Text(data.length + '点').fontSize(8).fontColor('#9CA3AF')
      }.width('100%').margin({ top: 6, bottom: 2 })

      Canvas(this.chartCtx)
        .width('100%').height(56)
        .backgroundColor('#FAFAFA').borderRadius(6)
        .onReady(() => {
          const w: number = 304, h: number = 56, pad: number = 4;
          const pw: number = w - pad * 2, ph: number = h - pad * 2;
          const ctx: CanvasRenderingContext2D = this.chartCtx;
          ctx.clearRect(0, 0, w, h);
          if (data.length < 2) {
            ctx.font = '10px sans-serif';
            ctx.fillStyle = '#D1D5DB';
            ctx.textAlign = 'center';
            ctx.fillText('等待数据...', w / 2, h / 2 + 3);
            return;
          }
          let mn: number = data[0], mx: number = data[0];
          for (let i: number = 1; i < data.length; i++) {
            if (data[i] < mn) mn = data[i];
            if (data[i] > mx) mx = data[i];
          }
          const rng: number = Math.max(mx - mn, 0.001);
          ctx.strokeStyle = '#F3F4F6'; ctx.lineWidth = 1;
          for (let y: number = 0; y < 3; y++) {
            const yy: number = pad + (ph / 3) * y;
            ctx.beginPath(); ctx.moveTo(pad, yy); ctx.lineTo(w - pad, yy); ctx.stroke();
          }
          ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
          const sx: number = pw / Math.max(data.length - 1, 1);
          for (let i: number = 0; i < data.length; i++) {
            const x: number = pad + i * sx;
            const y: number = pad + ph - ((data[i] - mn) / rng) * ph;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.font = '8px sans-serif'; ctx.textAlign = 'left';
          ctx.fillStyle = '#9CA3AF';
          ctx.fillText('min ' + mn.toFixed(2), pad + 2, h - 2);
          ctx.textAlign = 'right';
          ctx.fillText('max ' + mx.toFixed(2), w - pad - 2, 10);
        })
    }
    .width('100%')
  }
}
