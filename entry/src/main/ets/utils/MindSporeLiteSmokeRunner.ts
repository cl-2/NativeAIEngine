import { abilityAccessCtrl, common, Permissions } from '@kit.AbilityKit';
import audio from '@ohos.multimedia.audio';
import { image } from '@kit.ImageKit';
import { util } from '@kit.ArkTS';
import { fileIo } from '@kit.CoreFileKit';
import { thermal } from '@kit.BasicServicesKit';
import nativeLib from 'libnative_lib.so';

interface NativeTensorResult {
  name: string;
  dataType: number;
  format: number;
  shape: number[];
  elementCount: number;
  dataSize: number;
  values: number[];
}

interface NativeMindSporeResult {
  success: boolean;
  error: string;
  elapsedMs: number;
  preprocessMs: number;
  requestedBackend: string;
  backend: string;
  deviceName: string;
  deviceId: string;
  fallbackOccurred: boolean;
  fallbackReason: string;
  tensors: NativeTensorResult[];
}

interface NativeDetectionResult extends NativeMindSporeResult {
  detections: VisualDetection[];
}

export interface VisualDetection {
  classId: number;
  label: string;
  score: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface VisualDetectionReport {
  success: boolean;
  error: string;
  imageUri: string;
  width: number;
  height: number;
  buildMs: number;
  preprocessMs: number;
  predictMs: number;
  detections: VisualDetection[];
}

export interface MindSporeNnrtDevice {
  id: string;
  type: number;
  name: string;
}

export interface MindSporeNnrtReport {
  success: boolean;
  error: string;
  devices: MindSporeNnrtDevice[];
  selectedDevice: string;
  nnrtBuildSuccess: boolean;
  cpuBuildMs: number;
  nnrtBuildMs: number;
  cpuPredictAvgMs: number;
  nnrtPredictAvgMs: number;
  speedup: number;
  top1Consistent: boolean;
  maxAbsDiff: number;
  autoBackend: string;
  autoFallbackOccurred: boolean;
  forcedFallbackBackend: string;
  forcedFallbackReason: string;
  forcedFallbackPredictSuccess: boolean;
  forcedFallbackTop1Consistent: boolean;
  validationSampleCount: number;
  top1ConsistentCount: number;
  averageTop5Overlap: number;
  regressionMeanAbsDiff: number;
  sustainedDurationMsPerBackend: number;
  sustainedCases: MindSporeNnrtSustainedCase[];
}

export interface MindSporeWeightInt8NnrtReport {
  success: boolean;
  error: string;
  selectedDevice: string;
  cpuBuildMs: number;
  nnrtBuildMs: number;
  cpuPredictAvgMs: number;
  nnrtPredictAvgMs: number;
  speedup: number;
  validationSampleCount: number;
  top1ConsistentCount: number;
  averageTop5Overlap: number;
  maxAbsDiff: number;
}

export interface EdgeDetectorNnrtReport {
  success: boolean;
  cpuSuccess: boolean;
  nnrtSuccess: boolean;
  error: string;
  selectedDevice: string;
  modelBytes: number;
  fp32ModelBytes: number;
  fp32BuildMs: number;
  fp32PredictAvgMs: number;
  cpuBuildMs: number;
  nnrtBuildMs: number;
  cpuPredictAvgMs: number;
  nnrtPredictAvgMs: number;
  cpuSpeedup: number;
  maxFp32Int8Diff: number;
  speedup: number;
  maxOutputDiff: number;
}

export interface MindSporeNnrtSustainedCase {
  backend: string;
  durationMs: number;
  iterations: number;
  throughputFps: number;
  predict: MindSporeLatencyStats;
  pipeline: MindSporeLatencyStats;
  driftPercent: number;
  top1Checks: number;
  top1Mismatches: number;
  rssBeforeMb: number;
  rssLoadedMb: number;
  rssPeakMb: number;
  rssAfterReleaseMb: number;
}

export interface VadParityReport {
  success: boolean;
  error: string;
  frameCount: number;
  sampleCount: number;
  audioDurationMs: number;
  decisionMatches: number;
  ortSpeechFrames: number;
  mindSporeSpeechFrames: number;
  ortBuildMs: number;
  mindSporeBuildMs: number;
  ortAverageMs: number;
  mindSporeAverageMs: number;
  maxProbabilityDifference: number;
  meanProbabilityDifference: number;
  maxStateDifference: number;
  nnrtAttempted: boolean;
  nnrtSuccess: boolean;
  nnrtError: string;
  nnrtDeviceName: string;
  nnrtBuildMs: number;
  nnrtAverageMs: number;
  nnrtDecisionMatches: number;
  nnrtMaxProbabilityDifference: number;
  nnrtMaxStateDifference: number;
  fallbackAttempted: boolean;
  fallbackSuccess: boolean;
  fallbackBackend: string;
  fallbackOccurred: boolean;
  fallbackReason: string;
  fallbackBuildMs: number;
  fallbackAverageMs: number;
  fallbackDecisionMatches: number;
  fallbackMaxProbabilityDifference: number;
  fallbackMaxStateDifference: number;
  ortProbabilities: number[];
  mindSporeProbabilities: number[];
}

export interface VadStabilityReport {
  success: boolean;
  error: string;
  requestedDurationMs: number;
  actualDurationMs: number;
  initCalls: number;
  buildAttempts: number;
  initElapsedMs: number;
  backend: string;
  fallbackOccurred: boolean;
  fallbackReason: string;
  iterations: number;
  completedCycles: number;
  outputChecks: number;
  outputMismatches: number;
  maxRepeatDifference: number;
  averageMs: number;
  p95Ms: number;
  p99Ms: number;
  firstWindowAverageMs: number;
  lastWindowAverageMs: number;
  driftPercent: number;
  rssBeforeMb: number;
  rssLoadedMb: number;
  rssPeakMb: number;
  rssAfterReleaseMb: number;
}

interface NativeNnrtDeviceResult {
  success: boolean;
  devices: MindSporeNnrtDevice[];
}

export interface MindSporeClassification {
  index: number;
  label: string;
  score: number;
}

export interface MindSporeBenchmarkCase {
  threadCount: number;
  fp16: boolean;
  buildMs: number;
  coldPredictMs: number;
  warmPredictAvgMs: number;
  warmPredictMinMs: number;
  warmPredictMaxMs: number;
  preprocessAvgMs: number;
  top1Index: number;
  top1Label: string;
  top1Score: number;
  top1SameAsBaseline: boolean;
  maxAbsDiffFromBaseline: number;
}

export interface MindSporeBenchmarkReport {
  success: boolean;
  error: string;
  warmRuns: number;
  cases: MindSporeBenchmarkCase[];
}

export interface MindSporeLatencyStats {
  avgMs: number;
  minMs: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  maxMs: number;
}

export interface MindSporeSustainedCase {
  threadCount: number;
  fp16: boolean;
  durationMs: number;
  iterations: number;
  throughputFps: number;
  predict: MindSporeLatencyStats;
  preprocess: MindSporeLatencyStats;
  pipeline: MindSporeLatencyStats;
  firstWindowAvgMs: number;
  lastWindowAvgMs: number;
  firstWindowPreprocessAvgMs: number;
  lastWindowPreprocessAvgMs: number;
  firstWindowPredictAvgMs: number;
  lastWindowPredictAvgMs: number;
  thermalSamples: MindSporeThermalSample[];
  driftPercent: number;
  top1Index: number;
  top1Label: string;
  top1Checks: number;
  top1Mismatches: number;
  rssBeforeMb: number;
  rssLoadedMb: number;
  rssPeakMb: number;
  rssAfterReleaseMb: number;
}

interface MindSporeThermalSample {
  elapsedMs: number;
  level: number;
}

export interface MindSporeSustainedReport {
  success: boolean;
  error: string;
  requestedDurationMsPerCase: number;
  cases: MindSporeSustainedCase[];
}

export interface MindSporePrecisionSample {
  name: string;
  fp32Top1Index: number;
  fp32Top1Label: string;
  fp32Top1Score: number;
  fp16Top1Index: number;
  fp16Top1Label: string;
  fp16Top1Score: number;
  top1Consistent: boolean;
  top5Overlap: number;
  maxAbsDiff: number;
  meanAbsDiff: number;
  fp32PredictMs: number;
  fp16PredictMs: number;
}

export interface MindSporePrecisionReport {
  success: boolean;
  error: string;
  sampleCount: number;
  top1ConsistentCount: number;
  top1ConsistencyRate: number;
  averageTop5Overlap: number;
  maxAbsDiff: number;
  meanAbsDiff: number;
  fp32PredictAvgMs: number;
  fp16PredictAvgMs: number;
  samples: MindSporePrecisionSample[];
}

export interface MindSporePtqSample {
  name: string;
  fp32Top1Index: number;
  fp32Top1Label: string;
  int8Top1Index: number;
  int8Top1Label: string;
  top1Consistent: boolean;
  top5Overlap: number;
  maxAbsDiff: number;
  meanAbsDiff: number;
  fp32PredictMs: number;
  int8PredictMs: number;
}

export interface MindSporePtqReport {
  success: boolean;
  error: string;
  calibrationSampleCount: number;
  validationSampleCount: number;
  fp32ModelBytes: number;
  int8ModelBytes: number;
  compressionRatio: number;
  fp32BuildMs: number;
  int8BuildMs: number;
  fp32PredictAvgMs: number;
  int8PredictAvgMs: number;
  speedup: number;
  top1ConsistentCount: number;
  top1ConsistencyRate: number;
  averageTop5Overlap: number;
  maxAbsDiff: number;
  meanAbsDiff: number;
  rssBeforeMb: number;
  fp32LoadedRssMb: number;
  int8LoadedRssMb: number;
  rssAfterMb: number;
  samples: MindSporePtqSample[];
}

interface NativeMemoryPoint {
  rssKb: number;
  peakKb: number;
  threads: number;
}

export interface MindSporeLiteSmokeReport {
  success: boolean;
  error: string;
  modelPath: string;
  buildMs: number;
  imageDecodeMs: number;
  preprocessMs: number;
  coldPredictMs: number;
  warmPredictAvgMs: number;
  sourceWidth: number;
  sourceHeight: number;
  decodedWidth: number;
  decodedHeight: number;
  decodedRowStride: number;
  inputName: string;
  inputDataType: number;
  inputShape: number[];
  inputElements: number;
  inputBytes: number;
  outputName: string;
  outputDataType: number;
  outputShape: number[];
  outputElements: number;
  outputBytes: number;
  outputSum: number;
  top1Index: number;
  top1Score: number;
  top5: MindSporeClassification[];
  outputPreview: number[];
}

const RAW_MODEL_PATH: string = 'models/mindspore/mobilenetv2.ms';
const RAW_IMAGE_PATH: string = 'models/mindspore/grace_hopper.jpg';
const RAW_LABEL_PATH: string = 'models/mindspore/ImageNetLabels.txt';
const MODEL_SIZE: number = 13988384;
const RAW_PTQ_FP32_MODEL_PATH: string = 'models/mindspore/mobilenetv2_onnx_fp32.ms';
const RAW_PTQ_INT8_MODEL_PATH: string = 'models/mindspore/mobilenetv2_onnx_weight_int8_bias.ms';
const PTQ_FP32_MODEL_SIZE: number = 13976192;
const PTQ_INT8_MODEL_SIZE: number = 4066184;
const RAW_VAD_ONNX_PATH: string = 'models/vad/silero_vad.onnx';
const RAW_VAD_MS_PATH: string = 'models/vad/silero_vad.ms';
const RAW_VAD_NO_LSTM_MS_PATH: string = 'models/vad/silero_vad_no_lstm.ms';
const VAD_ONNX_SIZE: number = 643854;
const VAD_MS_SIZE: number = 661440;
const VAD_NO_LSTM_MS_SIZE: number = 670272;
const RAW_DETECTOR_INT8_MODEL_PATH: string = 'models/detector/fastestdet_full_int8.ms';
const DETECTOR_INT8_MODEL_SIZE: number = 526048;
const RAW_DETECTOR_FP32_MODEL_PATH: string = 'models/detector/fastestdet_fp32.ms';
const DETECTOR_FP32_MODEL_SIZE: number = 1032288;
const RAW_DETECTOR_DEMO_IMAGE_PATH: string = 'models/detector/fastestdet_demo.jpg';
const COCO_LABELS: string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
  'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
  'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
  'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
];
const REGRESSION_IMAGE_PATHS: string[] = [
  'models/mindspore/grace_hopper.jpg',
  'models/mindspore/yellow_labrador.jpg',
  'models/mindspore/red_sunflower.jpg',
  'models/mindspore/cat_on_snow.jpg',
  'models/mindspore/elephant.jpg',
];
const REGRESSION_IMAGE_NAMES: string[] = [
  'grace_hopper', 'yellow_labrador', 'red_sunflower', 'cat_on_snow', 'elephant'
];

interface PrecisionBaseline {
  values: number[];
  top5: MindSporeClassification[];
  predictMs: number;
}

interface PtqModelPass {
  buildMs: number;
  loadedRssMb: number;
  values: number[][];
  top5: MindSporeClassification[][];
  predictTimes: number[];
}

interface NnrtModelPass {
  buildMs: number;
  predictTimes: number[];
  values: number[];
  backend: string;
  fallbackOccurred: boolean;
  fallbackReason: string;
}

interface NnrtRegressionPass {
  buildMs: number;
  values: number[][];
  top5: MindSporeClassification[][];
  predictTimes: number[];
}

export class MindSporeLiteSmokeRunner {
  static async runVisualDetection(context: common.UIAbilityContext,
    imageUri: string): Promise<VisualDetectionReport> {
    try {
      const decoded: DecodedImage = await this.decodeImageUri(imageUri);
      return await this.runDecodedVisualDetection(context, imageUri, decoded);
    } catch (e) {
      return { success: false, error: String(e), imageUri, width: 0, height: 0,
        buildMs: 0, preprocessMs: 0, predictMs: 0, detections: [] };
    }
  }

  static async runBundledVisualDetection(context: common.UIAbilityContext): Promise<VisualDetectionReport> {
    try {
      const decoded: DecodedImage = await this.decodeImage(context, RAW_DETECTOR_DEMO_IMAGE_PATH);
      return await this.runDecodedVisualDetection(context, RAW_DETECTOR_DEMO_IMAGE_PATH, decoded);
    } catch (e) {
      return { success: false, error: String(e), imageUri: RAW_DETECTOR_DEMO_IMAGE_PATH,
        width: 0, height: 0, buildMs: 0, preprocessMs: 0, predictMs: 0, detections: [] };
    }
  }

  private static async runDecodedVisualDetection(context: common.UIAbilityContext,
    imageUri: string, decoded: DecodedImage): Promise<VisualDetectionReport> {
    const report: VisualDetectionReport = {
      success: false, error: '', imageUri, width: 0, height: 0,
      buildMs: 0, preprocessMs: 0, predictMs: 0, detections: [],
    };
    const modelDir: string = context.filesDir + '/models/detector';
    const modelPath: string = modelDir + '/fastestdet_fp32.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_DETECTOR_FP32_MODEL_PATH,
        modelPath, DETECTOR_FP32_MODEL_SIZE);
      report.width = decoded.width;
      report.height = decoded.height;
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false, 'cpu', '')) as NativeMindSporeResult;
      if (!init.success) throw new Error('detector build failed: ' + init.error);
      report.buildMs = init.elapsedMs;
      const raw: string = await nativeLib.runFastestDetAsync(decoded.rgba, decoded.width,
        decoded.height, decoded.rowStride, 0.25);
      const result: NativeDetectionResult = JSON.parse(raw) as NativeDetectionResult;
      if (!result.success) throw new Error(result.error || 'detector predict failed');
      report.preprocessMs = result.preprocessMs;
      report.predictMs = result.elapsedMs;
      for (let i: number = 0; i < result.detections.length; i++) {
        const item: VisualDetection = result.detections[i];
        item.label = item.classId >= 0 && item.classId < COCO_LABELS.length ?
          COCO_LABELS[item.classId] : 'class_' + item.classId;
        report.detections.push(item);
      }
      report.success = true;
      console.info('OHOS_VISUAL_DETECTION ' + JSON.stringify(report));
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_VISUAL_DETECTION ' + JSON.stringify(report));
    } finally {
      nativeLib.releaseMindSporeModel();
    }
    return report;
  }

  static async runEdgeDetectorNnrtComparison(
    context: common.UIAbilityContext): Promise<EdgeDetectorNnrtReport> {
    const report: EdgeDetectorNnrtReport = {
      success: false, cpuSuccess: false, nnrtSuccess: false,
      error: '', selectedDevice: '', modelBytes: DETECTOR_INT8_MODEL_SIZE,
      fp32ModelBytes: DETECTOR_FP32_MODEL_SIZE, fp32BuildMs: 0, fp32PredictAvgMs: 0,
      cpuBuildMs: 0, nnrtBuildMs: 0, cpuPredictAvgMs: 0, nnrtPredictAvgMs: 0,
      cpuSpeedup: 0, maxFp32Int8Diff: 0, speedup: 0, maxOutputDiff: 0,
    };
    const modelDir: string = context.filesDir + '/models/detector';
    const int8ModelPath: string = modelDir + '/fastestdet_full_int8.ms';
    const fp32ModelPath: string = modelDir + '/fastestdet_fp32.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_DETECTOR_INT8_MODEL_PATH,
        int8ModelPath, DETECTOR_INT8_MODEL_SIZE);
      await this.ensureBundledModel(context, RAW_DETECTOR_FP32_MODEL_PATH,
        fp32ModelPath, DETECTOR_FP32_MODEL_SIZE);
      const fp32: NnrtModelPass = await this.runZeroInputBackendPass(fp32ModelPath, 'cpu', '');
      report.fp32BuildMs = fp32.buildMs;
      report.fp32PredictAvgMs = this.average(fp32.predictTimes);
      const cpu: NnrtModelPass = await this.runZeroInputBackendPass(int8ModelPath, 'cpu', '');
      report.cpuBuildMs = cpu.buildMs;
      report.cpuPredictAvgMs = this.average(cpu.predictTimes);
      report.cpuSpeedup = report.cpuPredictAvgMs > 0 ?
        report.fp32PredictAvgMs / report.cpuPredictAvgMs : 0;
      report.maxFp32Int8Diff = this.maxAbsDiff(fp32.values, cpu.values);
      report.cpuSuccess = true;
      report.success = true;
      try {
        const devices: NativeNnrtDeviceResult = JSON.parse(
          nativeLib.getMindSporeNnrtDevices()) as NativeNnrtDeviceResult;
        if (!devices.devices || devices.devices.length === 0) throw new Error('NNRT device unavailable');
        let selected: MindSporeNnrtDevice = devices.devices[0];
        for (let i: number = 0; i < devices.devices.length; i++) {
          if (devices.devices[i].type === 3) { selected = devices.devices[i]; break; }
        }
        report.selectedDevice = selected.name;
        const nnrt: NnrtModelPass = await this.runZeroInputBackendPass(int8ModelPath, 'nnrt', selected.name);
        report.nnrtBuildMs = nnrt.buildMs;
        report.nnrtPredictAvgMs = this.average(nnrt.predictTimes);
        report.nnrtSuccess = true;
        report.speedup = report.nnrtPredictAvgMs > 0 ? report.cpuPredictAvgMs / report.nnrtPredictAvgMs : 0;
        report.maxOutputDiff = this.maxAbsDiff(cpu.values, nnrt.values);
      } catch (nnrtError) {
        report.error = String(nnrtError);
      }
      console.info('OHOS_EDGE_DETECTOR_NNRT ' + JSON.stringify(report));
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_EDGE_DETECTOR_NNRT ' + JSON.stringify(report));
    } finally {
      nativeLib.releaseMindSporeModel();
    }
    return report;
  }

  static async runVadMicParity(context: common.UIAbilityContext,
    durationMs: number = 5000): Promise<VadParityReport> {
    let capturer: audio.AudioCapturer | null = null;
    try {
      const permissionManager = abilityAccessCtrl.createAtManager();
      const permissions: Array<Permissions> = ['ohos.permission.MICROPHONE'];
      const permissionResult = await permissionManager.requestPermissionsFromUser(context, permissions);
      if (permissionResult.authResults[0] !== 0) throw new Error('麦克风权限被拒绝');

      const options: audio.AudioCapturerOptions = {
        streamInfo: {
          samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000,
          channels: audio.AudioChannel.CHANNEL_1,
          sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
          encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW,
        },
        capturerInfo: {
          source: audio.SourceType.SOURCE_TYPE_MIC,
          capturerFlags: 0,
        },
      };
      capturer = await audio.createAudioCapturer(options);
      const bufferSize: number = await capturer.getBufferSize();
      const chunks: ArrayBuffer[] = [];
      let totalBytes: number = 0;
      const boundedDurationMs: number = Math.max(1000, Math.min(durationMs, 10000));
      const deadline: number = Date.now() + boundedDurationMs;
      await capturer.start();
      while (Date.now() < deadline) {
        const chunk: ArrayBuffer = await capturer.read(bufferSize, true);
        if (chunk.byteLength > 0) {
          chunks.push(chunk);
          totalBytes += chunk.byteLength;
        }
      }
      await capturer.stop();
      await capturer.release();
      capturer = null;
      if (totalBytes < 2) throw new Error('未采集到 PCM 数据');

      const pcm: ArrayBuffer = new ArrayBuffer(totalBytes);
      const target: Uint8Array = new Uint8Array(pcm);
      let offset: number = 0;
      for (let index: number = 0; index < chunks.length; index++) {
        const source: Uint8Array = new Uint8Array(chunks[index]);
        target.set(source, offset);
        offset += source.byteLength;
      }

      const modelDir: string = context.filesDir + '/models/vad';
      const onnxPath: string = modelDir + '/silero_vad.onnx';
      const mindSporePath: string = modelDir + '/silero_vad.ms';
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_VAD_ONNX_PATH, onnxPath, VAD_ONNX_SIZE);
      await this.ensureBundledModel(context, RAW_VAD_MS_PATH, mindSporePath, VAD_MS_SIZE);
      const report: VadParityReport = JSON.parse(
        nativeLib.runVadPcmParity(onnxPath, mindSporePath, pcm)) as VadParityReport;
      console.info('OHOS_VAD_MIC_PARITY ' + JSON.stringify(report));
      return report;
    } catch (e) {
      if (capturer !== null) {
        try { await capturer.stop(); } catch (_stopError) {}
        try { await capturer.release(); } catch (_releaseError) {}
      }
      const report: VadParityReport = this.failedVadReport(String(e));
      console.error('OHOS_VAD_MIC_PARITY ' + JSON.stringify(report));
      return report;
    }
  }

  static async runVadParity(context: common.UIAbilityContext): Promise<VadParityReport> {
    const modelDir: string = context.filesDir + '/models/vad';
    const onnxPath: string = modelDir + '/silero_vad.onnx';
    const mindSporePath: string = modelDir + '/silero_vad.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_VAD_ONNX_PATH, onnxPath, VAD_ONNX_SIZE);
      await this.ensureBundledModel(context, RAW_VAD_MS_PATH, mindSporePath, VAD_MS_SIZE);
      const report: VadParityReport = JSON.parse(
        nativeLib.runVadParity(onnxPath, mindSporePath)) as VadParityReport;
      console.info('OHOS_VAD_PARITY ' + JSON.stringify(report));
      return report;
    } catch (e) {
      const report: VadParityReport = this.failedVadReport(String(e));
      console.error('OHOS_VAD_PARITY ' + JSON.stringify(report));
      return report;
    }
  }

  static async runVadNoLstmParity(context: common.UIAbilityContext): Promise<VadParityReport> {
    const modelDir: string = context.filesDir + '/models/vad';
    const onnxPath: string = modelDir + '/silero_vad.onnx';
    const mindSporePath: string = modelDir + '/silero_vad_no_lstm.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_VAD_ONNX_PATH, onnxPath, VAD_ONNX_SIZE);
      await this.ensureBundledModel(context, RAW_VAD_NO_LSTM_MS_PATH, mindSporePath, VAD_NO_LSTM_MS_SIZE);
      const report: VadParityReport = JSON.parse(
        nativeLib.runVadParity(onnxPath, mindSporePath)) as VadParityReport;
      console.info('OHOS_VAD_NO_LSTM_PARITY ' + JSON.stringify(report));
      return report;
    } catch (e) {
      const report: VadParityReport = this.failedVadReport(String(e));
      console.error('OHOS_VAD_NO_LSTM_PARITY ' + JSON.stringify(report));
      return report;
    }
  }

  static async runVadStability(context: common.UIAbilityContext,
    durationMs: number = 30000): Promise<VadStabilityReport> {
    const modelDir: string = context.filesDir + '/models/vad';
    const mindSporePath: string = modelDir + '/silero_vad.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_VAD_MS_PATH, mindSporePath, VAD_MS_SIZE);
      const report: VadStabilityReport = JSON.parse(
        await nativeLib.runVadStabilityAsync(mindSporePath, durationMs)) as VadStabilityReport;
      console.info('OHOS_VAD_STABILITY ' + JSON.stringify(report));
      return report;
    } catch (e) {
      const report: VadStabilityReport = {
        success: false, error: String(e), requestedDurationMs: durationMs, actualDurationMs: 0,
        initCalls: 0, buildAttempts: 0, initElapsedMs: 0, backend: '', fallbackOccurred: false,
        fallbackReason: '', iterations: 0, completedCycles: 0, outputChecks: 0,
        outputMismatches: 0, maxRepeatDifference: 0, averageMs: 0, p95Ms: 0, p99Ms: 0,
        firstWindowAverageMs: 0, lastWindowAverageMs: 0, driftPercent: 0,
        rssBeforeMb: 0, rssLoadedMb: 0, rssPeakMb: 0, rssAfterReleaseMb: 0,
      };
      console.error('OHOS_VAD_STABILITY ' + JSON.stringify(report));
      return report;
    }
  }

  private static failedVadReport(error: string): VadParityReport {
    return {
      success: false, error, frameCount: 0, sampleCount: 0, audioDurationMs: 0,
      decisionMatches: 0, ortSpeechFrames: 0, mindSporeSpeechFrames: 0,
      ortBuildMs: 0, mindSporeBuildMs: 0, ortAverageMs: 0, mindSporeAverageMs: 0,
      maxProbabilityDifference: 0, meanProbabilityDifference: 0, maxStateDifference: 0,
      nnrtAttempted: false, nnrtSuccess: false, nnrtError: '', nnrtDeviceName: '',
      nnrtBuildMs: 0, nnrtAverageMs: 0, nnrtDecisionMatches: 0,
      nnrtMaxProbabilityDifference: 0, nnrtMaxStateDifference: 0,
      fallbackAttempted: false, fallbackSuccess: false, fallbackBackend: '',
      fallbackOccurred: false, fallbackReason: '', fallbackBuildMs: 0,
      fallbackAverageMs: 0, fallbackDecisionMatches: 0,
      fallbackMaxProbabilityDifference: 0, fallbackMaxStateDifference: 0,
      ortProbabilities: [], mindSporeProbabilities: [],
    };
  }

  static async run(context: common.UIAbilityContext): Promise<MindSporeLiteSmokeReport> {
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2.ms';
    const report: MindSporeLiteSmokeReport = {
      success: false,
      error: '',
      modelPath,
      buildMs: 0,
      imageDecodeMs: 0,
      preprocessMs: 0,
      coldPredictMs: 0,
      warmPredictAvgMs: 0,
      sourceWidth: 0,
      sourceHeight: 0,
      decodedWidth: 0,
      decodedHeight: 0,
      decodedRowStride: 0,
      inputName: '',
      inputDataType: 0,
      inputShape: [],
      inputElements: 0,
      inputBytes: 0,
      outputName: '',
      outputDataType: 0,
      outputShape: [],
      outputElements: 0,
      outputBytes: 0,
      outputSum: 0,
      top1Index: -1,
      top1Score: 0,
      top5: [],
      outputPreview: [],
    };

    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureModelInstalled(context, modelPath);

      const decoded = await this.decodeDemoImage(context);
      report.imageDecodeMs = decoded.elapsedMs;
      report.sourceWidth = decoded.sourceWidth;
      report.sourceHeight = decoded.sourceHeight;
      report.decodedWidth = decoded.width;
      report.decodedHeight = decoded.height;
      report.decodedRowStride = decoded.rowStride;
      const labels: string[] = await this.loadLabels(context);

      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false)) as NativeMindSporeResult;
      report.buildMs = init.elapsedMs;
      if (!init.success) {
        report.error = init.error;
        return report;
      }
      if (init.tensors.length > 0) {
        report.inputName = init.tensors[0].name;
        report.inputDataType = init.tensors[0].dataType;
        report.inputShape = init.tensors[0].shape;
        report.inputElements = init.tensors[0].elementCount;
        report.inputBytes = init.tensors[0].dataSize;
      }

      const cold: NativeMindSporeResult = JSON.parse(
        nativeLib.runMindSporeImageInference(decoded.rgba, decoded.width, decoded.height,
          decoded.rowStride, 4096)) as NativeMindSporeResult;
      report.preprocessMs = cold.preprocessMs;
      report.coldPredictMs = cold.elapsedMs;
      if (!cold.success) {
        report.error = cold.error;
        return report;
      }
      if (cold.tensors.length > 0) {
        report.outputName = cold.tensors[0].name;
        report.outputDataType = cold.tensors[0].dataType;
        report.outputShape = cold.tensors[0].shape;
        report.outputElements = cold.tensors[0].elementCount;
        report.outputBytes = cold.tensors[0].dataSize;
        const values: number[] = cold.tensors[0].values;
        report.outputPreview = values.slice(0, 8);
        if (values.length > 0) {
          report.top1Index = 0;
          report.top1Score = values[0];
          for (let i: number = 0; i < values.length; i++) {
            report.outputSum += values[i];
            if (values[i] > report.top1Score) {
              report.top1Index = i;
              report.top1Score = values[i];
            }
          }
          report.top5 = this.findTop5(values, labels);
        }
      }

      let warmTotal: number = 0;
      const warmRuns: number = 3;
      for (let i: number = 0; i < warmRuns; i++) {
        const warm: NativeMindSporeResult = JSON.parse(
          nativeLib.runMindSporeImageInference(decoded.rgba, decoded.width, decoded.height,
            decoded.rowStride, 0)) as NativeMindSporeResult;
        if (!warm.success) {
          report.error = warm.error;
          return report;
        }
        warmTotal += warm.elapsedMs;
      }
      report.warmPredictAvgMs = warmTotal / warmRuns;
      report.success = true;
      console.info('OHOS_MINDSPORE_REPORT ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_REPORT ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runBenchmark(context: common.UIAbilityContext): Promise<MindSporeBenchmarkReport> {
    const report: MindSporeBenchmarkReport = { success: false, error: '', warmRuns: 10, cases: [] };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2.ms';
    let baselineValues: number[] = [];
    let baselineTop1: number = -1;
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureModelInstalled(context, modelPath);
      const decoded: DecodedImage = await this.decodeDemoImage(context);
      const labels: string[] = await this.loadLabels(context);
      const benchmarkThreads: number[] = [1, 1, 2, 2, 4, 4];
      const benchmarkFp16: boolean[] = [false, true, false, true, false, true];

      for (let caseIndex: number = 0; caseIndex < benchmarkThreads.length; caseIndex++) {
        const threadCount: number = benchmarkThreads[caseIndex];
        const fp16: boolean = benchmarkFp16[caseIndex];
        try {
            const init: NativeMindSporeResult = JSON.parse(
              nativeLib.initMindSporeModel(modelPath, threadCount, fp16)) as NativeMindSporeResult;
            if (!init.success) throw new Error(init.error);

            const cold: NativeMindSporeResult = JSON.parse(
              nativeLib.runMindSporeImageInference(decoded.rgba, decoded.width, decoded.height,
                decoded.rowStride, 4096)) as NativeMindSporeResult;
            if (!cold.success || cold.tensors.length === 0) {
              throw new Error(cold.error.length > 0 ? cold.error : 'model produced no output');
            }
            const values: number[] = cold.tensors[0].values;
            const top5: MindSporeClassification[] = this.findTop5(values, labels);
            if (top5.length === 0) throw new Error('model produced no classification scores');
            if (baselineValues.length === 0) {
              baselineValues = values.slice();
              baselineTop1 = top5[0].index;
            }

            let warmTotal: number = 0;
            let preprocessTotal: number = cold.preprocessMs;
            let warmMin: number = Number.MAX_VALUE;
            let warmMax: number = 0;
            for (let run: number = 0; run < report.warmRuns; run++) {
              const warm: NativeMindSporeResult = JSON.parse(
                nativeLib.runMindSporeImageInference(decoded.rgba, decoded.width, decoded.height,
                  decoded.rowStride, 0)) as NativeMindSporeResult;
              if (!warm.success) throw new Error(warm.error);
              warmTotal += warm.elapsedMs;
              preprocessTotal += warm.preprocessMs;
              warmMin = Math.min(warmMin, warm.elapsedMs);
              warmMax = Math.max(warmMax, warm.elapsedMs);
            }
            report.cases.push({
              threadCount,
              fp16,
              buildMs: init.elapsedMs,
              coldPredictMs: cold.elapsedMs,
              warmPredictAvgMs: warmTotal / report.warmRuns,
              warmPredictMinMs: warmMin,
              warmPredictMaxMs: warmMax,
              preprocessAvgMs: preprocessTotal / (report.warmRuns + 1),
              top1Index: top5[0].index,
              top1Label: top5[0].label,
              top1Score: top5[0].score,
              top1SameAsBaseline: top5[0].index === baselineTop1,
              maxAbsDiffFromBaseline: this.maxAbsDiff(values, baselineValues),
            });
        } finally {
          nativeLib.releaseMindSporeModel();
        }
      }
      report.success = true;
      console.info('OHOS_MINDSPORE_BENCHMARK ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_BENCHMARK ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runSustainedBenchmark(context: common.UIAbilityContext,
    durationMsPerCase: number = 30000,
    threadCounts: number[] = [2, 4]): Promise<MindSporeSustainedReport> {
    const durationMs: number = Math.max(5000, Math.min(durationMsPerCase, 120000));
    const report: MindSporeSustainedReport = {
      success: false,
      error: '',
      requestedDurationMsPerCase: durationMs,
      cases: [],
    };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureModelInstalled(context, modelPath);
      const decoded: DecodedImage = await this.decodeDemoImage(context);
      const labels: string[] = await this.loadLabels(context);

      for (let caseIndex: number = 0; caseIndex < threadCounts.length; caseIndex++) {
        const threadCount: number = threadCounts[caseIndex];
        const rssBeforeMb: number = this.readRssMb();
        let rssLoadedMb: number = 0;
        let rssPeakMb: number = rssBeforeMb;
        let caseResult: MindSporeSustainedCase | undefined = undefined;
        try {
          const init: NativeMindSporeResult = JSON.parse(
            nativeLib.initMindSporeModel(modelPath, threadCount, true)) as NativeMindSporeResult;
          if (!init.success) throw new Error(init.error);
          rssLoadedMb = this.readRssMb();
          rssPeakMb = Math.max(rssPeakMb, rssLoadedMb);

          const cold: NativeMindSporeResult = JSON.parse(
            nativeLib.runMindSporeImageInference(decoded.rgba, decoded.width, decoded.height,
              decoded.rowStride, 4096)) as NativeMindSporeResult;
          if (!cold.success || cold.tensors.length === 0) {
            throw new Error(cold.error.length > 0 ? cold.error : 'model produced no output');
          }
          const initialTop: MindSporeClassification[] = this.findTop5(cold.tensors[0].values, labels);
          if (initialTop.length === 0) throw new Error('model produced no classification scores');
          const baselineTop1: number = initialTop[0].index;
          const predictValues: number[] = [];
          const preprocessValues: number[] = [];
          const pipelineValues: number[] = [];
          let top1Checks: number = 1;
          let top1Mismatches: number = 0;
          let iterations: number = 0;
          const startedAt: number = Date.now();
          const thermalSamples: MindSporeThermalSample[] = [];
          let nextThermalSampleMs: number = 0;

          while (Date.now() - startedAt < durationMs) {
            const sinceStartMs: number = Date.now() - startedAt;
            if (sinceStartMs >= nextThermalSampleMs) {
              nextThermalSampleMs = sinceStartMs + 5000;
              try {
                thermalSamples.push({ elapsedMs: sinceStartMs, level: thermal.getLevel() });
              } catch (_) {
                // Thermal diagnostics are optional on some devices.
              }
            }
            const inspectOutput: boolean = iterations % 100 === 0;
            const runJson: string = await nativeLib.runMindSporeImageInferenceAsync(decoded.rgba,
              decoded.width, decoded.height, decoded.rowStride, inspectOutput ? 4096 : 0);
            const run: NativeMindSporeResult = JSON.parse(runJson) as NativeMindSporeResult;
            if (!run.success) throw new Error(run.error);
            predictValues.push(run.elapsedMs);
            preprocessValues.push(run.preprocessMs);
            pipelineValues.push(run.elapsedMs + run.preprocessMs);
            iterations++;

            if (inspectOutput && run.tensors.length > 0) {
              const currentTop: MindSporeClassification[] = this.findTop5(run.tensors[0].values, labels);
              top1Checks++;
              if (currentTop.length === 0 || currentTop[0].index !== baselineTop1) top1Mismatches++;
            }
            if (iterations % 50 === 0) {
              rssPeakMb = Math.max(rssPeakMb, this.readRssMb());
            }
          }

          const actualDurationMs: number = Date.now() - startedAt;
          const windowSize: number = Math.min(100, pipelineValues.length);
          const lastWindowStart: number = pipelineValues.length - windowSize;
          const firstWindow: number[] = pipelineValues.slice(0, windowSize);
          const lastWindow: number[] = pipelineValues.slice(lastWindowStart);
          const firstWindowAvgMs: number = this.average(firstWindow);
          const lastWindowAvgMs: number = this.average(lastWindow);
          caseResult = {
            threadCount,
            fp16: true,
            durationMs: actualDurationMs,
            iterations,
            throughputFps: iterations * 1000 / actualDurationMs,
            predict: this.summarize(predictValues),
            preprocess: this.summarize(preprocessValues),
            pipeline: this.summarize(pipelineValues),
            firstWindowAvgMs,
            lastWindowAvgMs,
            firstWindowPreprocessAvgMs: this.average(preprocessValues.slice(0, windowSize)),
            lastWindowPreprocessAvgMs: this.average(preprocessValues.slice(lastWindowStart)),
            firstWindowPredictAvgMs: this.average(predictValues.slice(0, windowSize)),
            lastWindowPredictAvgMs: this.average(predictValues.slice(lastWindowStart)),
            thermalSamples,
            driftPercent: firstWindowAvgMs > 0 ?
              (lastWindowAvgMs / firstWindowAvgMs - 1) * 100 : 0,
            top1Index: baselineTop1,
            top1Label: initialTop[0].label,
            top1Checks,
            top1Mismatches,
            rssBeforeMb,
            rssLoadedMb,
            rssPeakMb,
            rssAfterReleaseMb: 0,
          };
        } finally {
          nativeLib.releaseMindSporeModel();
        }
        if (caseResult !== undefined) {
          await this.sleep(100);
          caseResult.rssAfterReleaseMb = this.readRssMb();
          report.cases.push(caseResult);
        }
      }
      report.success = true;
      console.info('OHOS_MINDSPORE_SUSTAINED ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_SUSTAINED ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runPrecisionRegression(context: common.UIAbilityContext): Promise<MindSporePrecisionReport> {
    const report: MindSporePrecisionReport = {
      success: false,
      error: '',
      sampleCount: 0,
      top1ConsistentCount: 0,
      top1ConsistencyRate: 0,
      averageTop5Overlap: 0,
      maxAbsDiff: 0,
      meanAbsDiff: 0,
      fp32PredictAvgMs: 0,
      fp16PredictAvgMs: 0,
      samples: [],
    };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureModelInstalled(context, modelPath);
      const labels: string[] = await this.loadLabels(context);
      const decodedImages: DecodedImage[] = [];
      for (let i: number = 0; i < REGRESSION_IMAGE_PATHS.length; i++) {
        decodedImages.push(await this.decodeImage(context, REGRESSION_IMAGE_PATHS[i]));
      }

      const baselines: PrecisionBaseline[] = [];
      const fp32Times: number[] = [];
      let init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false)) as NativeMindSporeResult;
      if (!init.success) throw new Error(init.error);
      let warmupJson: string = await nativeLib.runMindSporeImageInferenceAsync(decodedImages[0].rgba,
        decodedImages[0].width, decodedImages[0].height, decodedImages[0].rowStride, 0);
      let warmup: NativeMindSporeResult = JSON.parse(warmupJson) as NativeMindSporeResult;
      if (!warmup.success) throw new Error(warmup.error || 'FP32 warmup failed');
      for (let i: number = 0; i < decodedImages.length; i++) {
        const decoded: DecodedImage = decodedImages[i];
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(decoded.rgba,
          decoded.width, decoded.height, decoded.rowStride, 4096);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) throw new Error(run.error || 'FP32 output is empty');
        const values: number[] = run.tensors[0].values;
        baselines.push({ values, top5: this.findTop5(values, labels), predictMs: run.elapsedMs });
        fp32Times.push(run.elapsedMs);
      }
      nativeLib.releaseMindSporeModel();

      init = JSON.parse(nativeLib.initMindSporeModel(modelPath, 2, true)) as NativeMindSporeResult;
      if (!init.success) throw new Error(init.error);
      warmupJson = await nativeLib.runMindSporeImageInferenceAsync(decodedImages[0].rgba,
        decodedImages[0].width, decodedImages[0].height, decodedImages[0].rowStride, 0);
      warmup = JSON.parse(warmupJson) as NativeMindSporeResult;
      if (!warmup.success) throw new Error(warmup.error || 'FP16 warmup failed');
      const fp16Times: number[] = [];
      let top5OverlapTotal: number = 0;
      let meanAbsDiffTotal: number = 0;
      for (let i: number = 0; i < decodedImages.length; i++) {
        const decoded: DecodedImage = decodedImages[i];
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(decoded.rgba,
          decoded.width, decoded.height, decoded.rowStride, 4096);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) throw new Error(run.error || 'FP16 output is empty');
        const values: number[] = run.tensors[0].values;
        const top5: MindSporeClassification[] = this.findTop5(values, labels);
        const baseline: PrecisionBaseline = baselines[i];
        const top1Consistent: boolean = baseline.top5.length > 0 && top5.length > 0 &&
          baseline.top5[0].index === top5[0].index;
        const overlap: number = this.topKOverlap(baseline.top5, top5);
        const sampleMaxDiff: number = this.maxAbsDiff(values, baseline.values);
        const sampleMeanDiff: number = this.meanAbsDiff(values, baseline.values);
        if (top1Consistent) report.top1ConsistentCount++;
        top5OverlapTotal += overlap;
        meanAbsDiffTotal += sampleMeanDiff;
        report.maxAbsDiff = Math.max(report.maxAbsDiff, sampleMaxDiff);
        fp16Times.push(run.elapsedMs);
        report.samples.push({
          name: REGRESSION_IMAGE_NAMES[i],
          fp32Top1Index: baseline.top5[0].index,
          fp32Top1Label: baseline.top5[0].label,
          fp32Top1Score: baseline.top5[0].score,
          fp16Top1Index: top5[0].index,
          fp16Top1Label: top5[0].label,
          fp16Top1Score: top5[0].score,
          top1Consistent,
          top5Overlap: overlap,
          maxAbsDiff: sampleMaxDiff,
          meanAbsDiff: sampleMeanDiff,
          fp32PredictMs: baseline.predictMs,
          fp16PredictMs: run.elapsedMs,
        });
      }
      report.sampleCount = report.samples.length;
      report.top1ConsistencyRate = report.sampleCount > 0 ?
        report.top1ConsistentCount / report.sampleCount : 0;
      report.averageTop5Overlap = report.sampleCount > 0 ? top5OverlapTotal / report.sampleCount : 0;
      report.meanAbsDiff = report.sampleCount > 0 ? meanAbsDiffTotal / report.sampleCount : 0;
      report.fp32PredictAvgMs = this.average(fp32Times);
      report.fp16PredictAvgMs = this.average(fp16Times);
      report.success = true;
      console.info('OHOS_MINDSPORE_PRECISION ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_PRECISION ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runPtqComparison(context: common.UIAbilityContext): Promise<MindSporePtqReport> {
    const report: MindSporePtqReport = {
      success: false,
      error: '',
      calibrationSampleCount: 0,
      validationSampleCount: 0,
      fp32ModelBytes: PTQ_FP32_MODEL_SIZE,
      int8ModelBytes: PTQ_INT8_MODEL_SIZE,
      compressionRatio: PTQ_FP32_MODEL_SIZE / PTQ_INT8_MODEL_SIZE,
      fp32BuildMs: 0,
      int8BuildMs: 0,
      fp32PredictAvgMs: 0,
      int8PredictAvgMs: 0,
      speedup: 0,
      top1ConsistentCount: 0,
      top1ConsistencyRate: 0,
      averageTop5Overlap: 0,
      maxAbsDiff: 0,
      meanAbsDiff: 0,
      rssBeforeMb: 0,
      fp32LoadedRssMb: 0,
      int8LoadedRssMb: 0,
      rssAfterMb: 0,
      samples: [],
    };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const fp32Path: string = modelDir + '/mobilenetv2_onnx_fp32.ms';
    const int8Path: string = modelDir + '/mobilenetv2_onnx_weight_int8_bias.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_PTQ_FP32_MODEL_PATH, fp32Path, PTQ_FP32_MODEL_SIZE);
      await this.ensureBundledModel(context, RAW_PTQ_INT8_MODEL_PATH, int8Path, PTQ_INT8_MODEL_SIZE);
      const decodedImages: DecodedImage[] = [];
      for (let i: number = 0; i < REGRESSION_IMAGE_PATHS.length; i++) {
        decodedImages.push(await this.decodeImage(context, REGRESSION_IMAGE_PATHS[i]));
      }
      const labels: string[] = await this.loadLabels(context);
      report.rssBeforeMb = this.readRssMb();
      const fp32: PtqModelPass = await this.runPtqModelPass(fp32Path, decodedImages, labels);
      const int8: PtqModelPass = await this.runPtqModelPass(int8Path, decodedImages, labels);
      report.rssAfterMb = this.readRssMb();
      report.fp32BuildMs = fp32.buildMs;
      report.int8BuildMs = int8.buildMs;
      report.fp32LoadedRssMb = fp32.loadedRssMb;
      report.int8LoadedRssMb = int8.loadedRssMb;
      report.fp32PredictAvgMs = this.average(fp32.predictTimes);
      report.int8PredictAvgMs = this.average(int8.predictTimes);
      report.speedup = report.int8PredictAvgMs > 0 ? report.fp32PredictAvgMs / report.int8PredictAvgMs : 0;
      let overlapTotal: number = 0;
      let meanDiffTotal: number = 0;
      for (let i: number = 0; i < decodedImages.length; i++) {
        const fp32Top5: MindSporeClassification[] = fp32.top5[i];
        const int8Top5: MindSporeClassification[] = int8.top5[i];
        const top1Consistent: boolean = fp32Top5[0].index === int8Top5[0].index;
        const overlap: number = this.topKOverlap(fp32Top5, int8Top5);
        const maxDifference: number = this.maxAbsDiff(fp32.values[i], int8.values[i]);
        const meanDifference: number = this.meanAbsDiff(fp32.values[i], int8.values[i]);
        if (top1Consistent) report.top1ConsistentCount++;
        overlapTotal += overlap;
        meanDiffTotal += meanDifference;
        report.maxAbsDiff = Math.max(report.maxAbsDiff, maxDifference);
        report.samples.push({
          name: REGRESSION_IMAGE_NAMES[i],
          fp32Top1Index: fp32Top5[0].index,
          fp32Top1Label: fp32Top5[0].label,
          int8Top1Index: int8Top5[0].index,
          int8Top1Label: int8Top5[0].label,
          top1Consistent,
          top5Overlap: overlap,
          maxAbsDiff: maxDifference,
          meanAbsDiff: meanDifference,
          fp32PredictMs: fp32.predictTimes[i],
          int8PredictMs: int8.predictTimes[i],
        });
      }
      report.validationSampleCount = report.samples.length;
      report.top1ConsistencyRate = report.validationSampleCount > 0 ?
        report.top1ConsistentCount / report.validationSampleCount : 0;
      report.averageTop5Overlap = report.validationSampleCount > 0 ?
        overlapTotal / report.validationSampleCount : 0;
      report.meanAbsDiff = report.validationSampleCount > 0 ?
        meanDiffTotal / report.validationSampleCount : 0;
      report.success = true;
      console.info('OHOS_MINDSPORE_PTQ ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_PTQ ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runNnrtComparison(context: common.UIAbilityContext): Promise<MindSporeNnrtReport> {
    const report: MindSporeNnrtReport = {
      success: false,
      error: '',
      devices: [],
      selectedDevice: '',
      nnrtBuildSuccess: false,
      cpuBuildMs: 0,
      nnrtBuildMs: 0,
      cpuPredictAvgMs: 0,
      nnrtPredictAvgMs: 0,
      speedup: 0,
      top1Consistent: false,
      maxAbsDiff: 0,
      autoBackend: '',
      autoFallbackOccurred: false,
      forcedFallbackBackend: '',
      forcedFallbackReason: '',
      forcedFallbackPredictSuccess: false,
      forcedFallbackTop1Consistent: false,
      validationSampleCount: 0,
      top1ConsistentCount: 0,
      averageTop5Overlap: 0,
      regressionMeanAbsDiff: 0,
      sustainedDurationMsPerBackend: 15000,
      sustainedCases: [],
    };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureModelInstalled(context, modelPath);
      const decoded: DecodedImage = await this.decodeImage(context, RAW_IMAGE_PATH);
      const deviceJson: string = nativeLib.getMindSporeNnrtDevices();
      const deviceResult: NativeNnrtDeviceResult = JSON.parse(deviceJson) as NativeNnrtDeviceResult;
      report.devices = deviceResult.devices || [];
      if (report.devices.length === 0) {
        report.error = '设备未暴露 NNRT 后端';
        report.success = true;
        return report;
      }
      let selected: MindSporeNnrtDevice = report.devices[0];
      for (let i: number = 0; i < report.devices.length; i++) {
        if (report.devices[i].type === 3) {
          selected = report.devices[i];
          break;
        }
      }
      report.selectedDevice = selected.name;

      const labels: string[] = await this.loadLabels(context);
      const decodedImages: DecodedImage[] = [];
      for (let i: number = 0; i < REGRESSION_IMAGE_PATHS.length; i++) {
        decodedImages.push(await this.decodeImage(context, REGRESSION_IMAGE_PATHS[i]));
      }

      const cpuRegression: NnrtRegressionPass = await this.runNnrtRegressionPass(
        modelPath, decodedImages, labels, 'cpu', '');
      const nnrtRegression: NnrtRegressionPass = await this.runNnrtRegressionPass(
        modelPath, decodedImages, labels, 'nnrt', selected.name);
      const cpu: NnrtModelPass = await this.runBackendPass(modelPath, decoded, 'cpu', '');
      report.cpuBuildMs = cpu.buildMs;
      report.cpuPredictAvgMs = this.average(cpuRegression.predictTimes);

      try {
        const nnrt: NnrtModelPass = await this.runBackendPass(modelPath, decoded, 'nnrt', selected.name);
        report.nnrtBuildSuccess = true;
        report.nnrtBuildMs = nnrt.buildMs;
        report.nnrtPredictAvgMs = this.average(nnrtRegression.predictTimes);
        report.speedup = report.nnrtPredictAvgMs > 0 ? report.cpuPredictAvgMs / report.nnrtPredictAvgMs : 0;
        let overlapTotal: number = 0;
        let meanDiffTotal: number = 0;
        for (let i: number = 0; i < decodedImages.length; i++) {
          const consistent: boolean = cpuRegression.top5[i][0].index === nnrtRegression.top5[i][0].index;
          if (consistent) report.top1ConsistentCount++;
          overlapTotal += this.topKOverlap(cpuRegression.top5[i], nnrtRegression.top5[i]);
          report.maxAbsDiff = Math.max(report.maxAbsDiff,
            this.maxAbsDiff(cpuRegression.values[i], nnrtRegression.values[i]));
          meanDiffTotal += this.meanAbsDiff(cpuRegression.values[i], nnrtRegression.values[i]);
        }
        report.validationSampleCount = decodedImages.length;
        report.top1Consistent = report.top1ConsistentCount === report.validationSampleCount;
        report.averageTop5Overlap = overlapTotal / report.validationSampleCount;
        report.regressionMeanAbsDiff = meanDiffTotal / report.validationSampleCount;

        const automatic: NnrtModelPass = await this.runBackendPass(modelPath, decoded, 'auto', '');
        report.autoBackend = automatic.backend;
        report.autoFallbackOccurred = automatic.fallbackOccurred;

        const forced: NnrtModelPass = await this.runBackendPass(
          modelPath, decoded, 'auto', '__missing_nnrt_device__');
        report.forcedFallbackBackend = forced.backend;
        report.forcedFallbackReason = forced.fallbackReason;
        report.forcedFallbackPredictSuccess = forced.values.length > 0;
        report.forcedFallbackTop1Consistent =
          this.indexOfMax(cpu.values) === this.indexOfMax(forced.values);

        const expectedCpuTop1: number[] = [];
        const expectedNnrtTop1: number[] = [];
        for (let i: number = 0; i < decodedImages.length; i++) {
          expectedCpuTop1.push(cpuRegression.top5[i][0].index);
          expectedNnrtTop1.push(nnrtRegression.top5[i][0].index);
        }
        report.sustainedCases.push(await this.runNnrtSustainedCase(modelPath, decodedImages,
          'cpu', '', expectedCpuTop1, report.sustainedDurationMsPerBackend));
        report.sustainedCases.push(await this.runNnrtSustainedCase(modelPath, decodedImages,
          'nnrt', selected.name, expectedNnrtTop1, report.sustainedDurationMsPerBackend));
      } catch (e) {
        report.error = String(e);
      }
      report.success = report.error.length === 0;
      console.info('OHOS_MINDSPORE_NNRT ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_NNRT ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  static async runWeightInt8NnrtComparison(
    context: common.UIAbilityContext): Promise<MindSporeWeightInt8NnrtReport> {
    const report: MindSporeWeightInt8NnrtReport = {
      success: false,
      error: '',
      selectedDevice: '',
      cpuBuildMs: 0,
      nnrtBuildMs: 0,
      cpuPredictAvgMs: 0,
      nnrtPredictAvgMs: 0,
      speedup: 0,
      validationSampleCount: 0,
      top1ConsistentCount: 0,
      averageTop5Overlap: 0,
      maxAbsDiff: 0,
    };
    const modelDir: string = context.filesDir + '/models/mindspore';
    const modelPath: string = modelDir + '/mobilenetv2_onnx_weight_int8_bias.ms';
    try {
      this.ensureDirectory(context.filesDir + '/models');
      this.ensureDirectory(modelDir);
      await this.ensureBundledModel(context, RAW_PTQ_INT8_MODEL_PATH, modelPath, PTQ_INT8_MODEL_SIZE);
      const deviceResult: NativeNnrtDeviceResult = JSON.parse(
        nativeLib.getMindSporeNnrtDevices()) as NativeNnrtDeviceResult;
      if (!deviceResult.devices || deviceResult.devices.length === 0) {
        throw new Error('NNRT device unavailable');
      }
      let selected: MindSporeNnrtDevice = deviceResult.devices[0];
      for (let i: number = 0; i < deviceResult.devices.length; i++) {
        if (deviceResult.devices[i].type === 3) {
          selected = deviceResult.devices[i];
          break;
        }
      }
      report.selectedDevice = selected.name;
      const labels: string[] = await this.loadLabels(context);
      const decodedImages: DecodedImage[] = [];
      for (let i: number = 0; i < REGRESSION_IMAGE_PATHS.length; i++) {
        decodedImages.push(await this.decodeImage(context, REGRESSION_IMAGE_PATHS[i]));
      }
      const cpu: NnrtRegressionPass = await this.runNnrtRegressionPass(
        modelPath, decodedImages, labels, 'cpu', '');
      const nnrt: NnrtRegressionPass = await this.runNnrtRegressionPass(
        modelPath, decodedImages, labels, 'nnrt', selected.name);
      report.cpuBuildMs = cpu.buildMs;
      report.nnrtBuildMs = nnrt.buildMs;
      report.cpuPredictAvgMs = this.average(cpu.predictTimes);
      report.nnrtPredictAvgMs = this.average(nnrt.predictTimes);
      report.speedup = report.nnrtPredictAvgMs > 0 ? report.cpuPredictAvgMs / report.nnrtPredictAvgMs : 0;
      report.validationSampleCount = decodedImages.length;
      let overlapTotal: number = 0;
      for (let i: number = 0; i < decodedImages.length; i++) {
        if (cpu.top5[i][0].index === nnrt.top5[i][0].index) report.top1ConsistentCount++;
        overlapTotal += this.topKOverlap(cpu.top5[i], nnrt.top5[i]);
        report.maxAbsDiff = Math.max(report.maxAbsDiff,
          this.maxAbsDiff(cpu.values[i], nnrt.values[i]));
      }
      report.averageTop5Overlap = report.validationSampleCount > 0 ?
        overlapTotal / report.validationSampleCount : 0;
      report.success = true;
      console.info('OHOS_MINDSPORE_WEIGHT_INT8_NNRT ' + JSON.stringify(report));
      return report;
    } catch (e) {
      report.error = String(e);
      console.error('OHOS_MINDSPORE_WEIGHT_INT8_NNRT ' + JSON.stringify(report));
      return report;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  private static async runNnrtRegressionPass(modelPath: string, images: DecodedImage[], labels: string[],
    backend: 'cpu' | 'nnrt', deviceName: string): Promise<NnrtRegressionPass> {
    try {
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false, backend, deviceName)) as NativeMindSporeResult;
      if (!init.success) throw new Error(backend + ' regression build failed: ' + init.error);
      const warmJson: string = await nativeLib.runMindSporeImageInferenceAsync(images[0].rgba,
        images[0].width, images[0].height, images[0].rowStride, 0);
      const warm: NativeMindSporeResult = JSON.parse(warmJson) as NativeMindSporeResult;
      if (!warm.success) throw new Error(backend + ' regression warmup failed: ' + warm.error);
      const pass: NnrtRegressionPass = { buildMs: init.elapsedMs, values: [], top5: [], predictTimes: [] };
      for (let i: number = 0; i < images.length; i++) {
        const item: DecodedImage = images[i];
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(item.rgba,
          item.width, item.height, item.rowStride, 4096);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) throw new Error(backend + ' regression predict failed');
        const values: number[] = run.tensors[0].values;
        const top5: MindSporeClassification[] = this.findTop5(values, labels);
        if (top5.length === 0) throw new Error(backend + ' regression output is empty');
        pass.values.push(values);
        pass.top5.push(top5);
        pass.predictTimes.push(run.elapsedMs);
      }
      return pass;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  private static async runZeroInputBackendPass(modelPath: string,
    backend: 'cpu' | 'nnrt', deviceName: string): Promise<NnrtModelPass> {
    try {
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false, backend, deviceName)) as NativeMindSporeResult;
      if (!init.success) throw new Error(backend + ' detector build failed: ' + init.error);
      let run: NativeMindSporeResult = JSON.parse(
        nativeLib.runMindSporeInference([], 0)) as NativeMindSporeResult;
      if (!run.success) throw new Error(backend + ' detector warmup failed: ' + run.error);
      const predictTimes: number[] = [];
      let values: number[] = [];
      for (let i: number = 0; i < 10; i++) {
        run = JSON.parse(nativeLib.runMindSporeInference([], i === 0 ? 4096 : 0)) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) {
          throw new Error(backend + ' detector predict failed: ' + run.error);
        }
        if (i === 0) values = run.tensors[0].values;
        predictTimes.push(run.elapsedMs);
      }
      return { buildMs: init.elapsedMs, predictTimes, values, backend: init.backend,
        fallbackOccurred: init.fallbackOccurred, fallbackReason: init.fallbackReason };
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  private static async runNnrtSustainedCase(modelPath: string, images: DecodedImage[],
    backend: 'cpu' | 'nnrt', deviceName: string, expectedTop1: number[],
    durationMs: number): Promise<MindSporeNnrtSustainedCase> {
    const rssBeforeMb: number = this.readRssMb();
    let rssLoadedMb: number = 0;
    let rssPeakMb: number = rssBeforeMb;
    let result: MindSporeNnrtSustainedCase | undefined = undefined;
    try {
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false, backend, deviceName)) as NativeMindSporeResult;
      if (!init.success) throw new Error(backend + ' sustained build failed: ' + init.error);
      rssLoadedMb = this.readRssMb();
      rssPeakMb = Math.max(rssPeakMb, rssLoadedMb);
      const warmJson: string = await nativeLib.runMindSporeImageInferenceAsync(images[0].rgba,
        images[0].width, images[0].height, images[0].rowStride, 0);
      const warm: NativeMindSporeResult = JSON.parse(warmJson) as NativeMindSporeResult;
      if (!warm.success) throw new Error(backend + ' sustained warmup failed: ' + warm.error);

      const predictTimes: number[] = [];
      const pipelineTimes: number[] = [];
      let iterations: number = 0;
      let top1Checks: number = 0;
      let top1Mismatches: number = 0;
      const startedAt: number = Date.now();
      while (Date.now() - startedAt < durationMs) {
        const imageIndex: number = iterations % images.length;
        const item: DecodedImage = images[imageIndex];
        const inspectOutput: boolean = iterations < images.length || iterations % 97 === 0;
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(item.rgba,
          item.width, item.height, item.rowStride, inspectOutput ? 4096 : 0);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success) throw new Error(backend + ' sustained predict failed: ' + run.error);
        predictTimes.push(run.elapsedMs);
        pipelineTimes.push(run.elapsedMs + run.preprocessMs);
        if (inspectOutput) {
          top1Checks++;
          if (run.tensors.length === 0 || this.indexOfMax(run.tensors[0].values) !== expectedTop1[imageIndex]) {
            top1Mismatches++;
          }
        }
        iterations++;
        if (iterations % 50 === 0) rssPeakMb = Math.max(rssPeakMb, this.readRssMb());
      }
      const actualDurationMs: number = Date.now() - startedAt;
      const windowSize: number = Math.min(100, pipelineTimes.length);
      const firstAvg: number = this.average(pipelineTimes.slice(0, windowSize));
      const lastAvg: number = this.average(pipelineTimes.slice(pipelineTimes.length - windowSize));
      result = {
        backend,
        durationMs: actualDurationMs,
        iterations,
        throughputFps: iterations * 1000 / actualDurationMs,
        predict: this.summarize(predictTimes),
        pipeline: this.summarize(pipelineTimes),
        driftPercent: firstAvg > 0 ? (lastAvg / firstAvg - 1) * 100 : 0,
        top1Checks,
        top1Mismatches,
        rssBeforeMb,
        rssLoadedMb,
        rssPeakMb,
        rssAfterReleaseMb: 0,
      };
    } finally {
      nativeLib.releaseMindSporeModel();
    }
    if (result === undefined) throw new Error(backend + ' sustained result is unavailable');
    await this.sleep(100);
    result.rssAfterReleaseMb = this.readRssMb();
    return result;
  }

  private static async runBackendPass(modelPath: string, imageData: DecodedImage,
    backend: 'cpu' | 'nnrt' | 'auto', deviceName: string): Promise<NnrtModelPass> {
    try {
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false, backend, deviceName)) as NativeMindSporeResult;
      if (!init.success) throw new Error(backend + ' build failed: ' + init.error);
      const warmupJson: string = await nativeLib.runMindSporeImageInferenceAsync(imageData.rgba,
        imageData.width, imageData.height, imageData.rowStride, 0);
      const warmup: NativeMindSporeResult = JSON.parse(warmupJson) as NativeMindSporeResult;
      if (!warmup.success) throw new Error(backend + ' warmup failed: ' + warmup.error);
      const predictTimes: number[] = [];
      let values: number[] = [];
      for (let i: number = 0; i < 5; i++) {
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(imageData.rgba,
          imageData.width, imageData.height, imageData.rowStride, i === 0 ? 4096 : 0);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) throw new Error(backend + ' predict failed: ' + run.error);
        if (i === 0) values = run.tensors[0].values;
        predictTimes.push(run.elapsedMs);
      }
      return {
        buildMs: init.elapsedMs,
        predictTimes,
        values,
        backend: init.backend,
        fallbackOccurred: init.fallbackOccurred,
        fallbackReason: init.fallbackReason,
      };
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  private static async runPtqModelPass(modelPath: string, images: DecodedImage[],
    labels: string[]): Promise<PtqModelPass> {
    try {
      const init: NativeMindSporeResult = JSON.parse(
        nativeLib.initMindSporeModel(modelPath, 2, false)) as NativeMindSporeResult;
      if (!init.success) throw new Error(init.error);
      const loadedRssMb: number = this.readRssMb();
      const warmupJson: string = await nativeLib.runMindSporeImageInferenceAsync(images[0].rgba,
        images[0].width, images[0].height, images[0].rowStride, 0);
      const warmup: NativeMindSporeResult = JSON.parse(warmupJson) as NativeMindSporeResult;
      if (!warmup.success) throw new Error(warmup.error || 'PTQ warmup failed');
      const pass: PtqModelPass = {
        buildMs: init.elapsedMs,
        loadedRssMb,
        values: [],
        top5: [],
        predictTimes: [],
      };
      for (let i: number = 0; i < images.length; i++) {
        const decoded: DecodedImage = images[i];
        const json: string = await nativeLib.runMindSporeImageInferenceAsync(decoded.rgba,
          decoded.width, decoded.height, decoded.rowStride, 4096);
        const run: NativeMindSporeResult = JSON.parse(json) as NativeMindSporeResult;
        if (!run.success || run.tensors.length === 0) {
          throw new Error(run.error || 'PTQ model output is empty');
        }
        const values: number[] = run.tensors[0].values;
        if (values.length !== 1000) throw new Error('expected 1000 ImageNet outputs, got ' + values.length);
        pass.values.push(values);
        pass.top5.push(this.findTop5(values, labels, 1));
        pass.predictTimes.push(run.elapsedMs);
      }
      return pass;
    } finally {
      nativeLib.releaseMindSporeModel();
    }
  }

  private static async ensureModelInstalled(context: common.UIAbilityContext, modelPath: string): Promise<void> {
    return this.ensureBundledModel(context, RAW_MODEL_PATH, modelPath, MODEL_SIZE);
  }

  private static async ensureBundledModel(context: common.UIAbilityContext, rawPath: string,
    modelPath: string, expectedSize: number): Promise<void> {
    try {
      if (fileIo.statSync(modelPath).size === expectedSize) return;
      fileIo.unlinkSync(modelPath);
    } catch (_) {}

    try {
      if (nativeLib.copyRawFile(rawPath, modelPath)) {
        if (fileIo.statSync(modelPath).size === expectedSize) return;
        try { fileIo.unlinkSync(modelPath); } catch (_) {}
      }
    } catch (e) {
      console.warn('OHOS_MINDSPORE native rawfile copy failed: ' + String(e));
    }

    let data: Uint8Array;
    try {
      data = await context.resourceManager.getRawFileContent(rawPath);
    } catch (e) {
      throw new Error('read bundled MindSpore model failed: ' + String(e));
    }
    if (data.byteLength !== expectedSize) {
      throw new Error('MindSpore smoke model size mismatch: ' + data.byteLength);
    }
    let file: fileIo.File;
    try {
      file = fileIo.openSync(modelPath,
        fileIo.OpenMode.CREATE | fileIo.OpenMode.WRITE_ONLY | fileIo.OpenMode.TRUNC);
    } catch (e) {
      throw new Error('open MindSpore model destination failed: ' + String(e));
    }
    try {
      fileIo.writeSync(file.fd, data);
    } catch (e) {
      throw new Error('write MindSpore model failed: ' + String(e));
    } finally {
      fileIo.closeSync(file);
    }
  }

  private static ensureDirectory(path: string): void {
    try {
      fileIo.mkdirSync(path);
    } catch (e) {
      try {
        if (fileIo.statSync(path).isDirectory()) return;
      } catch (_) {}
      throw new Error('create directory failed (' + path + '): ' + String(e));
    }
  }

  private static async decodeDemoImage(context: common.UIAbilityContext): Promise<DecodedImage> {
    return this.decodeImage(context, RAW_IMAGE_PATH);
  }

  private static async decodeImage(context: common.UIAbilityContext, rawPath: string): Promise<DecodedImage> {
    const startedAt: number = Date.now();
    const encoded: Uint8Array = await context.resourceManager.getRawFileContent(rawPath);
    const imageSource: image.ImageSource = image.createImageSource(encoded.buffer);
    try {
      const sourceInfo: image.ImageInfo = await imageSource.getImageInfo();
      const pixelMap: image.PixelMap = await imageSource.createPixelMap({
        editable: false,
        desiredSize: { width: 256, height: 256 },
        desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
      });
      try {
        const decodedInfo: image.ImageInfo = await pixelMap.getImageInfo();
        const rgba: ArrayBuffer = new ArrayBuffer(decodedInfo.stride * decodedInfo.size.height);
        await pixelMap.readPixelsToBuffer(rgba);
        return {
          rgba,
          sourceWidth: sourceInfo.size.width,
          sourceHeight: sourceInfo.size.height,
          width: decodedInfo.size.width,
          height: decodedInfo.size.height,
          rowStride: decodedInfo.stride,
          elapsedMs: Date.now() - startedAt,
        };
      } finally {
        await pixelMap.release();
      }
    } finally {
      await imageSource.release();
    }
  }

  private static async decodeImageUri(uri: string): Promise<DecodedImage> {
    const startedAt: number = Date.now();
    const file: fileIo.File = fileIo.openSync(uri, fileIo.OpenMode.READ_ONLY);
    const imageSource: image.ImageSource = image.createImageSource(file.fd);
    try {
      const sourceInfo: image.ImageInfo = await imageSource.getImageInfo();
      const longest: number = Math.max(sourceInfo.size.width, sourceInfo.size.height);
      const scale: number = longest > 1280 ? 1280 / longest : 1;
      const targetWidth: number = Math.max(1, Math.round(sourceInfo.size.width * scale));
      const targetHeight: number = Math.max(1, Math.round(sourceInfo.size.height * scale));
      const pixelMap: image.PixelMap = await imageSource.createPixelMap({
        editable: false,
        desiredSize: { width: targetWidth, height: targetHeight },
        desiredPixelFormat: image.PixelMapFormat.RGBA_8888,
      });
      try {
        const decodedInfo: image.ImageInfo = await pixelMap.getImageInfo();
        const rgba: ArrayBuffer = new ArrayBuffer(decodedInfo.stride * decodedInfo.size.height);
        await pixelMap.readPixelsToBuffer(rgba);
        return {
          rgba,
          sourceWidth: sourceInfo.size.width,
          sourceHeight: sourceInfo.size.height,
          width: decodedInfo.size.width,
          height: decodedInfo.size.height,
          rowStride: decodedInfo.stride,
          elapsedMs: Date.now() - startedAt,
        };
      } finally {
        await pixelMap.release();
      }
    } finally {
      await imageSource.release();
      fileIo.closeSync(file);
    }
  }

  private static async loadLabels(context: common.UIAbilityContext): Promise<string[]> {
    const encoded: Uint8Array = await context.resourceManager.getRawFileContent(RAW_LABEL_PATH);
    const text: string = util.TextDecoder.create('utf-8', { fatal: true }).decodeToString(encoded);
    const rawLabels: string[] = text.split('\n');
    const labels: string[] = [];
    for (let i: number = 0; i < rawLabels.length; i++) {
      const label: string = rawLabels[i].trim();
      if (label.length > 0) labels.push(label);
    }
    return labels;
  }

  private static findTop5(values: number[], labels: string[], labelOffset: number = 0): MindSporeClassification[] {
    const top: MindSporeClassification[] = [];
    for (let index: number = 0; index < values.length; index++) {
      const item: MindSporeClassification = {
        index,
        label: index + labelOffset < labels.length ? labels[index + labelOffset] : 'class_' + index,
        score: values[index],
      };
      let position: number = 0;
      while (position < top.length && top[position].score >= item.score) position++;
      if (position < 5) {
        top.splice(position, 0, item);
        if (top.length > 5) top.pop();
      }
    }
    return top;
  }

  private static maxAbsDiff(values: number[], baseline: number[]): number {
    if (values.length !== baseline.length) return Number.MAX_VALUE;
    let maxDifference: number = 0;
    for (let i: number = 0; i < values.length; i++) {
      maxDifference = Math.max(maxDifference, Math.abs(values[i] - baseline[i]));
    }
    return maxDifference;
  }

  private static indexOfMax(values: number[]): number {
    if (values.length === 0) return -1;
    let best: number = 0;
    for (let i: number = 1; i < values.length; i++) {
      if (values[i] > values[best]) best = i;
    }
    return best;
  }

  private static meanAbsDiff(values: number[], baseline: number[]): number {
    if (values.length === 0 || values.length !== baseline.length) return Number.MAX_VALUE;
    let totalDifference: number = 0;
    for (let i: number = 0; i < values.length; i++) {
      totalDifference += Math.abs(values[i] - baseline[i]);
    }
    return totalDifference / values.length;
  }

  private static topKOverlap(left: MindSporeClassification[], right: MindSporeClassification[]): number {
    if (left.length === 0 || right.length === 0) return 0;
    let matches: number = 0;
    for (let i: number = 0; i < left.length; i++) {
      for (let j: number = 0; j < right.length; j++) {
        if (left[i].index === right[j].index) {
          matches++;
          break;
        }
      }
    }
    return matches / Math.max(left.length, right.length);
  }

  private static summarize(values: number[]): MindSporeLatencyStats {
    if (values.length === 0) {
      return { avgMs: 0, minMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0 };
    }
    const sorted: number[] = values.slice().sort((left: number, right: number): number => left - right);
    return {
      avgMs: this.average(sorted),
      minMs: sorted[0],
      p50Ms: this.percentile(sorted, 0.50),
      p95Ms: this.percentile(sorted, 0.95),
      p99Ms: this.percentile(sorted, 0.99),
      maxMs: sorted[sorted.length - 1],
    };
  }

  private static percentile(sorted: number[], percentile: number): number {
    if (sorted.length === 0) return 0;
    const index: number = Math.min(sorted.length - 1,
      Math.max(0, Math.ceil(percentile * sorted.length) - 1));
    return sorted[index];
  }

  private static average(values: number[]): number {
    if (values.length === 0) return 0;
    let total: number = 0;
    for (let i: number = 0; i < values.length; i++) total += values[i];
    return total / values.length;
  }

  private static readRssMb(): number {
    try {
      const memory: NativeMemoryPoint = JSON.parse(nativeLib.getRuntimeMemorySnapshot()) as NativeMemoryPoint;
      return memory.rssKb / 1024;
    } catch (_) {
      return 0;
    }
  }

  private static sleep(ms: number): Promise<void> {
    return new Promise<void>((resolve: Function): void => {
      setTimeout((): void => resolve(), ms);
    });
  }
}

interface DecodedImage {
  rgba: ArrayBuffer;
  sourceWidth: number;
  sourceHeight: number;
  width: number;
  height: number;
  rowStride: number;
  elapsedMs: number;
}
