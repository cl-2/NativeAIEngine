import { fileIo } from '@kit.CoreFileKit';
import { util } from '@kit.ArkTS';
import nativeLib from 'libnative_lib.so';
import { LlmManager } from './LlmManager';
import { MetricTypeId } from './MetricsCollector';
import { SpeechWorkerCoordinator, TtsWorkerEvent } from '../services/SpeechWorkerCoordinator';
import { StreamingReplySpeech } from './StreamingReplySpeech';
import { ExtractiveIntentModel, IntentModelMetadata } from './ExtractiveIntentModel';

interface IntentVector {
  id: string;
  prompt: string;
  history: string;
  utterance?: string;
  reusePrefix?: boolean;
  diagnosticTokens?: number;
  resetPrefix?: boolean;
}

interface DatasetJob {
  id: string;
  asrModel: string;
  llmBackend: string;
  audioFiles: string[];
  intents: IntentVector[];
  collectMetrics?: boolean;
  ttsTexts?: string[];
}

interface IntentObservation {
  id: string;
  text: string;
  first_ms: number;
  elapsed_ms: number;
  prompt_tokens?: number;
  generated_tokens?: number;
  prefill_ms?: number;
  decode_tps?: number;
  native_ttft_ms?: number;
}

interface TtsObservation {
  index: number;
  segments: number;
  elapsed_ms: number;
}

interface AsrRequest {
  model: string;
  modelDir: string;
  paths: string[];
  progressPath: string;
}

interface AsrObservation {
  text: string;
  elapsed_ms: number;
  audio_s: number;
}

interface AsrResult {
  model: string;
  init_ms: number;
  results: AsrObservation[];
  error?: string;
}

interface DatasetResult {
  id: string;
  error: string;
  intentProfile: string;
  intents: IntentObservation[];
  intentModelLoadMs?: number;
  asr?: AsrResult;
  tts?: TtsObservation[];
}

/** Local debug job staged by the device evaluation script. */
export class DeviceDatasetRunner {
  static hasJob(directory: string): boolean {
    try { return fileIo.accessSync(directory + '/device-eval/job.json'); } catch (_) { return false; }
  }

  static async run(directory: string, status: (value: string) => void): Promise<void> {
    const work = directory + '/device-eval';
    const job: DatasetJob = JSON.parse(fileIo.readTextSync(work + '/job.json')) as DatasetJob;
    const useMnn = job.llmBackend === 'mnn';
    const useExtractive = job.llmBackend === 'extractive';
    const result: DatasetResult = {
      id: job.id, error: '',
      intentProfile: useExtractive ? 'app-extractive-v1' : (useMnn ? 'app-mnn-greedy-96' : 'app-gguf-greedy-96'),
      intents: []
    };
    try {
      if (job.collectMetrics) nativeLib.enableDevMetrics(true);
      if (job.audioFiles.length) {
        status('真机 ASR 黄金集运行中…');
        const request: AsrRequest = {
          model: job.asrModel, modelDir: directory + '/models/asr',
          paths: job.audioFiles.map((file: string): string => work + '/wav/' + file),
          progressPath: work + '/progress'
        };
        result.asr = JSON.parse(await nativeLib.runGoldenAsr(JSON.stringify(request))) as AsrResult;
        if (result.asr.error) throw new Error(result.asr.error);
      }
      if (job.intents.length && useExtractive) {
        const started = Date.now();
        const model = this.loadExtractive(directory + '/models/intent/extractive');
        result.intentModelLoadMs = Date.now() - started;
        for (let i = 0; i < job.intents.length; i++) {
          const vector = job.intents[i];
          if (!vector.utterance) throw new Error('Missing raw intent utterance ' + vector.id);
          const begin = Date.now();
          const prediction = model.predict(vector.utterance);
          result.intents.push({
            id: vector.id, text: JSON.stringify(prediction), first_ms: -1, elapsed_ms: Date.now() - begin
          });
          this.writeAtomic(work + '/progress', (job.audioFiles.length + i + 1).toString());
          if ((i + 1) % 16 === 0) {
            status('真机意图评估 ' + (i + 1) + '/' + job.intents.length);
            await new Promise<void>((resolve): void => { setTimeout(resolve, 0); });
          }
        }
      } else if (job.intents.length) {
        const manager = LlmManager.getInstance();
        if (!useMnn) manager.beginRuntimeLease();
        let mnnReady = false;
        try {
          if (useMnn) {
            status('正在加载 MNN 模型…');
            mnnReady = nativeLib.configureMnnDataset(directory + '/models/llm/mnn-eval/fixed-config.json');
            if (!mnnReady) throw new Error('MNN 初始化失败，请检查 ARM64 构建和测试模型文件');
          } else if (!await manager.ensureReady(status)) {
            throw new Error('本地 GGUF 初始化失败');
          }
          for (let i = 0; i < job.intents.length; i++) {
            status('真机意图评估 ' + (i + 1) + '/' + job.intents.length);
            result.intents.push(await this.generate(job.intents[i], job.collectMetrics === true));
            this.writeAtomic(work + '/progress', (job.audioFiles.length + i + 1).toString());
          }
        } finally {
          if (mnnReady) nativeLib.configureMnnDataset('');
          if (!useMnn) manager.endRuntimeLease();
        }
      }
      if (job.ttsTexts && job.ttsTexts.length > 0) {
        result.tts = await this.runFixedTts(directory, job.ttsTexts, status);
      }
    } catch (error) {
      result.error = String(error);
    }
    this.writeAtomic(work + '/result.json', JSON.stringify(result));
    status(result.error || '真机数据集评估完成');
  }

  private static loadExtractive(directory: string): ExtractiveIntentModel {
    const metadata = JSON.parse(fileIo.readTextSync(directory + '/model.json')) as IntentModelMetadata;
    const path = directory + '/weights.f32';
    const weights = new ArrayBuffer(fileIo.statSync(path).size);
    const file = fileIo.openSync(path, fileIo.OpenMode.READ_ONLY);
    try {
      if (fileIo.readSync(file.fd, weights) !== weights.byteLength) {
        throw new Error('Incomplete extractive intent weights');
      }
    } finally {
      fileIo.closeSync(file);
    }
    const encoder = util.TextEncoder.create('utf-8');
    return new ExtractiveIntentModel(metadata, new Float32Array(weights),
      (value: string): Uint8Array => encoder.encodeInto(value));
  }

  private static writeAtomic(path: string, text: string): void {
    const file = fileIo.openSync(path + '.tmp', fileIo.OpenMode.CREATE |
      fileIo.OpenMode.WRITE_ONLY | fileIo.OpenMode.TRUNC);
    try { fileIo.writeSync(file.fd, text); } finally { fileIo.closeSync(file); }
    fileIo.renameSync(path + '.tmp', path);
  }

  // Exercise the same text splitter, synthesis Worker and AudioRenderer as
  // continuous conversation, with fixed text already available to the producer.
  private static async runFixedTts(directory: string, texts: string[],
    status: (value: string) => void): Promise<TtsObservation[]> {
    const workers = new SpeechWorkerCoordinator();
    const observations: TtsObservation[] = [];
    nativeLib.releaseTtsEngine();
    if (nativeLib.setTtsNumThreads(4) !== 4) throw new Error('Cannot set TTS benchmark threads');
    nativeLib.beginTtsLifecycleLease();
    try {
      for (let i = 0; i < texts.length; i++) {
        status('固定 TTS 播放 ' + (i + 1) + '/' + texts.length);
        const result = await this.playFixedText(workers, directory + '/models/tts', texts[i], i + 1);
        observations.push(result);
        this.writeAtomic(directory + '/device-eval/progress', (i + 1).toString());
        await new Promise<void>((resolve): void => { setTimeout(resolve, 500); });
      }
      return observations;
    } finally {
      workers.releaseTtsRenderer();
      nativeLib.endTtsLifecycleLease();
    }
  }

  private static playFixedText(workers: SpeechWorkerCoordinator, modelDir: string,
    text: string, epoch: number): Promise<TtsObservation> {
    return new Promise<TtsObservation>((resolve, reject): void => {
      const begin = Date.now();
      let segments = 0;
      let submitFailed = false;
      const timer = setTimeout((): void => {
        workers.sendTtsCommand('stopTts', epoch);
        reject(new Error('TTS benchmark timeout'));
      }, 120000);
      workers.initializeTts((event: TtsWorkerEvent): void => {
        if (event.type !== 'stopped' || event.epoch !== epoch) return;
        clearTimeout(timer);
        if (event.reason !== 'completed') {
          reject(new Error('TTS benchmark stopped: ' + event.reason));
          return;
        }
        console.info('OHOS_PERF_JOB: tts end epoch=' + epoch);
        resolve({ index: epoch, segments, elapsed_ms: Date.now() - begin });
      });
      console.info('OHOS_PERF_JOB: tts begin epoch=' + epoch);
      const speech = new StreamingReplySpeech();
      const enqueue = (segment: string): boolean => {
        if (!workers.startTts(segment, modelDir, 1.0, epoch, true)) {
          submitFailed = true;
          return false;
        }
        segments++;
        return true;
      };
      speech.append(text, enqueue);
      speech.finish(text, enqueue);
      if (submitFailed || !speech.hasAudio) {
        workers.sendTtsCommand('stopTts', epoch);
        clearTimeout(timer);
        reject(new Error('TTS benchmark could not submit text'));
        return;
      }
      workers.sendTtsCommand('finishTtsStream', epoch);
    });
  }

  private static generate(vector: IntentVector, collectMetrics: boolean): Promise<IntentObservation> {
    return new Promise<IntentObservation>((resolve, reject): void => {
      const begin = Date.now();
      let first = -1;
      const timer = setTimeout((): void => { reject(new Error('请求超时 ' + vector.id)); }, 120000);
      try {
        if (vector.resetPrefix) nativeLib.invalidateLocalLlmPrefix();
        const diagnostic = vector.diagnosticTokens ?? 0;
        if (diagnostic > 0 && nativeLib.setLocalLlmDiagnosticTokens(diagnostic) !== diagnostic) {
          throw new Error('Cannot set fixed diagnostic output length');
        }
        nativeLib.callLocalLlm(vector.prompt, vector.history, (token: string): void => {
          if (first < 0 && token) first = Date.now() - begin;
        }, (text: string, success: boolean): void => {
          clearTimeout(timer);
          if (success || (first < 0 && !text && !collectMetrics)) {
            const result: IntentObservation = { id: vector.id, text, first_ms: first, elapsed_ms: Date.now() - begin };
            if (collectMetrics) {
              result.prompt_tokens = nativeLib.getMetricLatest(MetricTypeId.LlmPromptTokens);
              result.generated_tokens = nativeLib.getMetricLatest(MetricTypeId.LlmGeneratedTokens);
              result.prefill_ms = nativeLib.getMetricLatest(MetricTypeId.LlmPrefillMs);
              result.decode_tps = nativeLib.getMetricLatest(MetricTypeId.LlmTokensPerSec);
              result.native_ttft_ms = nativeLib.getMetricLatest(MetricTypeId.LlmFirstTokenMs);
            }
            resolve(result);
          } else {
            reject(new Error('推理失败 ' + vector.id));
          }
        }, diagnostic === 0, vector.reusePrefix === true);
      } catch (error) {
        clearTimeout(timer);
        reject(new Error(String(error)));
      }
    });
  }
}
