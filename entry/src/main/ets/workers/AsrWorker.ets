import worker, { ThreadWorkerGlobalScope, MessageEvents } from '@ohos.worker';
import nativeLib from 'libnative_lib.so';
import audio from '@ohos.multimedia.audio';

console.info('OHOS_Native_ai_engine: AsrWorker loaded');

let audioCapturer: audio.AudioCapturer | null = null;
let offlineMode: boolean = false;
let captureGeneration: number = 0;
let captureStartup: Promise<void> | undefined;
let captureStop: Promise<void> | undefined;
let nativeStarted: boolean = false;
let warmedSmallCtc: boolean | undefined;

const workerPort: ThreadWorkerGlobalScope = worker.workerPort;

// Some devices abort inside NapiCapturerReadDataCallback when the voice-
// communication route is reconfigured by TTS. Pull-mode read avoids that
// system callback path while retaining the platform AEC source.
async function runCaptureLoop(capturer: audio.AudioCapturer,
  bufferSize: number, generation: number): Promise<void> {
  let firstFrame: boolean = true;
  while (generation === captureGeneration) {
    try {
      const buffer: ArrayBuffer = await capturer.read(bufferSize, true);
      if (generation !== captureGeneration) break;
      if (buffer && buffer.byteLength > 0) {
        nativeLib.feedAudio(buffer);
        // Keep the first PCM block, then acknowledge that capture really delivers data.
        if (firstFrame) {
          firstFrame = false;
          console.info('OHOS_VOICE_READY: first PCM submitted');
          workerPort.postMessage({ msgType: 'asr-ready' });
        }
      }
    } catch (err) {
      if (generation === captureGeneration) {
        console.error('OHOS_Native_ai_engine: capturer read failed: ' + String(err));
        await stopCapture(String(err));
      }
      break;
    }
  }
}

let lastPerfReportTime: number = 0;

async function startCapture(e: MessageEvents, generation: number): Promise<void> {
  const asrModelDir: string = e.data['asrModelDir'] as string;
  const vadModelPath: string = e.data['vadModelPath'] as string;
  const kwsModelPath: string = (e.data['kwsModelPath'] as string) || '';
  const useSmallCtc: boolean = e.data['useSmallCtc'] === true;
  // 离线模式参数
  offlineMode = e.data['offlineMode'] === true;
  console.info('OHOS_Native_ai_engine: AsrWorker startAssistant, asrModelDir=' + asrModelDir +
    ', vadModelPath=' + vadModelPath + ', kwsModelPath=' + kwsModelPath +
    ', offlineMode=' + offlineMode);
  if (warmedSmallCtc !== useSmallCtc) {
    nativeLib.startAssistant(asrModelDir, vadModelPath, '__prewarm__', (): void => {}, useSmallCtc);
    warmedSmallCtc = useSmallCtc;
  }
  // 1. 初始化 native Assistant 引擎
  console.info('OHOS_Native_ai_engine: AsrWorker calling native startAssistant...');
  nativeLib.startAssistant(asrModelDir, vadModelPath, kwsModelPath,
    // ASR结果回调
    (text: string, isFinal: boolean): void => {
      if (generation !== captureGeneration) return;
      console.info('OHOS_Native_ai_engine: AsrWorker ASR result: "' + text + '", isFinal=' + isFinal);
      try {
        workerPort.postMessage({
          msgType: 'asr-result',
          text: text,
          isFinal: isFinal,
          offlineMode: offlineMode
        });
      } catch (postErr) {
        console.error('OHOS_Native_ai_engine: AsrWorker postMessage failed: ' + String(postErr));
      }
    }, useSmallCtc);
  nativeStarted = true;
  console.info('OHOS_Native_ai_engine: AsrWorker native Assistant engine initialized');

  // 1b. 单独注册性能监控回调
  console.info('OHOS_Native_ai_engine: AsrWorker registering perf callback...');
  nativeLib.setPerfCallback(
    (currentRtf: number, avgRtf: number, maxRtf: number,
     latencyMs: number, vadLatencyMs: number, needsDegradation: boolean): void => {
      if (generation !== captureGeneration) return;
      try {
        // 节流：每300ms推送一次性能数据
        const now: number = Date.now();
        if (now - lastPerfReportTime < 300) return;
        lastPerfReportTime = now;

        workerPort.postMessage({
          msgType: 'perf-metrics',
          currentRtf: currentRtf,
          avgRtf: avgRtf,
          maxRtf: maxRtf,
          latencyMs: latencyMs,
          vadLatencyMs: vadLatencyMs,
          needsDegradation: needsDegradation,
          offlineMode: offlineMode
        });

        // RTF > 0.3 时自动触发降级通知
        if (needsDegradation && !offlineMode) {
          console.warn('OHOS_Native_ai_engine: AsrWorker RTF degradation triggered, switching to light model');
          workerPort.postMessage({
            msgType: 'degradation-triggered',
            reason: 'RTF=' + currentRtf.toFixed(3) + ' > 0.3 threshold'
          });
        }
      } catch (perfErr) {
        console.error('OHOS_Native_ai_engine: AsrWorker perf report failed: ' + String(perfErr));
      }
    });
  console.info('OHOS_Native_ai_engine: AsrWorker perf callback registered');

  // 2. 创建 AudioCapturer（麦克风采集 16kHz 单声道 int16）
  const audioStreamInfo: audio.AudioStreamInfo = {
    samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000,
    channels: audio.AudioChannel.CHANNEL_1,
    sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
    encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
  };
  const audioCapturerOptions: audio.AudioCapturerOptions = {
    streamInfo: audioStreamInfo,
    capturerInfo: {
      // Voice communication route enables the device/system AEC path when supported.
      source: audio.SourceType.SOURCE_TYPE_VOICE_COMMUNICATION,
      capturerFlags: 0
    }
  };
  audioCapturer = await audio.createAudioCapturer(audioCapturerOptions);
  if (generation !== captureGeneration) return;

  // 3. 使用主动读取循环，规避部分设备在通信路由重配置时的 readData 回调崩溃。
  const bufferSize: number = await audioCapturer.getBufferSize();
  if (generation !== captureGeneration) return;
  if (bufferSize <= 0) throw new Error('麦克风缓冲区不可用');

  // 4. 开始录音
  await audioCapturer.start();
  if (generation === captureGeneration) void runCaptureLoop(audioCapturer, bufferSize, generation);
}

async function cleanupCapture(error: string): Promise<void> {
  // A cancelled open may still return a capturer. Wait for it before releasing.
  try { await captureStartup; } catch (_) {}
  const capturer: audio.AudioCapturer | null = audioCapturer;
  audioCapturer = null;
  if (capturer) {
    try { await capturer.stop(); } catch (_) {}
    try { await capturer.release(); } catch (_) {}
  }
  if (nativeStarted) {
    nativeStarted = false;
    nativeLib.stopAssistant();
  }
  workerPort.postMessage({ msgType: 'asr-stopped', error });
}

async function stopCapture(error: string = ''): Promise<void> {
  if (captureStop) return captureStop;
  ++captureGeneration;
  captureStop = cleanupCapture(error);
  try { await captureStop; } finally { captureStop = undefined; }
}

workerPort.onmessage = async (e: MessageEvents): Promise<void> => {
  const msgType: string = e.data['msgType'] as string;
  if (msgType === 'stopAsr') {
    await stopCapture();
  } else if (msgType === 'startAsr' && !captureStartup && !captureStop && !audioCapturer) {
    const generation: number = ++captureGeneration;
    captureStartup = startCapture(e, generation);
    try {
      await captureStartup;
    } catch (error) {
      if (generation === captureGeneration) await stopCapture(String(error));
    } finally {
      captureStartup = undefined;
    }
  }
};
