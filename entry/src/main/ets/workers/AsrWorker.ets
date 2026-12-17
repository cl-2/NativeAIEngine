import worker, { ThreadWorkerGlobalScope, MessageEvents } from '@ohos.worker';
import nativeLib from 'libnative_lib.so';
import audio from '@ohos.multimedia.audio';

console.info('OHOS_Native_ai_engine: AsrWorker loaded');

let audioCapturer: audio.AudioCapturer | null = null;
let offlineMode: boolean = false;
let captureGeneration: number = 0;
let captureStartup: Promise<void> | undefined;
let engineStartup: Promise<void> | undefined;
let captureStop: Promise<void> | undefined;
let engineReady: boolean = false;
let finishPending: boolean = false;
const pendingPcm: ArrayBuffer[] = [];
let pendingBytes: number = 0;
// Leave room for the slower original recognizer and stay below the Native ring capacity.
const MAX_STARTUP_PCM_BYTES: number = 16000 * 2 * 15;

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
        if (engineReady) {
          nativeLib.feedAudio(buffer);
        } else {
          if (pendingBytes + buffer.byteLength > MAX_STARTUP_PCM_BYTES) {
            throw new Error('语音引擎启动超时，请重试');
          }
          pendingPcm.push(buffer);
          pendingBytes += buffer.byteLength;
        }
        // The microphone is ready as soon as a real PCM block is retained.
        if (firstFrame) {
          firstFrame = false;
          console.info('OHOS_VOICE_READY: first PCM captured buffered=' + !engineReady);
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

async function startEngine(e: MessageEvents, generation: number): Promise<void> {
  const asrModelDir: string = e.data['asrModelDir'] as string;
  const vadModelPath: string = e.data['vadModelPath'] as string;
  const useParaformer: boolean = e.data['useParaformer'] === true;
  const started = Date.now();
  await nativeLib.startAssistantAsync(asrModelDir, vadModelPath, useParaformer);
  if (generation !== captureGeneration) return;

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
  // No await while draining. New microphone reads cannot overtake cached audio.
  const bufferedMs = pendingBytes / 32;
  for (let i = 0; i < pendingPcm.length; i++) nativeLib.feedAudio(pendingPcm[i]);
  pendingPcm.length = 0;
  pendingBytes = 0;
  engineReady = true;
  if (finishPending) {
    finishPending = false;
    nativeLib.finishAsrUtterance();
  }
  console.info('OHOS_VOICE_READY: engine ready after ' + (Date.now() - started) +
    'ms buffered_pcm_ms=' + bufferedMs);
  workerPort.postMessage({ msgType: 'asr-engine-ready' });
}

async function startCapture(generation: number): Promise<void> {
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
  // Close the microphone promptly. Native cleanup runs after initialization settles.
  if (engineStartup) {
    try { await engineStartup; } catch (_) {}
    engineStartup = undefined;
    nativeLib.stopAssistant();
  }
  workerPort.postMessage({ msgType: 'asr-stopped', error });
}

async function stopCapture(error: string = ''): Promise<void> {
  if (captureStop) return captureStop;
  ++captureGeneration;
  pendingPcm.length = 0;
  pendingBytes = 0;
  engineReady = false;
  finishPending = false;
  captureStop = cleanupCapture(error);
  try { await captureStop; } finally { captureStop = undefined; }
}

workerPort.onmessage = async (e: MessageEvents): Promise<void> => {
  const msgType: string = e.data['msgType'] as string;
  if (msgType === 'stopAsr') {
    await stopCapture();
  } else if (msgType === 'finishAsrUtterance' && !captureStop) {
    if (engineReady) nativeLib.finishAsrUtterance();
    else if (engineStartup) finishPending = true;
  } else if (msgType === 'startAsr' && !captureStartup && !captureStop && !audioCapturer) {
    const generation: number = ++captureGeneration;
    offlineMode = e.data['offlineMode'] === true;
    captureStartup = startCapture(generation);
    engineStartup = startEngine(e, generation);
    engineStartup.catch((error: Error): void => {
      if (generation === captureGeneration) void stopCapture(String(error));
    });
    try {
      await captureStartup;
    } catch (error) {
      if (generation === captureGeneration) await stopCapture(String(error));
    } finally {
      captureStartup = undefined;
    }
  }
};
