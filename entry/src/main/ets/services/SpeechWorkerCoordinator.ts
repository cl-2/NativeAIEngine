import worker, { MessageEvents } from '@ohos.worker';

export interface TtsWorkerEvent {
  type: string;
  reason: string;
  epoch: number;
}

export interface AsrWorkerEvent {
  type: string;
  text: string;
  isFinal: boolean;
  error: string;
}

/** Keeps Worker creation/reuse and message protocol out of the ArkUI page. */
export class SpeechWorkerCoordinator {
  private ttsWorker?: worker.ThreadWorker;
  private asrWorker?: worker.ThreadWorker;
  private ttsEventCallback?: (event: TtsWorkerEvent) => void;

  get hasTtsWorker(): boolean { return this.ttsWorker !== undefined; }

  initializeTts(onEvent: (event: TtsWorkerEvent) => void): void {
    this.ttsEventCallback = onEvent;
  }

  private ensureTtsWorker(): boolean {
    if (this.ttsWorker) return true;
    try {
      const instance: worker.ThreadWorker = new worker.ThreadWorker(
        'entry/ets/workers/TtsWorker.ets', { name: 'TTS Worker' });
      instance.onmessage = (message: MessageEvents): void => {
        this.ttsEventCallback?.({
          type: message.data['msgType'] as string,
          reason: (message.data['reason'] as string) || '',
          epoch: (message.data['epoch'] as number) ?? -1
        });
      };
      this.ttsWorker = instance;
      return true;
    } catch (error) {
      console.error('OHOS_FLOW: failed to create TTS worker: ' + String(error));
      return false;
    }
  }

  startTts(text: string, modelDir: string, speed: number, epoch: number, streaming: boolean): boolean {
    if (!this.ensureTtsWorker()) return false;
    try {
      this.ttsWorker?.postMessage({ msgType: 'startTts', text, modelDir, speed, epoch, streaming });
      return true;
    } catch (error) {
      console.error('OHOS_FLOW: startTts worker post failed=' + String(error));
      this.ttsWorker = undefined;
      return false;
    }
  }

  sendTtsCommand(command: string, epoch: number = -1): void {
    this.ttsWorker?.postMessage({ msgType: command, epoch });
  }

  startAsr(modelDir: string, vadModelPath: string, useParaformer: boolean,
    onEvent: (event: AsrWorkerEvent) => void): void {
    if (!this.asrWorker) {
      this.asrWorker = new worker.ThreadWorker(
        'entry/ets/workers/AsrWorker.ets', { name: 'ASR Worker' });
    }
    const instance: worker.ThreadWorker = this.asrWorker;
    instance.onmessage = (message: MessageEvents): void => {
      if (this.asrWorker !== instance) return;
      onEvent({
        type: message.data['msgType'] as string,
        text: (message.data['text'] as string) || '',
        isFinal: message.data['isFinal'] as boolean,
        error: (message.data['error'] as string) || ''
      });
    };
    instance.onerror = (error): void => {
      if (this.asrWorker !== instance) return;
      this.asrWorker = undefined;
      onEvent({ type: 'asr-worker-error', text: '', isFinal: false, error: error.message });
    };
    instance.postMessage({ msgType: 'startAsr', asrModelDir: modelDir, vadModelPath, useParaformer });
  }

  stopAsr(): void {
    this.asrWorker?.postMessage({ msgType: 'stopAsr' });
  }

  finishAsrUtterance(): void {
    this.asrWorker?.postMessage({ msgType: 'finishAsrUtterance' });
  }

  releaseTtsRenderer(): void {
    this.sendTtsCommand('releaseTtsRenderer');
  }
}
