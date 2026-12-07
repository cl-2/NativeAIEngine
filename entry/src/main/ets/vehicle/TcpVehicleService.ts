import { socket } from '@kit.NetworkKit';
import { util } from '@kit.ArkTS';
import {
  IVehicleService,
  VehicleGear,
  VehicleOperationResult,
  VehicleState,
  VehicleStateListener
} from './VehicleService';

interface ListenerEntry {
  id: number;
  listener: VehicleStateListener;
}

interface PendingRequest {
  startedAtMs: number;
  timerId: number;
  resolve: (result: VehicleOperationResult) => void;
}

interface GatewayStatePayload {
  speedKph: number;
  gear: VehicleGear;
  cabinTemperatureC: number;
  targetTemperatureC: number;
  acEnabled: boolean;
  driverWindowPercent: number;
  batteryPercent: number;
  networkAvailable: boolean;
  updatedAtMs: number;
}

interface GatewayEnvelope {
  type: string;
  requestId: string;
  success: boolean;
  errorCode: string;
  message: string;
  state: GatewayStatePayload;
}

export type VehicleGatewayConnectionListener = (connected: boolean, detail: string) => void;

/** Line-delimited JSON TCP adapter that models an asynchronous OEM vehicle service. */
export class TcpVehicleService implements IVehicleService {
  private client?: socket.TCPSocket;
  private state: VehicleState = this.defaultState();
  private listeners: ListenerEntry[] = [];
  private connectionListeners: VehicleGatewayConnectionListener[] = [];
  private pending: Map<string, PendingRequest> = new Map<string, PendingRequest>();
  private nextListenerId: number = 1;
  private sequence: number = 1;
  private receiveBuffer: string = '';
  private host: string = '127.0.0.1';
  private port: number = 27183;
  private connected: boolean = false;
  private connecting: boolean = false;
  private manualClose: boolean = false;
  private reconnectTimer: number = -1;
  private readonly requestTimeoutMs: number = 3000;

  backendName(): string {
    return this.connected ? 'PC Gateway · 已连接' : 'PC Gateway · 未连接';
  }

  isConnected(): boolean {
    return this.connected;
  }

  onConnectionChange(listener: VehicleGatewayConnectionListener): void {
    this.connectionListeners.push(listener);
    listener(this.connected, this.backendName());
  }

  getState(): VehicleState {
    return this.copyState(this.state);
  }

  async connect(host: string = '127.0.0.1', port: number = 27183): Promise<boolean> {
    if (this.connected) return true;
    if (this.connecting) return false;
    this.host = host;
    this.port = port;
    this.manualClose = false;
    this.connecting = true;
    this.clearReconnectTimer();
    const client: socket.TCPSocket = socket.constructTCPSocketInstance();
    this.client = client;
    this.bindSocketEvents(client);
    try {
      await client.connect({ address: { address: this.host, port: this.port }, timeout: 3000 });
      await client.setExtraOptions({ keepAlive: true, TCPNoDelay: true });
      this.connecting = false;
      this.connected = true;
      this.notifyConnection('已连接 ' + this.host + ':' + this.port);
      await this.sendRaw({
        type: 'get_state', requestId: this.nextRequestId(), command: '',
        numberValue: 0, boolValue: false, sentAtMs: Date.now()
      });
      return true;
    } catch (error) {
      this.connecting = false;
      this.connected = false;
      this.notifyConnection('连接失败：' + String(error));
      this.scheduleReconnect();
      return false;
    }
  }

  async disconnect(): Promise<void> {
    this.manualClose = true;
    this.clearReconnectTimer();
    const client: socket.TCPSocket | undefined = this.client;
    this.client = undefined;
    this.connected = false;
    this.connecting = false;
    this.failPending('DISCONNECTED', '车辆网关已断开。');
    this.notifyConnection('已主动断开');
    if (client) {
      try { await client.close(); } catch (_) {}
    }
  }

  setSpeed(speedKph: number): Promise<VehicleOperationResult> {
    return this.sendCommand('set_speed', speedKph, false);
  }

  setGear(gear: VehicleGear): Promise<VehicleOperationResult> {
    return this.sendCommand('set_gear_' + gear, 0, false);
  }

  setTargetTemperature(temperatureC: number): Promise<VehicleOperationResult> {
    return this.sendCommand('set_ac_temperature', temperatureC, false);
  }

  setAcEnabled(enabled: boolean): Promise<VehicleOperationResult> {
    return this.sendCommand('set_ac_enabled', 0, enabled);
  }

  setDriverWindow(positionPercent: number): Promise<VehicleOperationResult> {
    return this.sendCommand('set_driver_window', positionPercent, false);
  }

  setNetworkAvailable(available: boolean): Promise<VehicleOperationResult> {
    return this.sendCommand('set_network_available', 0, available);
  }

  reset(): Promise<VehicleOperationResult> {
    return this.sendCommand('reset', 0, false);
  }

  subscribe(listener: VehicleStateListener): number {
    const id: number = this.nextListenerId++;
    this.listeners.push({ id, listener });
    listener(this.getState());
    return id;
  }

  unsubscribe(subscriptionId: number): void {
    for (let i: number = this.listeners.length - 1; i >= 0; i--) {
      if (this.listeners[i].id === subscriptionId) this.listeners.splice(i, 1);
    }
  }

  private bindSocketEvents(client: socket.TCPSocket): void {
    client.on('message', (info: socket.SocketMessageInfo): void => {
      const chunk: string = util.TextDecoder.create('utf-8', { fatal: false }).decodeToString(
        new Uint8Array(info.message));
      this.receiveBuffer += chunk;
      this.consumeFrames();
    });
    client.on('close', (): void => this.handleTransportLoss('连接被网关关闭'));
    client.on('error', (error: Error): void => this.handleTransportLoss('连接错误：' + String(error)));
  }

  private consumeFrames(): void {
    let newline: number = this.receiveBuffer.indexOf('\n');
    while (newline >= 0) {
      const frame: string = this.receiveBuffer.substring(0, newline).trim();
      this.receiveBuffer = this.receiveBuffer.substring(newline + 1);
      if (frame) this.handleFrame(frame);
      newline = this.receiveBuffer.indexOf('\n');
    }
  }

  private handleFrame(frame: string): void {
    try {
      const envelope: GatewayEnvelope = JSON.parse(frame) as GatewayEnvelope;
      if (envelope.state) this.applyRemoteState(envelope.state);
      if (envelope.type !== 'ack') return;
      const pending: PendingRequest | undefined = this.pending.get(envelope.requestId);
      if (!pending) {
        console.warn('OHOS_VEHICLE_GATEWAY: stale ack requestId=' + envelope.requestId);
        return;
      }
      clearTimeout(pending.timerId);
      this.pending.delete(envelope.requestId);
      pending.resolve({
        success: envelope.success,
        message: envelope.message,
        state: this.getState(),
        requestId: envelope.requestId,
        errorCode: envelope.errorCode,
        durationMs: Date.now() - pending.startedAtMs
      });
    } catch (error) {
      console.error('OHOS_VEHICLE_GATEWAY: invalid frame=' + String(error));
    }
  }

  private sendCommand(command: string, numberValue: number, boolValue: boolean): Promise<VehicleOperationResult> {
    const requestId: string = this.nextRequestId();
    const startedAtMs: number = Date.now();
    if (!this.connected || !this.client) {
      return Promise.resolve(this.failedResult(requestId, 'DISCONNECTED', '车辆网关未连接。', startedAtMs));
    }
    return new Promise<VehicleOperationResult>((resolve: (result: VehicleOperationResult) => void): void => {
      const timerId: number = setTimeout((): void => {
        if (!this.pending.has(requestId)) return;
        this.pending.delete(requestId);
        resolve(this.failedResult(requestId, 'TIMEOUT', '车辆执行超时，未收到网关确认。', startedAtMs));
      }, this.requestTimeoutMs);
      this.pending.set(requestId, { startedAtMs, timerId, resolve });
      this.sendRaw({ type: 'command', requestId, command, numberValue, boolValue, sentAtMs: startedAtMs })
        .catch((error: Error): void => {
          const pending: PendingRequest | undefined = this.pending.get(requestId);
          if (!pending) return;
          clearTimeout(pending.timerId);
          this.pending.delete(requestId);
          pending.resolve(this.failedResult(requestId, 'SEND_FAILED', '车控请求发送失败：' + String(error), startedAtMs));
        });
    });
  }

  private async sendRaw(payload: Object): Promise<void> {
    if (!this.client) throw new Error('socket unavailable');
    await this.client.send({ data: JSON.stringify(payload) + '\n', encoding: 'UTF-8' });
  }

  private applyRemoteState(payload: GatewayStatePayload): void {
    this.state = {
      speedKph: payload.speedKph,
      gear: payload.gear,
      cabinTemperatureC: payload.cabinTemperatureC,
      targetTemperatureC: payload.targetTemperatureC,
      acEnabled: payload.acEnabled,
      driverWindowPercent: payload.driverWindowPercent,
      batteryPercent: payload.batteryPercent,
      networkAvailable: payload.networkAvailable,
      updatedAtMs: payload.updatedAtMs
    };
    const snapshot: VehicleState = this.getState();
    for (let i: number = 0; i < this.listeners.length; i++) this.listeners[i].listener(snapshot);
  }

  private handleTransportLoss(detail: string): void {
    if (!this.connected && !this.connecting) return;
    this.connected = false;
    this.connecting = false;
    this.client = undefined;
    this.failPending('DISCONNECTED', '车辆网关连接中断。');
    this.notifyConnection(detail);
    this.scheduleReconnect();
  }

  private failPending(errorCode: string, message: string): void {
    const nowMs: number = Date.now();
    this.pending.forEach((pending: PendingRequest, requestId: string): void => {
      clearTimeout(pending.timerId);
      pending.resolve(this.failedResult(requestId, errorCode, message, pending.startedAtMs));
    });
    this.pending.clear();
  }

  private scheduleReconnect(): void {
    if (this.manualClose || this.reconnectTimer >= 0) return;
    this.reconnectTimer = setTimeout((): void => {
      this.reconnectTimer = -1;
      this.connect(this.host, this.port);
    }, 2000);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer >= 0) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = -1;
  }

  private notifyConnection(detail: string): void {
    console.info('OHOS_VEHICLE_GATEWAY: connected=' + this.connected + ' detail=' + detail);
    for (let i: number = 0; i < this.connectionListeners.length; i++) {
      this.connectionListeners[i](this.connected, detail);
    }
  }

  private failedResult(requestId: string, errorCode: string, message: string,
    startedAtMs: number): VehicleOperationResult {
    return {
      success: false,
      message,
      state: this.getState(),
      requestId,
      errorCode,
      durationMs: Date.now() - startedAtMs
    };
  }

  private nextRequestId(): string {
    return 'vehicle-' + Date.now() + '-' + this.sequence++;
  }

  private defaultState(): VehicleState {
    return {
      speedKph: 0, gear: 'P', cabinTemperatureC: 28, targetTemperatureC: 24,
      acEnabled: true, driverWindowPercent: 0, batteryPercent: 76,
      networkAvailable: true, updatedAtMs: Date.now()
    };
  }

  private copyState(state: VehicleState): VehicleState {
    return {
      speedKph: state.speedKph,
      gear: state.gear,
      cabinTemperatureC: state.cabinTemperatureC,
      targetTemperatureC: state.targetTemperatureC,
      acEnabled: state.acEnabled,
      driverWindowPercent: state.driverWindowPercent,
      batteryPercent: state.batteryPercent,
      networkAvailable: state.networkAvailable,
      updatedAtMs: state.updatedAtMs
    };
  }
}
