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

/** In-memory vehicle simulator used on a normal HarmonyOS phone. */
export class MockVehicleService implements IVehicleService {
  private state: VehicleState = this.defaultState();
  private listeners: ListenerEntry[] = [];
  private nextListenerId: number = 1;

  getState(): VehicleState {
    return this.copyState();
  }

  backendName(): string {
    return 'Local Mock';
  }

  setSpeed(speedKph: number): Promise<VehicleOperationResult> {
    this.state.speedKph = this.clamp(Math.round(speedKph), 0, 240);
    return Promise.resolve(this.complete('车速已更新为 ' + this.state.speedKph + ' km/h'));
  }

  setGear(gear: VehicleGear): Promise<VehicleOperationResult> {
    this.state.gear = gear;
    return Promise.resolve(this.complete('档位已切换为 ' + gear));
  }

  setTargetTemperature(temperatureC: number): Promise<VehicleOperationResult> {
    this.state.targetTemperatureC = this.clamp(
      Math.round(temperatureC * 2) / 2, 16, 30);
    return Promise.resolve(this.complete('空调目标温度为 ' + this.state.targetTemperatureC.toFixed(1) + '℃'));
  }

  setAcEnabled(enabled: boolean): Promise<VehicleOperationResult> {
    this.state.acEnabled = enabled;
    return Promise.resolve(this.complete(enabled ? '空调已开启' : '空调已关闭'));
  }

  setDriverWindow(positionPercent: number): Promise<VehicleOperationResult> {
    this.state.driverWindowPercent = this.clamp(Math.round(positionPercent), 0, 100);
    return Promise.resolve(this.complete('主驾车窗开启 ' + this.state.driverWindowPercent + '%'));
  }

  setNetworkAvailable(available: boolean): Promise<VehicleOperationResult> {
    this.state.networkAvailable = available;
    return Promise.resolve(this.complete(available ? '车辆网络已恢复' : '车辆网络已断开'));
  }

  reset(): Promise<VehicleOperationResult> {
    this.state = this.defaultState();
    return Promise.resolve(this.complete('模拟车况已重置'));
  }

  subscribe(listener: VehicleStateListener): number {
    const id: number = this.nextListenerId++;
    this.listeners.push({ id, listener });
    listener(this.copyState());
    return id;
  }

  unsubscribe(subscriptionId: number): void {
    for (let i: number = this.listeners.length - 1; i >= 0; i--) {
      if (this.listeners[i].id === subscriptionId) this.listeners.splice(i, 1);
    }
  }

  private complete(message: string): VehicleOperationResult {
    this.state.updatedAtMs = Date.now();
    const snapshot: VehicleState = this.copyState();
    for (let i: number = 0; i < this.listeners.length; i++) {
      this.listeners[i].listener(snapshot);
    }
    return {
      success: true,
      message,
      state: snapshot,
      requestId: 'mock-' + this.state.updatedAtMs,
      errorCode: '',
      durationMs: 0
    };
  }

  private defaultState(): VehicleState {
    return {
      speedKph: 0,
      gear: 'P',
      cabinTemperatureC: 28,
      targetTemperatureC: 24,
      acEnabled: true,
      driverWindowPercent: 0,
      batteryPercent: 76,
      networkAvailable: true,
      updatedAtMs: Date.now()
    };
  }

  private copyState(): VehicleState {
    return {
      speedKph: this.state.speedKph,
      gear: this.state.gear,
      cabinTemperatureC: this.state.cabinTemperatureC,
      targetTemperatureC: this.state.targetTemperatureC,
      acEnabled: this.state.acEnabled,
      driverWindowPercent: this.state.driverWindowPercent,
      batteryPercent: this.state.batteryPercent,
      networkAvailable: this.state.networkAvailable,
      updatedAtMs: this.state.updatedAtMs
    };
  }

  private clamp(value: number, minimum: number, maximum: number): number {
    return Math.max(minimum, Math.min(maximum, value));
  }
}
