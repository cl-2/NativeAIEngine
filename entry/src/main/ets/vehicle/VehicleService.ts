/**
 * Vehicle-facing contract used by the cockpit Agent.
 *
 * The application layer only depends on this interface. The current phone
 * build uses MockVehicleService; a future car SDK or SocketCAN adapter can
 * implement the same contract without changing the voice/Agent pipeline.
 */

export type VehicleGear = 'P' | 'R' | 'N' | 'D';

export interface VehicleState {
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

export interface VehicleOperationResult {
  success: boolean;
  message: string;
  state: VehicleState;
  requestId: string;
  errorCode: string;
  durationMs: number;
}

export type VehicleStateListener = (state: VehicleState) => void;

export interface IVehicleService {
  getState(): VehicleState;
  backendName(): string;
  setSpeed(speedKph: number): Promise<VehicleOperationResult>;
  setGear(gear: VehicleGear): Promise<VehicleOperationResult>;
  setTargetTemperature(temperatureC: number): Promise<VehicleOperationResult>;
  setAcEnabled(enabled: boolean): Promise<VehicleOperationResult>;
  setDriverWindow(positionPercent: number): Promise<VehicleOperationResult>;
  setNetworkAvailable(available: boolean): Promise<VehicleOperationResult>;
  reset(): Promise<VehicleOperationResult>;
  subscribe(listener: VehicleStateListener): number;
  unsubscribe(subscriptionId: number): void;
}
