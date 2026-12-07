import { IVehicleService, VehicleOperationResult, VehicleState } from './VehicleService';
import { VehicleToolCall } from './VehicleToolParser';
import { VehicleSafetyDecision, VehicleSafetyPolicy } from './VehicleSafetyPolicy';

export type VehicleToolStatus = 'executed' | 'confirmation_required' | 'blocked' |
  'noop' | 'cancelled' | 'expired' | 'invalid' | 'failed';

export interface VehicleToolResult {
  success: boolean;
  response: string;
  tool: string;
  durationMs: number;
  status: VehicleToolStatus;
  requestId: string;
  errorCode: string;
}

interface PendingVehicleOperation {
  call: VehicleToolCall;
  expiresAtMs: number;
}

export class VehicleToolController {
  private safetyPolicy: VehicleSafetyPolicy = new VehicleSafetyPolicy();
  private pending?: PendingVehicleOperation;
  private readonly confirmationTimeoutMs: number = 15000;

  async execute(call: VehicleToolCall, service: IVehicleService,
    nowMs: number = Date.now()): Promise<VehicleToolResult> {
    const startedAt: number = Date.now();
    if (call.error) return this.result(false, call.error, call.tool, startedAt, 'invalid');

    if (call.tool === 'confirm_pending') return await this.confirmPending(service, nowMs, startedAt);
    if (call.tool === 'cancel_pending') return this.cancelPending(startedAt);

    if (call.tool === 'get_vehicle_state') {
      this.pending = undefined;
      return this.result(true, this.describeState(service.getState()), call.tool, startedAt, 'executed');
    }

    const safety: VehicleSafetyDecision = this.safetyPolicy.evaluate(call, service.getState());
    if (safety.action === 'noop') {
      this.pending = undefined;
      return this.result(true, safety.message, call.tool, startedAt, 'noop');
    }
    if (safety.action === 'block') {
      this.pending = undefined;
      return this.result(false, safety.message, call.tool, startedAt, 'blocked');
    }
    if (safety.action === 'confirm') {
      if (this.isSamePending(call, nowMs)) {
        return this.result(true, '该操作正在等待确认，请说“确认车控”或“取消车控”。',
          call.tool, startedAt, 'confirmation_required');
      }
      this.pending = { call: this.copyCall(call), expiresAtMs: nowMs + this.confirmationTimeoutMs };
      return this.result(true, safety.message, call.tool, startedAt, 'confirmation_required');
    }

    this.pending = undefined;
    return await this.executeAllowed(call, service, startedAt);
  }

  private async confirmPending(service: IVehicleService, nowMs: number,
    startedAt: number): Promise<VehicleToolResult> {
    const pending: PendingVehicleOperation | undefined = this.pending;
    this.pending = undefined;
    if (!pending) {
      return this.result(false, '当前没有等待确认的车控操作。', 'confirm_pending', startedAt, 'invalid');
    }
    if (nowMs > pending.expiresAtMs) {
      return this.result(false, '车控确认已经超时，请重新发出操作指令。',
        pending.call.tool, startedAt, 'expired');
    }

    // Vehicle state may change during the confirmation window, so evaluate it again.
    const safety: VehicleSafetyDecision = this.safetyPolicy.evaluate(pending.call, service.getState());
    if (safety.action === 'block') {
      return this.result(false, safety.message, pending.call.tool, startedAt, 'blocked');
    }
    if (safety.action === 'noop') {
      return this.result(true, safety.message, pending.call.tool, startedAt, 'noop');
    }
    return await this.executeAllowed(pending.call, service, startedAt);
  }

  private cancelPending(startedAt: number): VehicleToolResult {
    if (!this.pending) {
      return this.result(false, '当前没有等待确认的车控操作。', 'cancel_pending', startedAt, 'invalid');
    }
    this.pending = undefined;
    return this.result(true, '已取消本次车控操作。', 'cancel_pending', startedAt, 'cancelled');
  }

  private async executeAllowed(call: VehicleToolCall, service: IVehicleService,
    startedAt: number): Promise<VehicleToolResult> {

    let operation: VehicleOperationResult;
    if (call.tool === 'set_ac_temperature') {
      operation = await service.setTargetTemperature(call.numberValue);
    } else if (call.tool === 'set_ac_enabled') {
      operation = await service.setAcEnabled(call.boolValue);
    } else if (call.tool === 'set_driver_window') {
      operation = await service.setDriverWindow(call.numberValue);
    } else {
      return this.result(false, '没有识别到可执行的车控指令。', call.tool, startedAt, 'invalid');
    }
    const response: string = operation.success ? operation.message + '。' :
      operation.message + (operation.errorCode ? '（' + operation.errorCode + '）' : '');
    return this.result(operation.success, response, call.tool, startedAt,
      operation.success ? 'executed' : 'failed', operation.requestId, operation.errorCode,
      operation.durationMs);
  }

  private isSamePending(call: VehicleToolCall, nowMs: number): boolean {
    if (!this.pending || nowMs > this.pending.expiresAtMs) return false;
    return this.pending.call.tool === call.tool &&
      this.pending.call.numberValue === call.numberValue &&
      this.pending.call.boolValue === call.boolValue;
  }

  private copyCall(call: VehicleToolCall): VehicleToolCall {
    return {
      matched: call.matched,
      tool: call.tool,
      numberValue: call.numberValue,
      boolValue: call.boolValue,
      normalizedText: call.normalizedText,
      error: call.error
    };
  }

  private describeState(state: VehicleState): string {
    const network: string = state.networkAvailable ? '网络在线' : '网络离线';
    const ac: string = state.acEnabled ? '空调' + state.targetTemperatureC.toFixed(1) + '度' : '空调关闭';
    return '当前车速' + state.speedKph + '公里每小时，档位' + state.gear + '，车内' +
      state.cabinTemperatureC.toFixed(1) + '度，' + ac + '，主驾车窗开启' +
      state.driverWindowPercent + '%，电量' + state.batteryPercent + '%，' + network + '。';
  }

  private result(success: boolean, response: string, tool: string, startedAt: number,
    status: VehicleToolStatus, requestId: string = '', errorCode: string = '',
    operationDurationMs: number = -1): VehicleToolResult {
    return {
      success, response, tool, status, requestId, errorCode,
      durationMs: operationDurationMs >= 0 ? operationDurationMs : Date.now() - startedAt
    };
  }
}
