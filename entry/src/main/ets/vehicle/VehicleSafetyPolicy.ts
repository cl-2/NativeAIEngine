import { VehicleState } from './VehicleService';
import { VehicleToolCall } from './VehicleToolParser';

export type VehicleSafetyAction = 'allow' | 'confirm' | 'block' | 'noop';

export interface VehicleSafetyDecision {
  action: VehicleSafetyAction;
  message: string;
}

/**
 * Demo cockpit policy. Real vehicle limits must come from the OEM safety
 * specification and vehicle middleware instead of being hard-coded here.
 */
export class VehicleSafetyPolicy {
  evaluate(call: VehicleToolCall, state: VehicleState): VehicleSafetyDecision {
    if (call.tool === 'get_vehicle_state') return this.decision('allow', '');

    if (call.tool === 'set_ac_temperature' && state.targetTemperatureC === call.numberValue) {
      return this.decision('noop', '空调已经是' + call.numberValue.toFixed(1) + '℃，无需重复设置。');
    }
    if (call.tool === 'set_ac_enabled' && state.acEnabled === call.boolValue) {
      return this.decision('noop', call.boolValue ? '空调已经开启。' : '空调已经关闭。');
    }
    if (call.tool !== 'set_driver_window') return this.decision('allow', '');

    if (state.driverWindowPercent === call.numberValue) {
      return this.decision('noop', '主驾车窗已经处于目标位置，无需重复操作。');
    }

    // Closing the window reduces exposure and is always allowed in this demo.
    if (call.numberValue < state.driverWindowPercent) return this.decision('allow', '');

    if (state.gear === 'R') {
      return this.decision('block', '车辆正在倒车，暂不执行开窗操作。');
    }
    if (state.speedKph >= 100) {
      return this.decision('block', '当前车速过高，为安全起见不执行开窗操作。');
    }
    if (state.speedKph >= 30) {
      return this.decision('confirm', '车辆正在行驶，开窗可能增加风噪。请在15秒内说“确认车控”，或说“取消车控”。');
    }
    return this.decision('allow', '');
  }

  private decision(action: VehicleSafetyAction, message: string): VehicleSafetyDecision {
    return { action, message };
  }
}
