/** High-confidence offline parser for cockpit tool calls. */

export type VehicleToolName = 'none' | 'get_vehicle_state' | 'set_ac_temperature' |
  'set_ac_enabled' | 'set_driver_window' | 'confirm_pending' | 'cancel_pending';

export interface VehicleToolCall {
  matched: boolean;
  tool: VehicleToolName;
  numberValue: number;
  boolValue: boolean;
  normalizedText: string;
  error: string;
}

function emptyCall(text: string): VehicleToolCall {
  return {
    matched: false,
    tool: 'none',
    numberValue: 0,
    boolValue: false,
    normalizedText: text,
    error: ''
  };
}

function normalize(input: string): string {
  let text: string = input.trim().toLowerCase();
  text = text.replace(/[，。！？、,.!?；;：:\s]/g, '');
  text = text.replace(/^(麻烦你|请你|麻烦|帮我|请)/, '');
  text = text.replace(/(一下吧|可以吗|好吗|一下|吧)$/, '');
  return text;
}

function includesAny(text: string, words: string[]): boolean {
  for (let i: number = 0; i < words.length; i++) {
    if (text.indexOf(words[i]) >= 0) return true;
  }
  return false;
}

function equalsAny(text: string, words: string[]): boolean {
  for (let i: number = 0; i < words.length; i++) {
    if (text === words[i]) return true;
  }
  return false;
}

function matchedCall(text: string, tool: VehicleToolName): VehicleToolCall {
  return {
    matched: true,
    tool,
    numberValue: 0,
    boolValue: false,
    normalizedText: text,
    error: ''
  };
}

export function parseVehicleToolCall(input: string): VehicleToolCall {
  const text: string = normalize(input);
  const result: VehicleToolCall = emptyCall(text);
  if (!text) return result;

  if (equalsAny(text, ['确认车控', '确认执行车控', '确认执行车辆操作'])) {
    return matchedCall(text, 'confirm_pending');
  }
  if (equalsAny(text, ['取消车控', '取消车辆操作', '不要执行车控'])) {
    return matchedCall(text, 'cancel_pending');
  }

  if (includesAny(text, [
    '当前车况', '车辆状态', '当前车速', '车速多少', '车内温度', '空调多少度',
    '剩余电量', '车辆电量', '车窗状态', '当前档位'
  ])) {
    return matchedCall(text, 'get_vehicle_state');
  }

  if (text.indexOf('空调') >= 0) {
    if (includesAny(text, ['关闭空调', '关掉空调', '空调关闭'])) {
      const call: VehicleToolCall = matchedCall(text, 'set_ac_enabled');
      call.boolValue = false;
      return call;
    }
    if (includesAny(text, ['打开空调', '开启空调', '空调打开', '空调开启'])) {
      const call: VehicleToolCall = matchedCall(text, 'set_ac_enabled');
      call.boolValue = true;
      return call;
    }
    const temperatureMatch: RegExpMatchArray | null = text.match(/(?:调到|设置为|设为|调整到)(\d{2}(?:\.5)?)(?:度|℃)?/);
    if (temperatureMatch) {
      const temperature: number = Number(temperatureMatch[1]);
      const call: VehicleToolCall = matchedCall(text, 'set_ac_temperature');
      call.numberValue = temperature;
      if (temperature < 16 || temperature > 30) {
        call.error = '空调温度只能设置在16到30度之间。';
      }
      return call;
    }
  }

  if (text.indexOf('车窗') >= 0 || text.indexOf('窗户') >= 0) {
    const call: VehicleToolCall = matchedCall(text, 'set_driver_window');
    if (includesAny(text, ['关闭', '关上', '升起', '升到顶'])) {
      call.numberValue = 0;
      return call;
    }
    if (includesAny(text, ['一半', '半开', '百分之五十'])) {
      call.numberValue = 50;
      return call;
    }
    if (includesAny(text, ['全部打开', '完全打开', '全开', '打开'])) {
      call.numberValue = 100;
      return call;
    }
    return emptyCall(text);
  }

  return result;
}

export interface VehicleToolRegressionVector {
  input: string;
  expectedTool: VehicleToolName;
  expectedNumber: number;
}

export function vehicleToolRegressionVectors(): VehicleToolRegressionVector[] {
  return [
    { input: '把空调调到22度', expectedTool: 'set_ac_temperature', expectedNumber: 22 },
    { input: '关闭空调', expectedTool: 'set_ac_enabled', expectedNumber: 0 },
    { input: '主驾车窗开一半', expectedTool: 'set_driver_window', expectedNumber: 50 },
    { input: '现在车速多少', expectedTool: 'get_vehicle_state', expectedNumber: 0 },
    { input: '确认车控', expectedTool: 'confirm_pending', expectedNumber: 0 },
    { input: '取消车控', expectedTool: 'cancel_pending', expectedNumber: 0 },
    { input: '我不确认车控', expectedTool: 'none', expectedNumber: 0 },
    { input: '帮我介绍一下汽车空调原理', expectedTool: 'none', expectedNumber: 0 }
  ];
}
