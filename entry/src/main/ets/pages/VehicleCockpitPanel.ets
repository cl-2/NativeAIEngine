import { IVehicleService, VehicleGear, VehicleOperationResult, VehicleState } from '../vehicle/VehicleService';
import { VehicleRuntime } from '../vehicle/VehicleRuntime';
import { MockVehicleService } from '../vehicle/MockVehicleService';
import { TcpVehicleService } from '../vehicle/TcpVehicleService';

const PANEL_PRIMARY: string = '#397D77';

@Component
export struct VehicleCockpitPanel {
  @Link showPanel: boolean;

  @State vehicleState: VehicleState = {
    speedKph: 0, gear: 'P', cabinTemperatureC: 28, targetTemperatureC: 24,
    acEnabled: true, driverWindowPercent: 0, batteryPercent: 76,
    networkAvailable: true, updatedAtMs: 0
  };
  @State speedLabel: string = '0';
  @State gearLabel: string = 'P';
  @State cabinTemperatureLabel: string = '28.0';
  @State targetTemperatureLabel: string = '24.0';
  @State acStatus: string = 'on';
  @State windowLabel: string = '0';
  @State batteryLabel: string = '76';
  @State networkStatus: string = 'online';
  @State renderToggle: boolean = false;
  @State operationMessage: string = '等待模拟操作';
  @State gatewayStatus: string = '本地 Mock';
  private subscriptionId: number = 0;
  private subscribedService?: IVehicleService;
  private tcpService?: TcpVehicleService;

  aboutToAppear(): void {
    this.bindService(VehicleRuntime.service);
    this.gatewayStatus = VehicleRuntime.service.backendName();
  }

  aboutToDisappear(): void {
    if (this.subscriptionId > 0 && this.subscribedService) {
      this.subscribedService.unsubscribe(this.subscriptionId);
      this.subscriptionId = 0;
    }
  }

  private bindService(service: IVehicleService): void {
    if (this.subscriptionId > 0 && this.subscribedService) {
      this.subscribedService.unsubscribe(this.subscriptionId);
    }
    this.subscribedService = service;
    this.subscriptionId = service.subscribe((state: VehicleState): void => {
      this.vehicleState = state;
      this.speedLabel = state.speedKph.toString();
      this.gearLabel = state.gear;
      this.cabinTemperatureLabel = state.cabinTemperatureC.toFixed(1);
      this.targetTemperatureLabel = state.targetTemperatureC.toFixed(1);
      this.acStatus = state.acEnabled ? 'on' : 'off';
      this.windowLabel = state.driverWindowPercent.toString();
      this.batteryLabel = state.batteryPercent.toString();
      this.networkStatus = state.networkAvailable ? 'online' : 'offline';
      this.renderToggle = !this.renderToggle;
    });
    this.gatewayStatus = service.backendName();
  }

  private applyResult(result: VehicleOperationResult): void {
    this.vehicleState = result.state;
    this.speedLabel = result.state.speedKph.toString();
    this.gearLabel = result.state.gear;
    this.cabinTemperatureLabel = result.state.cabinTemperatureC.toFixed(1);
    this.targetTemperatureLabel = result.state.targetTemperatureC.toFixed(1);
    this.acStatus = result.state.acEnabled ? 'on' : 'off';
    this.windowLabel = result.state.driverWindowPercent.toString();
    this.batteryLabel = result.state.batteryPercent.toString();
    this.networkStatus = result.state.networkAvailable ? 'online' : 'offline';
    this.renderToggle = !this.renderToggle;
    this.operationMessage = result.message;
  }

  private runOperation(operation: Promise<VehicleOperationResult>): void {
    this.operationMessage = '等待车辆 ACK…';
    operation.then((result: VehicleOperationResult): void => this.applyResult(result))
      .catch((error: Error): void => { this.operationMessage = '车辆操作异常：' + String(error); });
  }

  private updateSpeed(delta: number): void {
    this.runOperation(VehicleRuntime.service.setSpeed(this.vehicleState.speedKph + delta));
  }

  private updateTemperature(delta: number): void {
    this.runOperation(VehicleRuntime.service.setTargetTemperature(this.vehicleState.targetTemperatureC + delta));
  }

  private selectGear(gear: VehicleGear): void {
    this.runOperation(VehicleRuntime.service.setGear(gear));
  }

  private connectPcGateway(): void {
    this.operationMessage = '正在连接PC车辆网关…';
    if (this.tcpService) this.tcpService.disconnect();
    const gateway: TcpVehicleService = new TcpVehicleService();
    this.tcpService = gateway;
    gateway.onConnectionChange((connected: boolean, detail: string): void => {
      this.gatewayStatus = connected ? 'PC Gateway · 已连接' : 'PC Gateway · 未连接';
      this.operationMessage = detail;
      if (connected && this.tcpService === gateway && VehicleRuntime.service !== gateway) {
        VehicleRuntime.replaceService(gateway);
        this.bindService(gateway);
      }
    });
    gateway.connect('127.0.0.1', 27183).then((connected: boolean): void => {
      if (!connected) return;
      this.operationMessage = 'PC车辆网关连接成功。';
    });
  }

  private useLocalMock(): void {
    if (this.tcpService) this.tcpService.disconnect();
    this.tcpService = undefined;
    const mock: MockVehicleService = new MockVehicleService();
    VehicleRuntime.replaceService(mock);
    this.bindService(mock);
    this.operationMessage = '已切换到本地Mock。';
  }

  build(): void {
    Column() {
      Row() {
        Column() {
          Text('智能座舱模拟').fontSize(19).fontWeight('700').fontColor('#20332F')
          Text(this.gatewayStatus).fontSize(10).fontColor('#8A9A96').margin({ top: 2 })
        }.alignItems(HorizontalAlign.Start)
        Blank()
        Text('✕').fontSize(20).fontColor('#80918C').width(34).height(34)
          .textAlign(TextAlign.Center).backgroundColor('#EFF5F3').borderRadius(17)
          .onClick((): void => { this.showPanel = false; })
      }.width('100%').alignItems(VerticalAlign.Center)

      if (this.renderToggle) {
        this.DynamicVehicleContent()
      } else {
        this.DynamicVehicleContent()
      }

      Text(this.operationMessage).fontSize(11).fontColor('#657773')
        .width('100%').textAlign(TextAlign.Center).margin({ top: 8 })
      Button('重置模拟车况').width('100%').height(38).fontSize(13)
        .fontColor(PANEL_PRIMARY).backgroundColor('#EAF7F4').borderRadius(10)
        .onClick((): void => this.runOperation(VehicleRuntime.service.reset()))
    }
    .width('90%').height('82%').padding(18)
    .backgroundColor('#FFFFFF').borderRadius(22)
    .shadow({ radius: 18, offsetX: 0, offsetY: 6, color: 'rgba(20,60,54,0.18)' })
  }

  @Builder
  DynamicVehicleContent(): void {
    Row({ space: 8 }) {
      this.StatusCard('车速', this.speedLabel, 'km/h')
      this.StatusCard('档位', this.gearLabel, '')
      this.StatusCard('电量', this.batteryLabel, '%')
    }.width('100%').margin({ top: 16 })

    Scroll() {
      Column({ space: 12 }) {
        this.SpeedSection()
        this.GearSection()
        this.ClimateSection()
        this.WindowSection()
        this.GatewaySection()
        this.NetworkSection()
      }.width('100%')
    }.layoutWeight(1).width('100%').margin({ top: 12 })
  }

  @Builder
  StatusCard(label: string, value: string, unit: string): void {
    Column() {
      Text(label).fontSize(10).fontColor('#81928D')
      Row({ space: 2 }) {
        Text(value).fontSize(21).fontWeight('700').fontColor('#20332F')
        if (unit) Text(unit).fontSize(9).fontColor('#81928D').margin({ top: 8 })
      }.alignItems(VerticalAlign.Center).margin({ top: 3 })
    }.layoutWeight(1).height(66).justifyContent(FlexAlign.Center)
      .backgroundColor('#F3F8F6').borderRadius(12)
  }

  @Builder
  SectionTitle(title: string, detail: string): void {
    Row() {
      Text(title).fontSize(14).fontWeight('600').fontColor('#334A45')
      Blank()
      Text(detail).fontSize(11).fontColor('#81928D')
    }.width('100%')
  }

  @Builder
  SpeedSection(): void {
    Column() {
      this.SectionTitle('模拟车速', this.speedLabel + ' km/h')
      Row({ space: 8 }) {
        Button('-10').layoutWeight(1).height(34).fontSize(12).backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.updateSpeed(-10))
        Button('0').layoutWeight(1).height(34).fontSize(12).backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.runOperation(VehicleRuntime.service.setSpeed(0)))
        Button('+10').layoutWeight(1).height(34).fontSize(12).backgroundColor(PANEL_PRIMARY)
          .onClick((): void => this.updateSpeed(10))
      }.width('100%').margin({ top: 8 })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }

  @Builder
  GearSection(): void {
    Column() {
      this.SectionTitle('档位', this.gearLabel)
      Row({ space: 7 }) {
        ForEach(['P', 'R', 'N', 'D'], (item: string): void => {
          Button(item).layoutWeight(1).height(34).fontSize(12)
            .fontColor(this.gearLabel === item ? '#FFFFFF' : '#47625C')
            .backgroundColor(this.gearLabel === item ? PANEL_PRIMARY : '#E7EFED')
            .onClick((): void => this.selectGear(item as VehicleGear))
        })
      }.width('100%').margin({ top: 8 })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }

  @Builder
  ClimateSection(): void {
    Column() {
      this.SectionTitle('空调', this.acStatus === 'on' ? this.targetTemperatureLabel + '℃' : '已关闭')
      Row({ space: 8 }) {
        Button('-0.5℃').layoutWeight(1).height(34).fontSize(11).backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.updateTemperature(-0.5))
        Button(this.acStatus === 'on' ? '关闭' : '开启').layoutWeight(1).height(34).fontSize(11)
          .backgroundColor(this.acStatus === 'on' ? '#F5E8E6' : PANEL_PRIMARY)
          .fontColor(this.acStatus === 'on' ? '#B05B50' : '#FFFFFF')
          .onClick((): void => this.runOperation(
            VehicleRuntime.service.setAcEnabled(!this.vehicleState.acEnabled)))
        Button('+0.5℃').layoutWeight(1).height(34).fontSize(11).backgroundColor(PANEL_PRIMARY)
          .onClick((): void => this.updateTemperature(0.5))
      }.width('100%').margin({ top: 8 })
      Text('车内 ' + this.cabinTemperatureLabel + '℃')
        .fontSize(10).fontColor('#81928D').margin({ top: 6 })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }

  @Builder
  WindowSection(): void {
    Column() {
      this.SectionTitle('主驾车窗', this.windowLabel + '%')
      Row({ space: 8 }) {
        Button('关闭').layoutWeight(1).height(34).fontSize(11).backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.runOperation(VehicleRuntime.service.setDriverWindow(0)))
        Button('半开').layoutWeight(1).height(34).fontSize(11).backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.runOperation(VehicleRuntime.service.setDriverWindow(50)))
        Button('全开').layoutWeight(1).height(34).fontSize(11).backgroundColor(PANEL_PRIMARY)
          .onClick((): void => this.runOperation(VehicleRuntime.service.setDriverWindow(100)))
      }.width('100%').margin({ top: 8 })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }

  @Builder
  NetworkSection(): void {
    Row() {
      Column() {
        Text('车辆网络').fontSize(14).fontWeight('600').fontColor('#334A45')
        Text(this.networkStatus === 'online' ? '在线，可使用端云路由' : '离线，仅允许本地能力')
          .fontSize(10).fontColor('#81928D').margin({ top: 3 })
      }.alignItems(HorizontalAlign.Start)
      Blank()
      Toggle({ type: ToggleType.Switch, isOn: this.networkStatus === 'online' })
        .onChange((available: boolean): void => {
          this.runOperation(VehicleRuntime.service.setNetworkAvailable(available));
        })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }

  @Builder
  GatewaySection(): void {
    Column() {
      this.SectionTitle('车辆网关', this.gatewayStatus)
      Row({ space: 8 }) {
        Button('连接PC网关').layoutWeight(1).height(34).fontSize(11)
          .backgroundColor(PANEL_PRIMARY)
          .onClick((): void => this.connectPcGateway())
        Button('切回本地Mock').layoutWeight(1).height(34).fontSize(11)
          .backgroundColor('#E7EFED').fontColor('#47625C')
          .onClick((): void => this.useLocalMock())
      }.width('100%').margin({ top: 8 })
      Text('调试地址 127.0.0.1:27183（配合 hdc rport）')
        .fontSize(9).fontColor('#81928D').margin({ top: 6 })
    }.width('100%').padding(12).backgroundColor('#FAFCFB').borderRadius(12)
  }
}
