import { MockVehicleService } from './MockVehicleService';
import { IVehicleService } from './VehicleService';

/** Shared service instance for UI, deterministic skills and future LLM tools. */
export class VehicleRuntime {
  private static serviceInstance: IVehicleService = new MockVehicleService();

  static get service(): IVehicleService {
    return VehicleRuntime.serviceInstance;
  }

  static replaceService(service: IVehicleService): void {
    VehicleRuntime.serviceInstance = service;
  }
}
