import { MockTrafficLensService } from "./mock/service";
import { FastApiTrafficLensService } from "./fastapi";
import type { TrafficLensService } from "./contracts";
export const service: TrafficLensService =
  import.meta.env.VITE_SERVICE_MODE !== "mock"
    ? new FastApiTrafficLensService(
        import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api",
      )
    : new MockTrafficLensService();
