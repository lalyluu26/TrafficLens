import { MockTrafficLensService } from "./mock/service";
import { FastApiTrafficLensService } from "./fastapi";
import type { TrafficLensService } from "./contracts";
/** True when the UI runs on the built-in sample data instead of the FastAPI backend. */
export const demoMode = import.meta.env.VITE_SERVICE_MODE !== "api";
export const service: TrafficLensService =
  !demoMode
    ? new FastApiTrafficLensService(
        import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api",
      )
    : new MockTrafficLensService();
