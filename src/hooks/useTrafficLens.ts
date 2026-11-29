import { useSyncExternalStore } from "react";
import { service } from "../services";
export const useTrafficLens = () =>
  useSyncExternalStore(
    service.subscribe,
    service.getSnapshot,
    service.getSnapshot,
  );
