import type { CameraStatus } from "../types";
export const uid = (prefix: string) =>
  `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
export const norm = (value: string) =>
  value
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .toLowerCase()
    .trim();
export const time = (value: number = 0) => {
  const n = Math.max(0, Math.floor(value));
  return (
    (n >= 3600
      ? `${Math.floor(n / 3600)
          .toString()
          .padStart(2, "0")}:`
      : "") +
    `${Math.floor(n / 60) % 60}`.padStart(2, "0") +
    ":" +
    `${n % 60}`.padStart(2, "0")
  );
};
export const bytes = (n: number) =>
  n > 1048576
    ? `${(n / 1048576).toFixed(1)} MB`
    : `${(n / 1024).toFixed(0)} KB`;
export const date = (value: string, full = false) =>
  new Intl.DateTimeFormat("vi-VN", {
    timeZone: "Asia/Ho_Chi_Minh",
    ...(full ? { day: "2-digit", month: "2-digit", year: "numeric" } : {}),
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(value));
/** "21 tháng 12, 2026" */
export const today = (now: Date = new Date()) =>
  new Intl.DateTimeFormat("vi-VN", {
    timeZone: "Asia/Ho_Chi_Minh",
    day: "numeric",
    month: "long",
    year: "numeric",
  }).format(now);
export const cameraStatus: Record<CameraStatus, string> = {
  pausing: "Đang tạm dừng",
  ready: "Chưa phát",
  playing: "Đang phát mô phỏng",
  paused: "Đã tạm dừng",
  finished: "Đã phát hết",
};
