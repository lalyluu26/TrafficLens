// Vietnamese labels for values produced by the backend AI pipeline.
export const vehicleLabels: Record<string, string> = {
  car: "Ô tô",
  truck: "Xe tải",
  bus: "Xe buýt",
  motorcycle: "Xe máy",
  bicycle: "Xe đạp",
  person: "Người",
  other: "Phương tiện khác",
};
export const colorLabels: Record<string, string> = {
  other: "khác",
  unknown: "không xác định",
  white: "trắng",
  black: "đen",
  gray: "xám",
  silver: "bạc",
  red: "đỏ",
  blue: "xanh dương",
  green: "xanh lá",
  yellow: "vàng",
  orange: "cam",
  brown: "nâu",
};
export const directionLabels: Record<string, string> = {
  unknown: "Hướng không xác định",
  ltr: "Trái sang phải",
  rtl: "Phải sang trái",
  up: "Đi lên",
  down: "Đi xuống",
};
export const roleLabels: Record<string, string> = {
  driver: "Người lái", passenger: "Người ngồi sau", unknown: "Không xác định",
};
export const helmetLabels: Record<string, string> = {
  helmet: "Có đội mũ", no_helmet: "Không đội mũ", unknown: "Không xác định",
};
export const motionLabels: Record<string, string> = {
  moving: "Đang chuyển động",
  stopped: "Đang dừng / đứng yên",
  stop_go: "Dừng rồi đi tiếp",
};
export const activityLabels: Record<string, string> = {
  bus_stop: "Xe buýt dừng đón/trả khách",
  walking: "Người đi bộ",
  standing: "Người đứng",
  waiting_bus: "Người đứng chờ xe buýt",
};
export const intentLabels: Record<string, string> = {
  search: "Tra cứu",
  count: "Thống kê",
  trace: "Truy vết",
};
export const traceMethodLabels: Record<string, string> = {
  seed: "Đối tượng chọn",
  global_id: "Định danh toàn cục",
  plate: "Khớp biển số",
  reid: "Tái nhận diện (Re-ID)",
};
