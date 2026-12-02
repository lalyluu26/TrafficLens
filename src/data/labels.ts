// Vietnamese labels for values produced by the backend AI pipeline.
export const vehicleLabels: Record<string, string> = {
  car: "Ô tô",
  truck: "Xe tải",
  bus: "Xe buýt",
  motorcycle: "Xe máy",
  bicycle: "Xe đạp",
};
export const colorLabels: Record<string, string> = {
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
  ltr: "Trái sang phải",
  rtl: "Phải sang trái",
  up: "Đi lên",
  down: "Đi xuống",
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
