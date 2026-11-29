export const pipelineNodes = [
  ["Camera Simulator", "Phát video theo thời gian"],
  ["Kafka", "Tiếp nhận dữ liệu"],
  ["Spark", "Xử lý luồng dữ liệu"],
  ["AI Service", "Tạo đặc trưng tìm kiếm"],
  ["Vector Database", "Lập chỉ mục tra cứu"],
];
export const demoLogs = [
  {
    time: "08:03:14",
    component: "Vector Database",
    level: "info",
    message: "Đã bổ sung khung hình vào chỉ mục.",
  },
  {
    time: "08:03:12",
    component: "Camera Simulator",
    level: "info",
    message: "Camera nhận lệnh tạm dừng; giữ nguyên vị trí.",
  },
  {
    time: "08:01:20",
    component: "Video Ingestion",
    level: "error",
    message: "Ví dụ: file video không đọc được. Cần kiểm tra nguồn.",
  },
];
