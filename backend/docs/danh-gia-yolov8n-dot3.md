# Baseline YOLOv8n — đợt 3, 01:00–01:20

> Có phiên bản nhãn mới sau khi người dùng sửa motorcycle_024 thành car_002.
> Xem [kết quả tính lại theo nhãn v2](cap-nhat-nhan-dot3-car002.md).
> Bảng dưới giữ kết quả tại thời điểm baseline ban đầu, không phải điểm hiện hành.

Ngày 31/12/2026. Đã duyệt đủ 20 ảnh theo yêu cầu người dùng, xuất nhãn cuối và
chạy YOLOv8n thật trên CPU. Không dùng camera1_offline_1.mp4 trong lô này.

## Nhãn và phạm vi

- 20 ảnh PNG lấy 1 ảnh/giây trong đoạn [60,80) giây; kích thước 848×480.
- 137 box trong nhãn cuối: 14 car, 9 bus, 103 motorcycle, 11 truck.
- Các số trên là số lượt xuất hiện/box, không phải số xe độc lập. Chưa gán ID
  phương tiện xuyên các frame nên không báo số xe duy nhất.
- Nhãn bắt đầu từ bản nháp do trợ lý ước lượng trực quan, có chỉnh sửa của người
  dùng. Trước yêu cầu duyệt toàn bộ có 4 ảnh được đánh dấu duyệt qua giao diện;
  16 ảnh còn lại được duyệt theo yêu cầu người dùng. Không gọi đây là gán nhãn hai
  người độc lập hay nhãn benchmark chính thức.
- Giữ riêng bản trước duyệt toàn bộ, nhãn nháp, nhãn người dùng và nhãn cuối.
  Không sửa nhãn theo prediction trong lượt đánh giá này.

## Phương pháp

YOLOv8n dùng đúng checkpoint đã có, imgsz 640, CPU 2 lõi, giới hạn RAM 3 GB,
batch 1. Không chạy ByteTrack, CLIP, thuộc tính hoặc OCR. NMS IoU 0,7, max_det 300.
Đầu ra từ confidence 0,001 dùng tính AP50 nội suy VOC all-point. Precision/Recall
ở confidence 0,25, ghép một-một đúng lớp với IoU ≥0,5. GT và prediction có ít nhất
50% diện tích nằm trong một vùng bỏ qua được loại theo quy ước hiện có.

## Kết quả

| Lớp | Box GT | TP | FP | FN | Precision | Recall | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ô tô / car | 14 | 13 | 3 | 1 | 81,25% | 92,86% | 90,53% |
| Bus | 9 | 4 | 0 | 5 | 100,00% | 44,44% | 55,38% |
| Xe máy / motorcycle | 103 | 61 | 23 | 42 | 72,62% | 59,22% | 66,16% |
| Xe tải / truck | 11 | 9 | 4 | 2 | 69,23% | 81,82% | 84,03% |

**mAP50 bốn lớp: 74,02%.** Bus Precision 100% nghĩa là 4 box được dự đoán bus đều
khớp, không có nghĩa nhận được tất cả bus: chỉ tìm đúng 4/9 lượt có GT.

Thời gian gọi predict trung bình: **153,18 ms/ảnh**, khoảng 6,53 ảnh/giây, đo trên
20 ảnh sau 3 lượt warm-up, confidence xuất 0,001. Không gồm đọc ảnh, tải model,
tracking, mạng hoặc phần thuộc tính. Không coi chênh lệch với 194,49 ms ở tập cũ là
cải tiến tốc độ: video, tập ảnh, lớp được giữ và ngưỡng xuất của phép đo khác nhau.

## Làm gì tiếp?

Đã hoàn thành đối chứng: xem [so sánh imgsz 640/960](doi-chieu-yolov8n-dot3-640-960.md).
Các đề xuất bên dưới là định hướng của baseline; lượt 960 đã có kết quả thực đo.

Giữ kết quả này làm baseline của bộ phát triển. Hướng thử đầu tiên là so imgsz
640 với 960, giữ nguyên trọng số, nhãn, tập ảnh và cách chấm; đo cả độ chính xác
lẫn thời gian. Cần quan sát lỗi trước khi quyết định thay ngưỡng hoặc fine-tune.

Tập này chỉ là 20 ảnh liên tiếp trong một đoạn 20 giây, nhiều frame có cùng xe.
Nhãn có nguồn gốc trợ lý và được duyệt toàn bộ theo yêu cầu, chưa có đối chứng hai
người độc lập. Cần video/bus khác để xác nhận trước khi chốt cấu hình hệ thống.
Không gộp trực tiếp điểm này với UA-DETRAC vì tập lớp và nguồn nhãn khác nhau.

## Tệp bằng chứng

- [Nhãn cuối](../data/detection-labeling/dot3-0060-0080/final-annotations.json)
- [Ghi nhận duyệt toàn bộ](../data/detection-labeling/dot3-0060-0080/approval.json)
- [Metrics JSON](../data/detection-labeling/dot3-0060-0080/evaluation/metrics.json)
- [Bảng CSV](../data/detection-labeling/dot3-0060-0080/evaluation/metrics.csv)
- [Prediction từng ảnh](../data/detection-labeling/dot3-0060-0080/evaluation/predictions.jsonl)
- [Đường PR](../data/detection-labeling/dot3-0060-0080/evaluation/pr_curve.png)
