# Đối chứng YOLOv8n: imgsz 640 và 960 trên đợt 3

> Nhãn đã được sửa sau lượt đối chứng này. Xem [điểm hiện hành theo nhãn v2](cap-nhat-nhan-dot3-car002.md).
> Giữ bảng dưới làm bản ghi lịch sử; thời gian inference vẫn là số đo gốc.

Ngày 31/12/2026. Hai lượt suy luận thật trên cùng 20 ảnh, cùng nhãn đã chốt,
checkpoint, CPU 2 lõi, giới hạn RAM 3 GB, batch 1 và 3 lượt warm-up.
Chỉ đổi imgsz từ 640 sang 960. Không sửa nhãn hoặc đổi ngưỡng theo kết quả.

## Kết quả ở confidence 0,25

| Lớp | Precision 640 | Precision 960 | Recall 640 | Recall 960 | AP50 640 | AP50 960 |
|---|---:|---:|---:|---:|---:|---:|
| Ô tô | 81,25% | 72,22% | 92,86% | 92,86% | 90,53% | 96,38% |
| Bus | 100,00% | 80,00% | 44,44% | 88,89% | 55,38% | 84,44% |
| Xe máy | 72,62% | 80,85% | 59,22% | 73,79% | 66,16% | 80,34% |
| Xe tải | 69,23% | 63,64% | 81,82% | 63,64% | 84,03% | 81,72% |

**mAP50 bốn lớp: 74,02% → 85,72%, tăng 11,70 điểm phần trăm.**
Đây là tăng điểm trên tập phát triển nhỏ này, chưa chứng minh tăng tương tự trên
camera hoặc video khác. Không chỉ công bố các lớp tăng điểm: truck giảm cả
Precision, Recall và AP50; car tăng AP50 nhưng Precision tại confidence 0,25 giảm.

Chi tiết đếm:

- Bus: TP tăng 4 → 8 trên 9 box GT, FP tăng 0 → 2, FN giảm 5 → 1.
- Xe máy: TP tăng 61 → 76 trên 103 box GT; FP giảm 23 → 18, FN giảm 42 → 27.
- Xe tải: TP giảm 9 → 7 trên 11 box GT; FP giữ 4, FN tăng 2 → 4.
- Ô tô: TP giữ 13 trên 14 box GT; FP tăng 3 → 5, FN giữ 1.

AP50 được tính từ toàn bộ prediction confidence ≥0,001, nội suy VOC all-point.
Precision/Recall trong bảng là tại điểm confidence 0,25, nên AP50 và Precision
có thể thay đổi khác hướng. Vùng bỏ qua và phép ghép một-một IoU ≥0,5 giữ nguyên.

## Thời gian CPU

| Phép đo | imgsz 640 | imgsz 960 |
|---|---:|---:|
| predict trung bình, 20 ảnh | 153,18 ms/ảnh | 292,76 ms/ảnh |
| Nghịch đảo thời gian trung bình | 6,53 ảnh/giây | 3,42 ảnh/giây |

Lượt 960 mất khoảng **1,91 lần** thời gian predict so với 640 trong điều kiện đo.
Đây là thời gian tiền xử lý + YOLO + NMS/overhead Python, tại confidence xuất
0,001, không gồm đọc ảnh, thuộc tính, tracking hoặc streaming. Chỉ một lượt đo
mỗi cấu hình trên 20 ảnh, nên không coi chênh lệch thời gian là hằng số trên mọi máy.

Ảnh gốc là 848×480: imgsz 960 phóng ảnh lên, không tạo thêm chi tiết thật.
Kết quả cho thấy cấu hình đầu vào lớn hơn hữu ích cho model trên một số lớp ở
đoạn này; chưa chứng minh một cơ chế duy nhất gây ra cải thiện.

## Quyết định hiện tại

Giữ 640 làm baseline, 960 là cấu hình thử có lợi cho bus/xe máy nhưng phải trả
giá bằng thời gian CPU và chất lượng truck. Chưa đổi cấu hình hệ thống triển khai.
Cần xác nhận trên video độc lập trước khi chọn cấu hình chung. Không gộp điểm này
với UA-DETRAC hoặc dùng 20 ảnh tương quan làm bằng chứng tổng quát cho mọi xe.

Nhãn có nguồn gốc trợ lý và chỉnh sửa của người dùng, được duyệt toàn bộ theo yêu
cầu; chưa được gán nhãn hai người độc lập. Chi tiết ở [baseline](danh-gia-yolov8n-dot3.md).

## Bằng chứng

- [Metrics 640](../data/detection-labeling/dot3-0060-0080/evaluation/metrics.json)
- [Metrics 960](../data/detection-labeling/dot3-0060-0080/evaluation-imgsz960/metrics.json)
- [Prediction 960](../data/detection-labeling/dot3-0060-0080/evaluation-imgsz960/predictions.jsonl)
- [Đường PR 960](../data/detection-labeling/dot3-0060-0080/evaluation-imgsz960/pr_curve.png)
- [Nhãn cố định](../data/detection-labeling/dot3-0060-0080/final-annotations.json)
