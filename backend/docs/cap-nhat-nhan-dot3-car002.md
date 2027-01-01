# Cập nhật nhãn đợt 3: motorcycle_024 → car_002

Ngày 31/12/2026. Người dùng xác nhận box f20_o5 ở ảnh 20 là ô tô và các ID khác
đúng. Đã đổi loại motorcycle → car và nối vào car_002 ở ảnh 17–19.

- Đã chốt 20/20 ảnh tracking, tổng 137 box và 28 ID: 23 motorcycle, 3 car,
  1 bus, 1 truck. Đây là bộ ID do trợ lý đề xuất rồi người dùng xác nhận, không phải
  GT hai người độc lập.
- Đồng bộ sửa loại của cùng box trong nhãn detection; giữ nguyên tọa độ.
- Nhãn cuối có 15 box car, 9 bus, 102 motorcycle và 11 truck.
- Lưu bản trước sửa và ghi nhận chỉ dẫn tại thư mục label-revisions/car024-to-car002.
- Chỉ tính lại điểm từ cache prediction, không chạy model lại hoặc đo lại tốc độ.

## Điểm detection sau sửa nhãn

| Lớp | AP50 imgsz 640 | AP50 imgsz 960 |
|---|---:|---:|
| Car | 94,07% | 97,88% |
| Bus | 55,38% | 84,44% |
| Motorcycle | 66,81% | 81,13% |
| Truck | 84,03% | 81,72% |
| mAP50 bốn lớp | 75,07% | 86,29% |

Điểm thay đổi vì nhãn được sửa, không phải vì model được cải tiến. Các báo cáo
ban đầu vẫn giữ số đo của phiên bản nhãn cũ để đối chiếu. Bộ tracking hiện có
ID đầy đủ để chuẩn bị chấm ByteTrack trên 20 ảnh 1 FPS, chưa phải toàn bộ clip 30 FPS.

## Tệp hiện hành

- [Nhãn tracking cuối](../data/detection-labeling/dot3-0060-0080/final-tracking-annotations.json)
- [Nhãn detection cuối](../data/detection-labeling/dot3-0060-0080/final-annotations.json)
- [Ghi nhận sửa nhãn](../data/detection-labeling/dot3-0060-0080/label-revisions/car024-to-car002/correction.json)
- [Metrics 640, nhãn v2](../data/detection-labeling/dot3-0060-0080/evaluation-label-v2/metrics.json)
- [Metrics 960, nhãn v2](../data/detection-labeling/dot3-0060-0080/evaluation-imgsz960-label-v2/metrics.json)
