# Đánh giá YOLOv8n — ô tô và bus

Cập nhật ngày **31/12/2026** theo yêu cầu bỏ truck khỏi dataset đánh giá.
Phạm vi hiện hành là **car (gồm van) và bus**. XML dẫn xuất không còn target
truck/others; ảnh minh chứng chỉ vẽ car/bus. Ảnh gốc vẫn có thể chứa xe ngoài phạm vi.

Đã tính lại từ prediction của lượt CPU trên 1.101 ảnh, **không chạy YOLO lại**.
Số đo tốc độ lấy từ lượt inference gốc. [Bản ba lớp](bao-cao-danh-gia-yolov8n.md)
được giữ để đối chiếu.

**Điểm số vẫn là sơ bộ:** cấu trúc JPG/XML đạt kiểm tra, nhưng kiểm tra ảnh đã tìm
thấy xe thật không có GT khớp và ảnh hưởng ranh giới vùng bỏ qua. Chưa dùng các
điểm này để khẳng định độ chính xác tổng quát hoặc chất lượng toàn hệ thống.

## 1. Dataset hiện hành

| Chuỗi | Ảnh / frame XML | Box car/bus trước bỏ qua | Xe trước bỏ qua | Box được chấm | Xe được chấm |
|---|---:|---:|---:|---:|---:|
| MVI_20011 | 664 / 664 | 7.444 | 52 | 5.714 | 51 |
| MVI_20032 | 437 / 437 | 1.657 | 9 | 1.410 | 9 |
| Tổng | 1.101 / 1.101 | 9.101 | 61 | 7.124 | 60 |

Tập XML mới chỉ còn loại gốc `car`, `van`, `bus`; `van → car` khi chấm. Đã loại
211 target/lượt xuất hiện ngoài phạm vi ở MVI_20011, không phải 211 xe độc lập.
Giữ nguyên ảnh, số frame, vùng bỏ qua, checkpoint và XML nguồn; XML dẫn xuất cập
nhật density. Đã kiểm tra tính toàn vẹn ZIP, loại nhãn và số target sau lọc.

Không có GT đầy đủ cho người, xe máy, xe đạp nên không chấm các lớp đó.
Việc bỏ truck không xóa các lần model gọi nhầm xe ngoài lớp thành car/bus.

- [Dataset Kaggle mới](../data/detector-eval-20261231/car-bus/kaggle/trafficlens-yolov8n-input.zip)
- [Notebook mới](../data/detector-eval-20261231/car-bus/kaggle/evaluate-yolov8n-kaggle.ipynb)
- [Nhãn CSV, có cột scored](../data/detector-eval-20261231/car-bus/evaluation/labels.csv)
- [Manifest dataset](../data/detector-eval-20261231/car-bus/kaggle/manifest.json)

## 2. Màu box

Trong [ảnh prediction hiện hành](../data/detector-eval-20261231/car-bus/prediction-review/unmatched_contact_sheet.jpg):

| Màu | Ý nghĩa |
|---|---|
| Xanh lá | Prediction khớp một GT cùng lớp, IoU ≥0,5, ghép một-một |
| Đỏ | Prediction không khớp theo bộ chấm; bị tính FP |
| Xanh dương/cyan, nét mảnh | Box GT được giữ để chấm |
| Vùng xám | Vùng bỏ qua lấy từ XML |

**Đỏ không đồng nghĩa chắc chắn không có xe thật.** Có thể thiếu GT phù hợp, sai
loại, lệch box hoặc bị ảnh hưởng quy tắc vùng bỏ qua.

Ảnh `audit/gt_contact_sheet.jpg` của lượt trước chỉ vẽ nhãn chuẩn: xanh lá trong
ảnh đó là GT, không phải kết quả YOLO. Không lấy box bus xanh trong ảnh GT để kết
luận YOLO đã nhận diện bus đúng.

## 3. GT thiếu hoặc khác phạm vi ảnh hưởng số liệu thế nào?

Prediction đúng về mặt có xe nhưng không có GT khớp vẫn bị tính FP. Điều này có
thể làm Precision và đường PR/AP bị đánh giá thấp. Recall chỉ tính đối tượng đã
có nhãn, nên không mô tả khả năng tìm mọi xe thực tế; thiếu nhãn xe khó còn có thể
làm Recall trông cao hơn mức đại diện toàn cảnh.

Không kết luận toàn bộ dataset sai: xe đỗ, bị cắt biên hoặc ngoài vùng quan tâm có
thể được chủ ý bỏ khỏi phạm vi nhãn. Cần thống nhất phạm vi đó với cách lọc prediction.

Các trường hợp cần duyệt gồm MVI_20011 frame 134/492 và MVI_20032 frame 3/243.
Có 47 lượt prediction car khớp IoU ≥0,5 với GT đã bị bỏ qua, nhưng prediction vẫn
được giữ vì nằm khác phía ngưỡng diện tích 50% của vùng bỏ qua. Không lấy mọi box
đỏ làm nhãn đúng tự động. Cần duyệt nhãn/phạm vi độc lập trước khi chốt điểm.

## 4. Kết quả sơ bộ hai lớp

Precision/Recall tại confidence **0,25**, ghép cùng lớp, IoU ≥0,5. AP50 dùng
prediction từ confidence 0,001, nội suy VOC all-point; không phải COCO AP50:95.

| Lớp | Xe GT | Box GT | TP | FP | FN | Precision | Recall | F1 | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car, gồm van | 59 | 7.029 | 6.394 | 961 | 635 | 86,93% | 90,97% | 88,90% | 92,29% |
| bus | 1 | 95 | 34 | 118 | 61 | 22,37% | 35,79% | 27,53% | 14,77% |

**mAP50 hai lớp = 53,53%.** Điểm từng lớp không đổi; thay đổi trung bình đến từ
đổi phạm vi lớp, không chứng minh model tốt hơn. Không gọi AP50(car) 92,29% là
mAP của cả hai lớp. Bus chỉ có một xe qua 95 frame, chưa đủ đa dạng để kết luận rộng.

### Vì sao bus khoanh đúng ở một ảnh mà Precision/Recall thấp?

- **Precision = đúng / tất cả box dự đoán bus = 34 / 152 = 22,37%.**
  Có 118 box bus không khớp GT bus; model có thể gọi xe khác thành bus.
- **Recall = đúng / tất cả box bus có trong GT = 34 / 95 = 35,79%.**
  Có 61 lượt GT bus không được ghép đúng ở confidence 0,25.

Đối chiếu 95 lượt GT bus trong prediction gốc:

| Trạng thái | Số lượt |
|---|---:|
| Đúng bus, confidence ≥0,25 và IoU ≥0,5 | 34 |
| Có box bus đạt IoU nhưng confidence dưới 0,25, không có lớp khác đạt điều kiện ở ngưỡng vận hành | 34 |
| Có prediction loại khác đạt điều kiện, nhưng không có bus hợp lệ | 24 |
| Không có box bus đạt IoU ≥0,5 và không thuộc các nhóm trên | 3 |

Một lần khoanh đúng không đại diện cả 95 frame. Các lần gọi xe khác thành bus làm
Precision giảm. Bỏ truck khỏi dataset không xóa lỗi gọi nhầm thành bus hoặc các
lần bus bị dự đoán sang loại khác.

## 5. Tốc độ 194,49 ms/ảnh

Điều tra thêm 34 lượt confidence thấp và 27 lượt còn lại, kèm thử ngưỡng toàn bộ
prediction: [báo cáo điều tra bus](dieu-tra-bus-yolov8n.md). Ba lượt không có box bus
khớp vẫn có box loại khác đúng vị trí nhưng confidence dưới 0,25.

Đây là trung bình gọi `predict` batch 1 trên 30 ảnh đầu sau 5 lượt warm-up:
**194,49 ms/ảnh = 0,19449 giây/ảnh ≈ 5,14 ảnh/giây**.

Chỉ chạy **YOLO tìm box và lớp đối tượng**, gồm resize/chuẩn hóa, suy luận, NMS
và overhead Python. Không chạy tracking, màu xe, áo/mũ, CLIP hoặc OCR. Ảnh đã đọc
sẵn cho benchmark batch 1, nên không gồm đọc JPEG từ ổ đĩa.

Điều kiện: CPU container giới hạn 2 lõi, 3 GB RAM, PyTorch 2 thread, FP32, imgsz
640. Đây là điều kiện phép đo, không phải tốc độ cố định của mọi máy chạy YOLOv8n.
Chưa phân rã thời gian để quy toàn bộ độ chậm cho một thành phần.

- Nếu cần đủ 25 FPS, mức 5,14 FPS này chưa theo kịp thời gian thực. Một giây nội
  dung 25 frame cần khoảng 4,86 giây gọi YOLO theo tốc độ mẫu, chưa tính phần khác.
- Lấy mẫu 1–2 frame/giây là khối lượng khác với chạy mọi frame video. Tốc độ toàn
  pipeline vẫn cần đo riêng.
- p50 / p95 của mẫu batch 1: 196,64 / 237,31 ms.
- Vòng chấm 1.101 ảnh gồm đọc ảnh và ghi prediction: 313,50 giây, không gồm tải
  model, warm-up, checksum, tính điểm hoặc benchmark batch 1. Không phải độ trễ streaming.

## 6. Bằng chứng và tái lập

Checkpoint SHA256: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
Metadata có 3.157.200 tham số và tham chiếu huấn luyện `coco.yaml`.
Runtime inference: PyTorch `2.15.0+cpu`, Ultralytics `8.4.227`, OpenCV `5.1.0`.

Một lượt inference đã chạy; cập nhật này chỉ tính lại từ prediction và tạo dataset,
ảnh minh chứng mới. Tám kiểm tra bộ chấm đạt, gồm kiểm tra việc loại lớp ngoài phạm
vi không xóa nhầm FP bus. Nhãn nguồn và kết quả cũ được giữ để đối chiếu.

- [Metrics hiện hành](../data/detector-eval-20261231/car-bus/evaluation/metrics.json)
- [Bảng CSV](../data/detector-eval-20261231/car-bus/evaluation/metrics.csv)
- [Đường PR](../data/detector-eval-20261231/car-bus/evaluation/pr_curve.png)
- [Ảnh minh chứng không vẽ truck](../data/detector-eval-20261231/car-bus/prediction-review/unmatched_contact_sheet.jpg)
- [Chẩn đoán bus từ prediction gốc](../data/detector-eval-20261231/audit/bus_diagnosis.json)
- [Kiểm tra nhãn nguồn](../data/detector-eval-20261231/audit/label_audit.json)
- [Thiết lập lượt CPU gốc](../data/detector-eval-20261231/run.json)
