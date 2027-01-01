# Đánh giá YOLOv8n trên Kaggle

**Phạm vi hiện hành: car (gồm van) và bus.** Truck đã được bỏ khỏi XML dẫn xuất
và ảnh minh chứng theo yêu cầu người dùng. Gói mới nằm tại
`backend/data/detector-eval-20261231/car-bus/kaggle/`, kết quả tại `car-bus/evaluation/`.
Xem [báo cáo hai lớp và giải thích màu/Precision/Recall/tốc độ](../../docs/bao-cao-danh-gia-yolov8n-car-bus.md).

Đã chạy đánh giá CPU và kiểm tra nhãn ngày 31/12/2026. Xem
[báo cáo thực đo](../../docs/bao-cao-danh-gia-yolov8n.md): cấu trúc JPG/XML hợp lệ,
nhưng có prediction khớp xe thật mà không có GT phù hợp và ảnh hưởng ranh giới vùng
bỏ qua. Điểm hiện tại là kết quả sơ bộ, không xác nhận nhãn đầy đủ cho mọi xe.

Gói này chỉ chạy detector trên JPG gốc và chấm với XML có sẵn. Không huấn luyện,
không chạy ByteTrack/CLIP và không sửa dịch vụ đang triển khai.

## Dữ liệu đã tìm thấy trên máy

Trong `tools/annotation/work/raw/`:

| Chuỗi | JPG | File nhãn |
|---|---:|---|
| MVI_20011 | 664 | MVI_20011.xml |
| MVI_20032 | 437 | MVI_20032.xml |

Đây là hai chuỗi cục bộ đã chọn, không phải toàn bộ UA-DETRAC. XML và tên ảnh
phải khớp chính xác theo số frame; script từ chối nếu có frame thiếu hoặc thừa.
Không cần tạo MP4. Có thể bổ sung chuỗi khác bằng `prepare_kaggle.py --sequences ...`.

## Tạo lại gói trên máy

Ví dụ PowerShell, từ gốc repo; dùng thư mục mới mỗi lần để bảo toàn kết quả:

```powershell
New-Item -ItemType Directory -Path backend/data/yolov8n-kaggle-new
docker cp trafficlens-ai-1:/models/yolov8n.pt backend/data/yolov8n-kaggle-new/yolov8n.pt
docker exec trafficlens-ai-1 python -c "import json,importlib.metadata as m; print(json.dumps({'ultralytics':m.version('ultralytics'),'torch':m.version('torch')}))" | Set-Content -Encoding utf8 backend/data/yolov8n-kaggle-new/runtime.json
python -X utf8 backend/scripts/detector_eval/prepare_kaggle.py --weights backend/data/yolov8n-kaggle-new/yolov8n.pt --runtime backend/data/yolov8n-kaggle-new/runtime.json --out backend/data/yolov8n-kaggle-new
```

Gói chứa đúng checkpoint lấy từ `/models/yolov8n.pt` của deployment, JPG, XML,
manifest và checksum. Notebook là tệp riêng, đã nhúng toàn bộ mã chấm;
không cần tải source của dự án lên Kaggle. Không đưa khóa/API key hoặc `.env` lên.

## Thao tác trên Kaggle

1. Vào **Datasets → New Dataset**, upload `trafficlens-yolov8n-input.zip`.
   Chọn **Private**, tạo dataset. Kaggle cần giải nén ZIP để bên trong có
   `manifest.json`, `yolov8n.pt`, `raw/MVI_20011/`, `raw/MVI_20032/`.
2. Tạo notebook, dùng **File → Import Notebook** (hoặc chức năng Upload Notebook)
   để nhập `evaluate-yolov8n-kaggle.ipynb`.
3. **Add Input** dataset vừa tạo.
4. Trong **Session options / Settings → Accelerator**, chọn GPU khả dụng.
   Bật Internet để notebook cài đúng phiên bản `ultralytics` được ghi từ deployment.
   Notebook giữ PyTorch có CUDA của Kaggle, không cài bản torch CPU của backend.
5. **Run All**. Cell kiểm tra phải in tên GPU. Notebook dùng GPU 0, batch 16,
   FP32, imgsz 640 và toàn bộ 1.101 ảnh. Không cần dùng cả hai GPU nếu chọn T4 x2.
6. Nếu GPU hết bộ nhớ, giảm `BATCH = 8` rồi chạy lại cell đánh giá. Đầu ra mỗi
   lượt được lưu trong thư mục mới. `STRIDE = 1` để chấm tất cả ảnh; đổi stride
   làm thay đổi tập đánh giá và cần được nêu rõ khi báo cáo.
7. Xem bảng, đường PR, báo cáo. Tải ZIP kết quả ở cell cuối hoặc trong mục Output.
   Lưu version có output để giữ kết quả sau khi phiên kết thúc. Save & Run All
   tạo một phiên chạy lại từ đầu; nếu đã chạy interactive thì tránh vô tình chạy
   lại chỉ để lưu, dùng tùy chọn lưu output khả dụng của Kaggle.
8. Mang `metrics.json`, `metrics.csv`, `report.md`, `pr_curve.png` và
   `predictions.jsonl` về máy để lưu bằng chứng của lượt đánh giá.

## Cách đọc kết quả

- Precision/Recall/F1: confidence **0,25**, đúng ngưỡng deployment tại lúc chuẩn bị.
- AP50: quét confidence trên prediction xuất từ ngưỡng **0,001**, ghép một-một,
  IoU ≥ 0,5; nội suy VOC all-point giống bộ chấm cũ trong repo. Không gọi đây
  là COCO AP với 101 điểm nội suy hoặc AP50:95.
- `car` gồm `car + van`; `bus` giữ nguyên. Mặc định `prepare_kaggle.py --classes car bus`
  tạo XML mới không chứa target truck/others và cập nhật density, không sửa XML nguồn.
- `vehicle` gộp car/bus trong phạm vi hiện hành; mAP50 chỉ trung bình car/bus có GT,
  không lấy thêm hàng vehicle. Chỉ đặt `--classes car bus truck` khi chủ động quay lại phạm vi cũ.
- Người, xe máy, xe đạp được đếm riêng, không chấm vì XML không cung cấp GT đó.
- Cả GT và prediction có ≥50% diện tích trong một ignored_region bị bỏ qua,
  theo quy ước đối xứng của bộ chấm hiện có. Không coi là kết quả chính thức
  trên bảng xếp hạng UA-DETRAC.
- Cột số xe GT cho biết support độc lập hơn số box; nhiều ảnh có thể là cùng xe.
- Tốc độ batch 1 gồm tiền xử lý, suy luận, NMS và overhead Python trong `predict`,
  đã warm-up và đồng bộ GPU. Không gồm đọc ảnh/Internet/Kafka/Spark/tracking.
  Chỉ đo mẫu các ảnh đầu; tốc độ batch lớn được lưu riêng để phản ánh lượt chấm.
- Số đo GPU Kaggle không chứng minh hệ thống CPU trên máy chạy nhanh như vậy.
- Ảnh dùng trực tiếp JPG gốc; không mô phỏng nén JPEG của simulator/Offline.

## Kiểm tra công cụ

```powershell
python -X utf8 -m unittest discover -s backend/scripts/detector_eval -p test_metrics.py -v
```

Các kiểm tra không chạy model. Kiểm tra toàn bộ JPG/XML và checksum được thực hiện
khi tạo gói và khi notebook bắt đầu chạy. Việc chấm thật cần chạy trên Kaggle;
chưa được thực hiện bằng các kiểm tra này.

`subset_results.py` tính lại phạm vi lớp từ prediction đã lưu, không inference lại.
`review_predictions.py --classes car bus` chỉ vẽ hai lớp này. Xanh lá là prediction
khớp GT; đỏ là prediction không khớp, không khẳng định chắc chắn không có xe thật;
xanh dương/cyan là GT. Trong ảnh GT-only của lượt cũ, xanh lá là GT chứ không phải YOLO.

Tài liệu: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks),
[GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage).
