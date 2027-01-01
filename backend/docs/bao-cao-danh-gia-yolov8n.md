# Đánh giá YOLOv8n và kiểm tra nhãn detection

> **Bản lưu phạm vi ba lớp.** Người dùng đã bỏ truck khỏi dataset đánh giá.
> Xem [báo cáo hiện hành chỉ gồm car và bus](bao-cao-danh-gia-yolov8n-car-bus.md).
> Các bảng ba lớp bên dưới giữ để đối chiếu lịch sử, không phải phạm vi hiện hành.

Ngày chạy: **31/12/2026**. Đã chạy suy luận thật trên **1.101 ảnh** của hai chuỗi
UA-DETRAC cục bộ, trước ByteTrack. Chạy trên **CPU**, không chạy trên Kaggle.

**Kết luận:** dữ liệu đạt kiểm tra cấu trúc ảnh/XML, nhưng chưa thể coi nhãn là đầy đủ
cho mọi xe nhìn thấy. Kiểm tra trực quan các prediction không khớp đã tìm thấy xe có
thật không có GT tương ứng và ảnh hưởng của ranh giới vùng bỏ qua. Các điểm bên dưới
là **kết quả sơ bộ theo bộ XML và quy ước chấm hiện có**, chưa phải kết luận chất
lượng tổng quát hoặc kết quả benchmark chính thức của UA-DETRAC.

## 1. Dữ liệu và mức đầy đủ của nhãn

| Chuỗi | Ảnh / frame XML | Box GT gốc | Xe GT gốc | Box GT sau bỏ qua | Xe GT sau bỏ qua |
|---|---:|---:|---:|---:|---:|
| MVI_20011 | 664 / 664 | 7.655 | 53 | 5.898 | 52 |
| MVI_20032 | 437 / 437 | 1.657 | 9 | 1.410 | 9 |
| Tổng | 1.101 / 1.101 | 9.312 | 62 | 7.308 | 61 |

Kiểm tra trên toàn bộ tập:

- Tất cả ảnh đọc được, kích thước 960×540, số frame liên tục từ 1 và khớp XML.
- Không trùng ID trong cùng frame, không có hai box trùng hoàn toàn trong một frame.
- ID giữ nguyên loại xe giữa các frame; trường density khớp số target trong XML.
- Box có tọa độ hữu hạn, diện tích dương và giao với ảnh; các vùng bỏ qua hợp lệ.
- Có 249 box vượt một phần biên ảnh, nhưng không có box nằm hoàn toàn ngoài ảnh.
  Giữ nguyên tọa độ gốc, không tự cắt hoặc sửa nhãn.
- Checksum toàn bộ ảnh, XML và checkpoint khớp manifest của gói đã chuẩn bị.

XML có `car`, `van`, `bus`, `others`. Theo quy ước hiện có của dự án, `van → car`,
`others → truck`. Không có GT đầy đủ cho **person, motorcycle, bicycle**, nên không
chấm ba lớp này. Các nhãn thuộc tính A/B của lô 329 mẫu là quy trình khác; không
thay thế bộ box đầy đủ trên từng frame trong thí nghiệm detection này.

### Kiểm tra trực quan và hạn chế mới phát hiện

Đã xem sáu frame GT lấy ở đầu/giữa/cuối hai chuỗi và sáu frame được chọn để kiểm tra
prediction ô tô không khớp có confidence cao. Mẫu thứ hai phục vụ chẩn đoán,
không dùng để ước lượng tỷ lệ nhãn bị thiếu trên toàn tập.

- Box GT trên sáu frame đầu không cho thấy lệch hệ tọa độ rõ ràng.
- Một số prediction không khớp bao quanh **xe có thật**, ví dụ xe ở lề đường trong
  MVI_20032 frame 3 và 243, hoặc xe bị cắt biên trong MVI_20011 frame 134/492.
  Chúng không có GT tương ứng đạt điều kiện ghép của bộ chấm hiện tại. Điều này có
  thể liên quan phạm vi đối tượng được gán nhãn và vùng bỏ qua; không thể coi tất cả
  các FP này là model tưởng tượng ra xe.
- Có **47 lượt prediction ô tô** khớp IoU ≥0,5 với GT đã bị loại bởi vùng bỏ qua,
  trong khi prediction chưa đạt ngưỡng diện tích để bị loại: 36 ở MVI_20011 và 11 ở
  MVI_20032. Ví dụ rõ ở frame 303 của MVI_20032.
- Nhóm “ít/không chồng lấn GT cùng lớp” có 273 lượt ở MVI_20011 và 579 lượt ở
  MVI_20032. Đây chỉ là phân loại hình học, **không phải** kết luận tất cả các lượt
  đó là nhãn thiếu hoặc tất cả đều là nhận nhầm.

Trạng thái cần phân biệt: **cấu trúc PASS; mức đầy đủ ngữ nghĩa/phạm vi chấm cần
duyệt thêm**. Không thêm nhãn từ prediction YOLO để chấm chính YOLO; không sửa XML,
vùng bỏ qua hoặc ngưỡng theo các kết quả này.

Minh chứng:

- [Kiểm tra nhãn toàn bộ ảnh](../data/detector-eval-20261231/audit/label_audit.json)
- [Kiểm tra ID, loại xe và vùng bỏ qua](../data/detector-eval-20261231/audit/annotation_consistency.json)
- [Sáu frame GT](../data/detector-eval-20261231/audit/gt_contact_sheet.jpg)
- [Ảnh prediction không khớp](../data/detector-eval-20261231/prediction-review/unmatched_contact_sheet.jpg)
- [Box và frame chẩn đoán](../data/detector-eval-20261231/prediction-review/review.json)

## 2. Cấu hình và phương pháp

- Checkpoint: đúng file `yolov8n.pt` đã sao chép từ deployment, SHA256
  `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
- Metadata checkpoint: 3.157.200 tham số; tham chiếu dữ liệu huấn luyện `coco.yaml`;
  phiên bản tạo checkpoint `8.0.0.dev0`. Đây là thông tin lưu trong checkpoint,
  không phải hồ sơ xác minh toàn bộ dữ liệu huấn luyện.
- Container đánh giá riêng, không mạng, giới hạn 2 CPU và 3 GB RAM; không đổi cấu
  hình, restart hoặc ghi dữ liệu vào các dịch vụ TrafficLens đang triển khai.
- PyTorch `2.15.0+cpu`, Ultralytics `8.4.227`, OpenCV `5.1.0`; 2 thread PyTorch.
- Đầu vào: JPG gốc; `imgsz=640`, rectangular padding, FP32, batch 4, stride 1.
  Không mô phỏng bước nén JPEG của simulator/Offline.
- NMS IoU 0,7, tối đa 300 prediction/ảnh; xuất prediction từ confidence 0,001.
- Ghép một-một, theo confidence giảm dần, IoU ≥0,5 và đúng lớp.
- Precision/Recall/F1 tại confidence **0,25**. AP50 dùng đường PR từ prediction
  confidence ≥0,001, nội suy VOC all-point; không phải COCO AP50:95.
- GT và prediction có ít nhất 50% diện tích trong **một** ignored_region bị loại
  theo quy ước đối xứng đã có trong dự án. Hạn chế của quy tắc này được nêu ở trên.
- Hàng `vehicle` gộp car/bus/truck và không xét phân biệt loại; không cộng hàng
  này vào mAP50 theo lớp.

## 3. Kết quả sơ bộ

Các tỷ lệ trong bảng là phần trăm. “Xe GT” là số danh tính có nhãn còn được chấm;
“Box GT” là số lần xuất hiện trên các ảnh, không phải số xe độc lập.

| Lớp | Xe GT | Box GT | TP | FP theo bộ chấm | FN | Precision | Recall | F1 | AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| car (gồm van) | 59 | 7.029 | 6.394 | 961 | 635 | 86,93 | 90,97 | 88,90 | 92,29 |
| bus | 1 | 95 | 34 | 118 | 61 | 22,37 | 35,79 | 27,53 | 14,77 |
| truck (quy đổi others) | 1 | 184 | 82 | 183 | 102 | 30,94 | 44,57 | 36,53 | 22,34 |
| vehicle, không phân biệt loại | 61 | 7.308 | 6.657 | 1.115 | 651 | 85,65 | 91,09 | 88,29 | 92,47 |

**mAP50 ba lớp = 43,13%**, là trung bình AP50 của car/bus/truck. Không gọi AP50(car)
92,29% là mAP của toàn model. Bus và truck chỉ có một xe mỗi lớp; nhiều frame của
cùng một xe không thay thế được sự đa dạng mẫu độc lập.

| Chuỗi, lớp car | Precision | Recall | AP50 |
|---|---:|---:|---:|
| MVI_20011 | 93,10 | 88,84 | 94,51 |
| MVI_20032 | 70,35 | 99,43 | 91,03 |

Chênh lệch Precision cần đọc cùng ảnh minh chứng: có cả khác biệt giữa prediction
và lớp GT, sai lệch vị trí, ảnh hưởng vùng bỏ qua và xe thấy được nhưng không có GT
khớp. Không diễn giải toàn bộ chênh lệch này thành lỗi của riêng model.

## 4. Thời gian xử lý

| Phép đo | Kết quả |
|---|---:|
| Thời gian vòng chấm 1.101 ảnh, gồm đọc ảnh và ghi prediction | 313,50 giây |
| Thời gian gọi predict của các batch, trung bình mỗi ảnh | 195,62 ms |
| Batch 1, trung bình 30 ảnh đầu sau 5 lượt warm-up | 194,49 ms/ảnh |
| Batch 1, p50 / p95 | 196,64 / 237,31 ms |

Thời gian vòng chấm không gồm kiểm tra checksum, tải model, warm-up, tính điểm,
vẽ biểu đồ hoặc lượt benchmark batch 1. Thời gian `predict` gồm tiền xử lý, suy
luận, NMS và overhead Python; không gồm đọc ảnh hoặc mạng. Đây là CPU trong
container riêng, không phải độ trễ Streaming và chưa phải số đo GPU Kaggle.

## 5. Kết luận sử dụng trong đồ án

Có thể báo cáo đây là **thí nghiệm detector trên hai chuỗi cục bộ, với nhãn và quy
ước chấm được công bố**, kèm kết quả sơ bộ và minh chứng hạn chế. Chưa nên dùng nó
để khẳng định độ chính xác cuối cùng của cả sáu lớp hoặc toàn hệ thống.

Để có kết quả chính thức đáng tin cậy hơn, cần thống nhất phạm vi đối tượng/vùng
đánh giá, duyệt độc lập các trường hợp không có GT hoặc ở ranh giới vùng bỏ qua,
bổ sung nhãn nếu phạm vi yêu cầu và tăng số xe độc lập của bus/truck. Sau khi chốt
nhãn và quy tắc, thực hiện lượt chấm mới và giữ cả kết quả cũ để so sánh minh bạch.

Chấm sáu lớp cần box GT đầy đủ thêm cho người, xe máy, xe đạp trên các frame được
đánh giá. Các crop/track ứng viên do YOLO tạo không đáp ứng được yêu cầu này.

## 6. Kiểm chứng và tệp kết quả

- Một lượt đánh giá thật trên 1.101 ảnh; thêm benchmark tốc độ 30 ảnh và warm-up.
- Sáu kiểm tra bộ chấm đạt, không dùng model trong các kiểm tra này.
- Lưu prediction, tham số, phiên bản, checksum và mã nguồn của lượt chạy; nhãn gốc
  giữ nguyên. Không chạy kiểm thử Streaming/Kafka/Spark vì lượt này chỉ chấm detector.

Tệp:

- [metrics.json](../data/detector-eval-20261231/results/metrics.json)
- [metrics.csv](../data/detector-eval-20261231/results/metrics.csv)
- [Đường Precision–Recall](../data/detector-eval-20261231/results/pr_curve.png)
- [Prediction từng ảnh](../data/detector-eval-20261231/results/predictions.jsonl)
- [Thiết lập container](../data/detector-eval-20261231/run.json)
- [Notebook với mã chấm hiện tại](../data/detector-eval-20261231/evaluate-yolov8n-kaggle.ipynb)
- [Hướng dẫn công cụ](../scripts/detector_eval/README.md)
