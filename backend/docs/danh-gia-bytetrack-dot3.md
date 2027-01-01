# Đánh giá ByteTrack trên video đợt 3, đoạn 1:00–1:20

Đây là baseline trước cải tiến. Kết quả và giới hạn của [hai vòng thay đổi sau đó](cai-tien-bytetrack-dot3-hai-vong.md) được lưu riêng, không thay số liệu baseline bên dưới.

Đã đo cấu hình tracker đang dùng trong hệ thống trên **20 ảnh lấy mẫu 1 FPS**. Kết quả tracking gộp bốn loại xe: **IDF1 33,18%, HOTA 33,61%, 38 lần đổi ID**. Điểm nối ID còn thấp dù nhiều box YOLO phát hiện đúng.

## Phạm vi và nhãn

- Nguồn duy nhất: `đợt 3.mp4`, khoảng thời gian `[60, 80)` giây. Không dùng video camera1.
- 20 ảnh PNG gốc 848 × 480, thời điểm nguồn khoảng 60,0247 đến 79,0221 giây, cùng ảnh với bài đánh giá YOLOv8n.
- **137 lượt box của 28 phương tiện**: ô tô 15 box/3 ID, bus 9 box/1 ID, xe máy 102 box/23 ID, xe tải 11 box/1 ID. Một phương tiện xuất hiện ở nhiều ảnh tạo nhiều lượt box.
- Dùng `final-tracking-annotations.json`, tất cả 20 ảnh được duyệt. Đã áp dụng sửa nhãn `motorcycle_024` thành `car_002` ở ảnh 20 theo người dùng. Box và lớp khớp bản nhãn detection cuối.
- Nhãn bắt đầu từ bản gán trực quan của trợ lý, được người dùng kiểm tra, sửa và xác nhận; chưa có lượt gán nhãn độc lập thứ hai. Không lấy đầu ra tracker làm GT.

## Cấu hình thực tế được đo

Đã đọc cấu hình container `trafficlens-ai-1` và đối chiếu hash mã nguồn. Hệ thống dùng **ByteTrack của thư viện `trackers` 2.7.1**, thêm **Buffered IoU và IdentityGuard** từ overlay aifix. Đây là kết quả của tổ hợp đang dùng, không phải điểm ByteTrack nguyên bản hay toàn bộ pipeline ứng dụng.

| Tham số | Giá trị |
|---|---:|
| Tần suất mẫu | 1 FPS |
| Thời gian giữ track | 3 giây |
| Buffered IoU | 0,5 |
| Ngưỡng detection cao của tracker | 0,3 |
| Ngưỡng kích hoạt track | 0,25 |
| Ngưỡng guard `split` | 0,8 |
| Ngưỡng confidence đầu vào | 0,25 |
| YOLO | YOLOv8n, `imgsz=960`, CPU |

Detector được chạy lại bằng cùng trọng số và thiết lập bài detection: confidence lưu thô 0,001, NMS IoU 0,7, tối đa 300 box, chỉ bốn lớp đã gán nhãn. **133 box ngoài vùng bỏ qua ở confidence ≥ 0,25 khớp cache đã dùng để đánh giá detection**, kiểm tra cả lớp, confidence và tọa độ. Tracker nhận 134 detection trước khi lọc vùng bỏ qua, theo đúng thứ tự thời gian nguồn, bắt đầu với trạng thái rỗng.

Phép đo cô lập tracker: không gọi database, không chạy CLIP, OCR, thuộc tính, đổi nhãn rider/other, lưu track hay liên kết giữa các lượt xử lý. Vì chỉ đánh giá bốn lớp đã gán nhãn, đây không phải phép chạy lại đầy đủ đầu vào sáu lớp của dịch vụ AI.

## Kết quả

Chấm bằng **TrackEval 1.3.0**. HOTA là trung bình trên các mức IoU 0,05 đến 0,95; IDF1 và CLEAR dùng IoU 0,5. Phần trăm là giá trị metric nhân 100, không phải tỷ lệ xe được đếm đúng.

| Phạm vi | IDF1 ↑ | HOTA ↑ | ID switches ↓ | GT box / ID |
|---|---:|---:|---:|---:|
| Gộp bốn loại phương tiện | **33,18%** | **33,61%** | **38** | 137 / 28 |
| Ô tô | 42,86% | 49,66% | 4 | 15 / 3 |
| Bus | 77,78% | 64,80% | 1 | 9 / 1 |
| Xe máy | 24,05% | 23,06% | 30 | 102 / 23 |
| Xe tải | 31,58% | 33,47% | 3 | 11 / 1 |

Dòng gộp nối box theo vị trí và ID, không yêu cầu cùng lớp xe. Các dòng từng lớp tính cả ảnh hưởng sai lớp. Vì vậy không cộng hoặc lấy trung bình các dòng để thay thế dòng gộp; số ID switches bằng nhau trong lần này là trùng hợp. Không dùng dòng `COMBINED_SEQ` của file TrackEval vì nó cộng cả dòng gộp lẫn bốn lớp, làm đếm dữ liệu hai lần.

Ở dòng gộp, CLEAR ghi nhận **78 box khớp, 59 box GT không được khớp, 8 box dự đoán dư**, precision 90,70%, recall 56,93%; MOTA 23,36%. Có 60 ID dự đoán được chấm cho 28 ID GT. Một ID dự đoán có thể xuất hiện nhiều ảnh, và một xe thật có thể bị tách thành nhiều ID.

**IDF1** đánh giá khả năng giữ đúng danh tính trong toàn đoạn, thông qua ghép quỹ đạo GT với quỹ đạo dự đoán. **HOTA** cân bằng khả năng phát hiện box và liên kết danh tính. **ID switch** là lần một xe GT chuyển từ ID dự đoán đã ghép trước đó sang ID khác. Box đúng trong từng ảnh vẫn có thể bị giảm điểm mạnh nếu ID đổi liên tục.

## Đối chiếu nguyên nhân bằng ID

Audit từng ảnh tái hiện chính xác số TP/FN/FP và 38 ID switches của TrackEval. Trong 28 quỹ đạo GT, 18 quỹ đạo được khớp với nhiều hơn một ID công khai. Năm quỹ đạo chưa có box output nào khớp IoU 0,5 trong toàn mẫu: `car_003`, `motorcycle_001`, `motorcycle_003`, `motorcycle_009`, `motorcycle_023`.

- **Bus `bus_001`:** 8/9 lượt box được khớp. Ảnh 6–12 dùng ID công khai `4`, ảnh 13 thành `24`, trong khi ID ByteTrack nội bộ vẫn là `0`. Log guard ghi `split / appearance_and_geometry`; xe bị cắt biên và thay đổi hình dạng box ở ảnh 13. Đây là ví dụ lớp bảo vệ ID tạo thêm một lần đổi ID theo GT đã duyệt.
- **Ô tô `car_001`:** ID ByteTrack nội bộ vẫn `14`, nhưng ID công khai đổi `28 → 45` ở ảnh 16, cũng do guard `appearance_and_geometry`.
- **Ô tô `car_002`:** cả 4 lượt box ở ảnh 17–20 được khớp, nhưng ID công khai lần lượt `51 → 56 → 58 → 60`: nhận diện đủ box vẫn có 3 lần đổi ID. ID nội bộ cũng thay đổi, nên lỗi không chỉ nằm ở guard.
- **Xe máy `motorcycle_004`:** 5/5 lượt box được khớp nhưng có 5 ID công khai và 5 ID nội bộ khác nhau, tạo 4 lần đổi ID. Khoảng cách một giây giữa các ảnh là thách thức rõ trong mẫu này; cần thử nghiệm tần suất cao hơn để đo mức cải thiện.
- **Xe tải `truck_001`:** dòng gộp khớp 9/11 lượt box, trong đó một lượt được gọi là car, một lượt là bus. Vì vậy dòng riêng truck chỉ khớp 7/11. ID nội bộ vẫn `8` ở các lượt khớp, nhưng ID công khai bị tách thêm ba lần.

Toàn bộ lượt replay có 39 sự kiện guard `split`: 38 do `appearance_and_geometry`, một do `confident_class_change`. **39 sự kiện guard không đồng nghĩa với 38 ID switches của bộ chấm**: sự kiện có thể thuộc box không khớp GT; một số ID switches đến từ ByteTrack đổi ID nội bộ.

## Vùng bỏ qua và thời gian

YOLO và tracker vẫn nhận detection trong vùng bỏ qua. Sau tracking, phép chấm loại box GT và box dự đoán nếu từ 50% diện tích trở lên nằm trong một vùng bỏ qua đã được duyệt. Lần này **không loại box GT nào**, chỉ loại **1 box output**. Vùng và nhãn được giữ nguyên, không sửa theo kết quả dự đoán.

Thời gian trung bình **8,91 ms/ảnh**, trung vị **7,90 ms/ảnh**, chỉ gồm ByteTrack + guard. Đo một lượt CPU trong container giới hạn 2 CPU/3 GB RAM; không tính YOLO, đọc ảnh, thuộc tính, truyền dữ liệu hoặc lưu DB. Không dùng con số này làm FPS toàn ứng dụng; **1 FPS** là tần suất ảnh đầu vào đã chọn.

## Việc nên làm tiếp

Ưu tiên điều tra và sửa các trường hợp guard tách sai đã có bằng chứng, đồng thời kiểm tra các lần ByteTrack đổi ID xe máy. Nếu thử tăng tần suất mẫu, cần bổ sung nhãn ID cho ảnh trung gian trước khi so sánh IDF1/HOTA; chỉ chạy tracker ở FPS khác chưa tạo ra bộ GT dày hơn.

Giữ kết quả này làm baseline. Mọi tinh chỉnh theo các lỗi ở đây cần được ghi rõ và kiểm tra thêm trên đoạn video chưa dùng để sửa code. Một đoạn 20 giây với 20 ảnh liên quan chặt chẽ chưa đủ kết luận hiệu quả trên toàn hệ thống hoặc video khác. Chưa thay đổi cấu hình hoặc mã tracker đang chạy.

## Tệp kết quả và tái hiện

Trong [tracking-evaluation](../data/detection-labeling/dot3-0060-0080/tracking-evaluation):

- [review.html](../data/detection-labeling/dot3-0060-0080/tracking-evaluation/review.html): mở bằng trình duyệt để bật/tắt GT và kết quả, chuyển từng ảnh, xem những ID vừa đổi.
- [metrics.json](../data/detection-labeling/dot3-0060-0080/tracking-evaluation/metrics.json), `metrics.csv`: số liệu tổng và từng lớp.
- `identity-audit.json`, `frame-matches.csv`, `identity-switches.csv`: quỹ đạo, từng phép ghép và từng lần đổi ID.
- `raw-detections.jsonl`, `replay.json`: detection chưa lọc, ID nội bộ, ID công khai, log guard, timing, phiên bản và hash mã.
- `mot/`: đầu vào MOT và bảng chi tiết TrackEval. Class `pedestrian` trong các bảng chỉ là bộ chuyển định dạng MOT; `DO_PREPROC=False`, không áp dụng luật loại xe của MOT17.
- `live-config-inspection.json`: cấu hình và hash đọc từ container đang dùng, khớp bốn module tracker của bài đo.

Hash SHA256 nhãn tracking: `bb579d9ed6dd29cc36a0410e295db3c1cf2a5bf062b122f6555733de6d33d9bd`.
Nhãn detection: `73e934d105dd031252b9f9f689f3a323ef7dcb0872c78809a3dfd68a8a67c560`.
Trọng số: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.

Các script dùng riêng cho bộ nhãn này:

```powershell
# Cài bộ chấm riêng, không thay dependency AI đang chạy.
backend/.venv/Scripts/python.exe -m pip install --no-deps --target backend/data/tracking-eval-runtime trackeval==1.3.0

# Replay trong image AI, backend gắn chỉ đọc tại /app, thư mục kết quả mới gắn tại /reports:
# python /app/scripts/tracking_eval/evaluate_manual_tracking.py replay --data /app/data/detection-labeling/dot3-0060-0080 --output /reports --weights /app/data/yolov8n-kaggle-20261231/yolov8n.pt
# Replay yêu cầu thư mục kết quả rỗng để tránh ghi đè baseline.

backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/evaluate_manual_tracking.py score --data backend/data/detection-labeling/dot3-0060-0080 --output backend/data/detection-labeling/dot3-0060-0080/tracking-evaluation
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/audit_manual_tracking.py --output backend/data/detection-labeling/dot3-0060-0080/tracking-evaluation
backend/.venv/Scripts/python.exe -X utf8 -m unittest discover -s backend/scripts/tracking_eval -p test_manual_tracking.py
```

Đã kiểm tra: 4 test audit qua, số ghép và đổi ID khớp TrackEval, đầu vào detector khớp baseline, hash hai bộ nhãn không thay đổi sau đánh giá.
