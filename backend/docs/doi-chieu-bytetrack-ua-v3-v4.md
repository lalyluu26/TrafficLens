# Đối chiếu ByteTrack vòng 3 và vòng 4 trên hai chuỗi UA-DETRAC cục bộ

**Đã chạy thật cả hai phiên bản, không chỉnh tham số sau khi xem kết quả.** Trên hai chuỗi `MVI_20011` và `MVI_20032`, các chỉ số được chấm của vòng 3 và vòng 4 **bằng nhau**: IDF1 gộp ô tô/bus **85,25%**, HOTA **67,37%**, **3 lần đổi ID**. Trong phạm vi phép thử này, vòng 4 không làm giảm điểm ô tô/bus; cũng không có bằng chứng nó cải thiện điểm UA này.

Giữ vòng 4 làm bản phát triển hiện tại vì kết quả xe máy/xe tải trên đợt 3 đã cải thiện và phép kiểm tra UA chưa thấy giảm điểm ô tô/bus. Kết luận không mở rộng thành “tốt hơn trên toàn UA-DETRAC” hoặc “đã xử lý tốt bus”.

## Kết quả gộp ô tô/bus

| Chuỗi | Ảnh được chấm | IDF1 vòng 3 | IDF1 vòng 4 | HOTA vòng 3 | HOTA vòng 4 | Đổi ID vòng 3 → 4 |
|---|---:|---:|---:|---:|---:|---:|
| MVI_20011 | 133 | 87,72% | **87,72%** | 69,07% | **69,07%** | 3 → **3** |
| MVI_20032 | 88 | 77,25% | **77,25%** | 62,12% | **62,12%** | 0 → **0** |
| **Gộp hai chuỗi** | **221** | **85,25%** | **85,25%** | **67,37%** | **67,37%** | **3 → 3** |

Dòng gộp do TrackEval kết hợp hai chuỗi, không phải trung bình cộng các phần trăm. Scope gộp nối box và ID phương tiện trong hai lớp car/bus, không yêu cầu loại dự đoán trùng loại GT. Phần từng lớp bên dưới tính cả ảnh hưởng sai loại. Không cộng các scope `vehicles_all`, `car`, `bus` với nhau.

GT được chấm: MVI_20011 có **1.143 lượt box / 51 ID**, MVI_20032 có **285 lượt box / 9 ID**; tổng **1.428 lượt box / 60 ID theo chuỗi**. Đây không phải số frame hoặc số xe của toàn UA-DETRAC.

| Chuỗi | TP / FP / FN vòng 3 | TP / FP / FN vòng 4 |
|---|---|---|
| MVI_20011 | 1.021 / 141 / 122 | 1.021 / 141 / 122 |
| MVI_20032 | 275 / 152 / 10 | 275 / 152 / 10 |
| Gộp | **1.296 / 293 / 132** | **1.296 / 293 / 132** |

Các FP tuân theo XML và quy tắc vùng bỏ qua hiện có. Với hạn chế nhãn đã tìm thấy trước đây, không mặc định mọi FP đều là phát hiện một xe không tồn tại.

## Kết quả từng lớp: bus vẫn là điểm yếu

| Lớp, gộp hai chuỗi | IDF1 cả hai bản | HOTA cả hai bản | Đổi ID | GT box / ID | TP / FP / FN |
|---|---:|---:|---:|---:|---|
| Ô tô, gồm van | **85,48%** | **67,58%** | 3 | 1.409 / 59 | 1.270 / 269 / 139 |
| Bus | **34,78%** | **27,16%** | 0 | **19 / 1** | **12 / 38 / 7** |

Bus chỉ có **một xe trong MVI_20011**, xuất hiện ở 19 ảnh được lấy mẫu. MVI_20032 không có GT bus và không có output bus được chấm; các số 0 của scope bus ở chuỗi đó không phải phép đánh giá có support.

Mặc dù không đổi ID bus trong các lần ghép, vẫn có nhiều box bus không khớp và các lượt bỏ sót/sai loại. Vì vậy điểm IDF1/HOTA bus thấp, không thể dùng điểm gộp 85,25% để kết luận hệ thống theo dõi bus tốt. Lượng mẫu cũng chưa đủ đa dạng để khái quát cho bus nói chung.

## Dữ liệu và tính công bằng của phép thử

- Nguồn: thư mục JPG + XML cục bộ `tools/annotation/work/raw/MVI_20011`, `MVI_20032`. Có lần lượt **664 và 437 ảnh**, tổng **1.101 ảnh nguồn**. Không tạo MP4 hoặc lấy ảnh từ video đã mã hóa lại.
- Dùng **25 FPS nguồn theo quy ước đã có trong dự án** (`scripts/eval/eval_common.py`), lấy 5 FPS: frame nguồn `1,6,11,...,661` và `1,6,11,...,436`. JPG không mang PTS để tự suy ra FPS; thời gian là thời gian quy ước của phép thử.
- 221 ảnh được kiểm tra đọc được, 960×540; hash ảnh được xác nhận lúc cache và replay. Kiểm tra XML/ảnh đầy đủ theo số frame, ID không trùng trong cùng frame, loại của ID ổn định, box hữu hạn/diện tích dương.
- Chấm **car + van → car, bus** như phạm vi UA đã được người dùng chốt. Không đưa truck trở lại GT chấm, không chấm xe máy/người/xe đạp.
- Để giữ giao thức đầu vào giống thí nghiệm đợt 3, YOLO/tracker vẫn xử lý bốn lớp car/bus/motorcycle/truck. Chỉ output car/bus được chấm. Xe ngoài phạm vi không được tính GT, nhưng việc detector gọi nhầm chúng thành car/bus vẫn có thể tạo FP.
- Cùng checkpoint YOLOv8n, `imgsz=960`, NMS IoU 0,7, max_det 300, rect=True, confidence lưu thô 0,001. Cache thô dùng chung, không lọc vùng bỏ qua trước tracking.
- Vòng 3 nhận detection ≥0,25; vòng 4 nhận từ 0,10 rồi gate box yếu theo quy tắc đã chọn trên đợt 3. Các ngưỡng ByteTrack/BIoU/guard giữ theo hai bản được đóng băng, không điều chỉnh theo UA.
- Mỗi phiên bản chạy trong **tiến trình mới**, mỗi chuỗi bắt đầu bằng tracker rỗng. Runtime Python của từng phiên bản được giữ riêng và kiểm tra hash; năm module tracker khớp snapshot của đúng vòng 3/vòng 4, không dùng mã vòng 4 giả làm vòng 3.

### Vì sao điểm hai bản bằng nhau?

Đã xác nhận các tập box, lớp và confidence car/bus theo từng ảnh bằng nhau giữa hai bản. ID số có thể khác ở MVI_20032 do cấp thêm ID cho đối tượng ngoài phạm vi; bản thân số ID khác không phải ID switch.

Vòng 4 có chấp nhận thêm **2 ứng viên yếu ở MVI_20011 và 9 ở MVI_20032** cho cơ chế phục hồi hai bánh. Các đối tượng đó không có GT xe máy được chấm trong bài này. Kết quả của cả 18 hàng metric (2 bản × 3 scope × 3 mức chuỗi/gộp) trùng nhau theo scope tương ứng, được kiểm tra bằng giá trị đầy đủ trước khi làm tròn.

UA này chủ yếu kiểm tra việc giữ chất lượng car/bus khi thêm cơ chế mới, **không xác nhận được mức cải thiện xe máy**, và không phải bằng chứng hai thuật toán tương đương trên mọi dữ liệu.

## Vùng bỏ qua và bộ chấm

TrackEval **1.3.0**, HOTA trung bình các ngưỡng IoU 0,05–0,95; CLEAR/Identity IoU 0,5. Dùng adapter MOT class 1, `DO_PREPROC=False`; tên `pedestrian` trong output MOT chỉ là tên nội bộ của adapter, không có nghĩa đang chấm người.

Áp dụng cùng quy tắc đối xứng: loại GT/output nếu từ 50% diện tích trở lên nằm trong một vùng bỏ qua nguồn, **sau khi tracker đã xử lý detection đầy đủ**. Trên scope gộp:

| Chuỗi | GT bị loại do vùng bỏ qua | Output bị loại, vòng 3 / vòng 4 |
|---|---:|---:|
| MVI_20011 | 347 | 2.071 / 2.071 |
| MVI_20032 | 50 | 1.497 / 1.497 |

Số output bị loại lớn hơn GT bị loại vì detector còn tạo box trong các vùng không được chấm. Không thay vùng bỏ qua để đạt điểm cao và không sửa XML nguồn.

## Kiểm chứng và hạn chế

- Audit tái hiện **đúng TP/FP/FN và ID switches trong 12 tổ hợp chuỗi/scope/phiên bản**, không chỉ so sánh bảng tổng.
- Ba ID switches gộp đều thuộc ô tô ở MVI_20011: GT `10` tại frame lấy mẫu 21 (nguồn 101), GT `15` tại mẫu 22 (nguồn 106), GT `7` tại mẫu 25 (nguồn 121). Hai bản có cùng số sự kiện và vị trí đó.
- Hash checkpoint, cache, XML, ảnh và runtime được lưu. Các kết quả đợt 3 và XML gốc không bị ghi đè. Không sửa code tracker hoặc profile khi làm phép so sánh UA này.
- Hai chuỗi đã từng dùng đánh giá detector; đây là kiểm tra bổ sung với phiên bản tracker đóng băng, không tuyên bố là tập dữ liệu hoàn toàn chưa từng được xem trong dự án.
- Như audit detection trước đây, có xe thật thiếu GT phù hợp và hiệu ứng ranh giới vùng bỏ qua. ID nhất quán/cấu trúc XML hợp lệ không chứng minh nhãn đầy đủ cho mọi xe. Các điểm là theo bản XML cục bộ và quy ước đã nêu, **không phải benchmark UA-DETRAC chính thức**.
- Mẫu nhỏ: chỉ hai chuỗi, bus chỉ một xe; không có đánh giá xe máy hoặc toàn bộ ứng dụng.
- CPU/container 2 CPU, 3 GB RAM. Một lượt YOLO trung bình 347,95 ms/ảnh; tracker vòng 3 khoảng 38,60 ms/ảnh, vòng 4 khoảng 37,45 ms/ảnh, không gồm đọc ảnh/YOLO/thuộc tính/DB. Sai khác nhỏ giữa hai lượt không đủ kết luận bản nào nhanh hơn; chưa đo thông lượng cả hệ thống.
- Không khởi động lại dịch vụ hoặc tính lại dữ liệu DB trong thí nghiệm này.

## Kết quả và tái hiện

Thư mục kết quả: `backend/data/bytetrack-ua-v3-v4-20261231`.

- [Xem từng ảnh và chuyển giữa hai bản](../data/bytetrack-ua-v3-v4-20261231/review.html).
- [Metrics JSON](../data/bytetrack-ua-v3-v4-20261231/metrics.json), [CSV](../data/bytetrack-ua-v3-v4-20261231/metrics.csv).
- [Audit phép ghép và ID](../data/bytetrack-ua-v3-v4-20261231/identity-audit.json), [xác nhận audit](../data/bytetrack-ua-v3-v4-20261231/audit-verification.json).
- `protocol.json`: frame nguồn, GT car/bus dẫn xuất, vùng bỏ qua, hash và cấu hình trước inference.
- `runtime/v3`, `runtime/v4`: nguồn Python từng phiên bản đã giữ cố định.
- `raw-detections.jsonl`, `replay-v3.json`, `replay-v4.json`, `detector-provenance.json`: cache, ID nội bộ/công khai, log và timing.
- `trackeval/`: đầu vào MOT và bảng chi tiết từng scope; chỉ cộng hai chuỗi trong một scope.

Từ thư mục gốc dự án, có thể chấm và audit lại cache mà không chạy YOLO:

```powershell
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/compare_ua_tracking.py score --output backend/data/bytetrack-ua-v3-v4-20261231
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/audit_ua_tracking.py --output backend/data/bytetrack-ua-v3-v4-20261231 --raw tools/annotation/work/raw
```

Chạy từ đầu dùng thư mục kết quả mới: `compare_ua_tracking.py prepare`, sau đó `detect` và `compare-replays` trong image AI, gắn backend chỉ đọc vào `/app`, nguồn JPG/XML chỉ đọc vào `/raw` và thư mục kết quả vào `/reports`. Detector/trackers dùng đúng image và checkpoint đã có; không cần tải dữ liệu hoặc mô hình ngoài.
