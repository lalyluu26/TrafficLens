# Cải tiến ByteTrack: hai vòng thay đổi và kiểm thử

Cập nhật: [vòng 3 lọc box trùng khác lớp](cai-tien-bytetrack-dot3-vong3.md) đã cải thiện lỗi bus và được chọn làm mốc hiện tại. Số liệu dưới đây giữ nguyên lịch sử hai vòng đầu.

Đã thực hiện hai vòng thử nghiệm trên `đợt 3.mp4`, đoạn **1:00–1:20**. Chọn cấu hình vòng 2 cho mục tiêu cải thiện tracking gộp và ô tô: **IDF1 66,94%, HOTA 51,42%, 13 lần đổi ID** trên 20 ảnh chấm. Cấu hình này cải thiện điểm tổng nhưng còn giảm điểm bus; không coi là đã giải quyết mọi lớp xe.

## So sánh với mốc ban đầu

| Phiên bản | Ảnh tracker nhận | Ảnh được chấm | IDF1 ↑ | HOTA ↑ | Đổi ID ↓ | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| Ban đầu, 1 FPS | 20 | 20 | 33,18% | 33,61% | 38 | 78 / 8 / 59 |
| Vòng 1: sửa guard, 1 FPS | 20 | 20 | 40,36% | 39,77% | 33 | 78 / 8 / 59 |
| Vòng 2: guard đã sửa, 5 FPS | 100 | 20 | **66,94%** | **51,42%** | **13** | **99 / 12 / 38** |

So với ban đầu, vòng 2 tăng IDF1 **33,75 điểm phần trăm**, HOTA **17,82 điểm phần trăm**, giảm **25 lần đổi ID**, giảm **21 box GT bị bỏ lỡ**, đồng thời tăng **4 box dự đoán dư**. Precision tracking gộp giảm từ 90,70% xuống 89,19%; recall tăng từ 56,93% lên 72,26%.

### Vòng 1 — giảm tách ID khi chuyển động vẫn liên tục

Sửa `trafficlens/ai/tracking_guard.py`. Trước đây crop thay đổi vừa phải, cộng với box mất giao nhau do xe di chuyển một giây, có thể gây tách ID mặc dù lịch sử vận tốc vẫn khớp. Guard nay giữ ID nếu có bằng chứng chuyển động liên tục, thay đổi kích thước có giới hạn và màu hoặc cấu trúc ảnh còn phù hợp.

Vẫn tách khi có bằng chứng mạnh về thay đổi ngoại hình, đổi nhóm loại xe, xe đã ra khỏi ảnh hoặc chuyển động bất thường. Thay đổi không dùng tên video, số ảnh, tọa độ riêng của dataset hay ID nhãn chuẩn.

Các trường hợp bus, `car_001` và xe tải tách sai trong baseline đã được cải thiện. Dòng bus và truck ở vòng 1 đều có 0 lần đổi ID; xe máy vẫn còn 30 lần. Box đầu vào và số box output không thay đổi, nên mức tăng điểm ở vòng này đến từ cách giữ ID.

### Vòng 2 — tăng thông tin nối ID lên 5 FPS

Giữ nguyên sửa đổi vòng 1 và các ngưỡng confidence/IoU/guard. Lấy **100 ảnh nguồn** ở 5 FPS trong cùng khoảng `[60,80)`, theo PTS gốc. Trong đó:

- **20 ảnh mốc** là ảnh đã duyệt: kiểm tra giống từng pixel và tái sử dụng nguyên cache detection đã có.
- **80 ảnh trung gian** chỉ cung cấp thông tin theo dõi; chạy cùng YOLOv8n, `imgsz=960`. Không gán nhãn tự động cho chúng và không tính chúng vào TP/FP/FN/ID switches.
- Tracker nhận đủ 100 ảnh; bộ chấm vẫn chỉ nhận kết quả tại 20 ảnh mốc, cùng 137 box của 28 ID GT.

Vì đầu vào có thêm 80 ảnh, đây là so sánh **hai chế độ vận hành 1 FPS và 5 FPS trên cùng ảnh chấm**; không phải so sánh hai thuật toán trên cùng toàn bộ đầu vào. Điểm này không đại diện cho cả 100 ảnh hoặc mọi frame video. Muốn công bố điểm tracking dày 5 FPS cần gán nhãn thêm các ảnh trung gian.

## Điểm từng lớp: công bố cả phần bị giảm

| Lớp | IDF1 ban đầu | IDF1 vòng 1 | IDF1 vòng 2 | HOTA vòng 2 | Đổi ID vòng 2 |
|---|---:|---:|---:|---:|---:|
| Ô tô | 42,86% | 64,29% | **90,32%** | 76,79% | **0** |
| Bus | 77,78% | **88,89%** | **44,44%** | 52,25% | 4 |
| Xe máy | 24,05% | 24,05% | **64,41%** | 44,83% | 10 |
| Xe tải | 31,58% | **73,68%** | 54,55% | 44,67% | 1 |

Vòng 2 không tốt hơn vòng 1 ở bus và xe tải. Ví dụ bus GT được ghép với hai ID công khai `6` và `11` theo audit gộp; còn có sự lẫn lớp. Dòng bus riêng dùng phép ghép theo lớp nên có 4 lần đổi ID, khác 2 lần của chính quỹ đạo bus trong audit gộp. Không cộng ID switches các lớp để thay cho dòng tổng.

`car_002`, trước đây đổi ID cả bốn ảnh cuối, nay giữ ID công khai `67` và ID ByteTrack nội bộ `34` trên cả ảnh 17–20. Đây là cải thiện có thể xem trực tiếp, không chỉ là thay đổi số tổng.

## Kiểm chứng và giới hạn

- **103 test aifix qua**, gồm 11 test guard với ba tình huống hồi quy mới: chuyển động liên tục sau thay đổi crop, ngoại hình khác hẳn và nhảy vị trí bất thường.
- **4 test audit qua**; audit tái hiện đúng TP/FP/FN/ID switches của TrackEval ở cả hai vòng.
- Hash nhãn detection/tracking không đổi. Cả ba kết quả dùng 137 box và 28 ID GT, cùng lớp xe và vùng bỏ qua; mỗi lần loại 0 box GT và 1 box output nằm trong vùng bỏ qua.
- Hash cache YOLO tại ảnh mốc giữ nguyên. Không thay trọng số, không loại lớp khó và không dùng GT để điều khiển tracker.
- Hai vòng replay đều chạy trong image AI, giới hạn 2 CPU/3 GB RAM. Mã nguồn thực thi được lưu riêng tại `source-snapshot` trong thư mục mỗi vòng.
- TrackEval 1.3.0, cùng bộ chấm baseline: HOTA trung bình IoU 0,05–0,95; Identity/CLEAR ở IoU 0,5. Dòng gộp là tracking bốn loại xe không ràng buộc cùng lớp; dòng từng lớp tính cả ảnh hưởng sai lớp.

Đây là **kết quả phát triển sau khi đã xem lỗi của chính đoạn video**, không còn là phép kiểm tra độc lập. Cần thêm đoạn chưa dùng để sửa code trước khi kết luận khả năng tổng quát. Nhãn ban đầu do trợ lý gán trực quan và người dùng duyệt, chưa có lượt kiểm tra độc lập thứ hai.

## Chi phí và áp dụng vào ứng dụng

Vòng 2: tracker + guard trung bình **8,73 ms/ảnh đầu vào**. YOLO trên 80 ảnh trung gian trung bình **311,15 ms/ảnh**. Các thời gian không gồm thuộc tính, lưu DB hay truyền dữ liệu; 5 FPS là tần suất lấy ảnh nguồn, **không phải bảo đảm xử lý thời gian thực ở 5 FPS**. Trên CPU hiện tại, xử lý offline sẽ tốn thời gian hơn chế độ 1 FPS.

Đã thêm `docker-compose.tracking-accuracy.yml`, đặt API và AI cùng `TL_SAMPLE_FPS=5`, cùng lệnh:

```powershell
npm run dev:offline:accuracy
```

Đã kiểm tra cấu hình Compose hợp nhất ra API=5 và AI=5; cú pháp script khởi động hợp lệ. Chưa khởi động lại dịch vụ đang chạy trong bước thử nghiệm này. Lệnh trên áp dụng profile khi khởi động Offline và dùng mã guard đã sửa.

**Camera đã lưu trong database giữ trường `fps` riêng.** Để dùng profile này đầy đủ, tạo camera mới sau khi khởi động profile (camera mới nhận FPS=5). Profile không tự sửa FPS camera cũ hoặc tính lại kết quả đã lưu. Cấu hình triển khai cần được kiểm tra cùng camera thực tế trước khi coi số đo replay là số đo toàn ứng dụng. Bài thử này chỉ dùng bốn lớp xe, không chạy tiền xử lý rider/other, thuộc tính hay liên kết giữa các lượt xử lý.

## Xem bằng chứng và tái hiện

- [Vòng 1: xem từng ảnh](../data/detection-labeling/dot3-0060-0080/tracking-round1/review.html), [số liệu](../data/detection-labeling/dot3-0060-0080/tracking-round1/metrics.json).
- [Vòng 2: xem từng ảnh](../data/detection-labeling/dot3-0060-0080/tracking-round2/review.html), [số liệu](../data/detection-labeling/dot3-0060-0080/tracking-round2/metrics.json).
- [Bảng so sánh JSON](../data/detection-labeling/dot3-0060-0080/tracking-comparison.json).
- [Báo cáo baseline](danh-gia-bytetrack-dot3.md) được giữ riêng. Không ghi đè kết quả cũ.

Các script: `scripts/tracking_eval/experiment_manual_tracking.py` chuẩn bị ảnh trung gian, cache detector và replay theo FPS; `evaluate_manual_tracking.py score` và `audit_manual_tracking.py` chấm/audit cùng cách baseline. Bắt đầu mỗi replay bằng thư mục kết quả mới. `prepare-context` dùng video nguồn gốc và PyAV; replay dùng cache và không cần chạy YOLO lại.

Ví dụ chấm lại kết quả vòng 2 từ thư mục gốc dự án:

```powershell
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/evaluate_manual_tracking.py score --data backend/data/detection-labeling/dot3-0060-0080 --output backend/data/detection-labeling/dot3-0060-0080/tracking-round2
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/audit_manual_tracking.py --output backend/data/detection-labeling/dot3-0060-0080/tracking-round2
```
