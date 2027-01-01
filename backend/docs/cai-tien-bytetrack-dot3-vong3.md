# Vòng 3: lọc giả thuyết xe trùng khác lớp trước ByteTrack

Cập nhật: [vòng 4](cai-tien-bytetrack-dot3-vong4.md) đã cải thiện thêm xe máy/xe tải và được chọn làm bản phát triển hiện tại. Báo cáo này giữ nguyên số liệu vòng 3 để đối chiếu.

**Chọn vòng 3 làm mốc thử nghiệm hiện tại**: IDF1 **69,64%**, HOTA **53,19%**, **11 lần đổi ID** trên 20 ảnh mốc đã duyệt của `đợt 3.mp4`, đoạn `[60,80)` giây. So với vòng 2, điểm tổng tăng, bus được cải thiện rõ và ô tô giữ nguyên kết quả.

## Thay đổi và nguyên nhân

Đối chiếu detection thô cho thấy một xe bus nhiều lúc có hai box gần như trùng nhau: một box bus, một box truck. NMS theo từng lớp của YOLO giữ cả hai. ByteTrack tạo hai quỹ đạo nội bộ `6` và `7`, sau đó ghép box bus lần lượt vào hai quỹ đạo, làm ID thay đổi dù xe vẫn ở đó.

Thêm `trafficlens/ai/tracking_inputs.py` và gọi từ `SplittingTracker.update` trước ByteTrack:

- Chỉ xét cặp **khác lớp** thuộc car/bus/truck, **IoU ≥ 0,85**.
- Giữ box có confidence cao hơn; hòa confidence thì giữ box xuất hiện trước. Giữ nguyên thứ tự đầu vào còn lại, tọa độ, lớp và confidence của từng box được giữ.
- Không xử lý thêm NMS cùng lớp; không loại người, xe máy, xe đạp hoặc các box chỉ che khuất một phần nhau.
- Ghi log từng box bị loại, lớp/confidence của hai box và IoU; không cần nhãn GT trong quyết định lọc.

Đây là thay đổi tiền xử lý đầu vào tracker. Detection thô của YOLO vẫn được giữ nguyên trong cache; **đầu vào ByteTrack có thay đổi** do chủ động loại giả thuyết trùng. Không gán lại lớp theo GT và không thay vùng bỏ qua.

## Kết quả

| Phiên bản | IDF1 ↑ | HOTA ↑ | Đổi ID ↓ | TP / FP / FN |
|---|---:|---:|---:|---|
| Ban đầu, 1 FPS | 33,18% | 33,61% | 38 | 78 / 8 / 59 |
| Vòng 1: sửa guard, 1 FPS | 40,36% | 39,77% | 33 | 78 / 8 / 59 |
| Vòng 2: guard đã sửa, 5 FPS | 66,94% | 51,42% | 13 | 99 / 12 / 38 |
| **Vòng 3: thêm lọc box trùng, 5 FPS** | **69,64%** | **53,19%** | **11** | **99 / 11 / 38** |

So với vòng 2, IDF1 tăng **2,70 điểm phần trăm**, HOTA tăng **1,76 điểm phần trăm**; giữ nguyên 99 TP và 38 FN, giảm 1 FP và 2 ID switches. Ô tô và xe máy giữ nguyên toàn bộ các chỉ số chính dưới đây.

| Lớp | IDF1 vòng 2 | IDF1 vòng 3 | HOTA vòng 3 | Đổi ID vòng 2 → 3 |
|---|---:|---:|---:|---:|
| Ô tô | 90,32% | **90,32%** | 76,79% | **0 → 0** |
| Bus | 44,44% | **88,89%** | 73,52% | **4 → 0** |
| Xe máy | 64,41% | **64,41%** | 44,83% | **10 → 10** |
| Xe tải | 54,55% | **57,14%** | 46,28% | **1 → 1** |

Dòng gộp không ràng buộc cùng lớp xe; các dòng riêng chấm theo lớp. Không cộng số đổi ID của các lớp để tính dòng gộp. HOTA và IDF1 là hai phép đo khác nhau, không diễn giải IDF1 69,64% là 69,64% số xe được đếm đúng.

Audit bus `bus_001`: vẫn khớp 8/9 lượt box như trước, nhưng nay cả 8 lượt đều dùng **ID nội bộ 6, ID công khai 6**, không đổi ID. Ở ảnh mốc 7, box truck có confidence thấp hơn gần trùng box bus đã được loại trước khi nó tạo một track cạnh tranh.

## Kiểm chứng

- **112 test aifix qua**, gồm 9 ca mới về lọc trùng: không sửa input gốc, cặp khác nhóm, cùng lớp, xe che khuất một phần, confidence bằng nhau, thiếu metadata, đầu vào rỗng và lưu/khôi phục tracker.
- **4 test audit qua**. Audit vòng 3 khớp chính xác TP/FP/FN/ID switches của TrackEval.
- Vòng 2 và vòng 3 dùng **cùng cache thô 100 ảnh ở 5 FPS**, cùng trọng số YOLOv8n 960, cùng ngưỡng tracker và guard. Không chạy lại detector trong vòng 3.
- Chấm đúng **20 ảnh mốc, 137 box, 28 ID GT**. Nhãn, lớp, box, hash nhãn và vùng bỏ qua khớp các vòng trước.
- Bộ lọc trùng loại **14 giả thuyết trên 100 ảnh đầu vào**, trong đó **1 giả thuyết trên 20 ảnh mốc**. Đây là lọc trùng trước tracking, tách biệt với quy tắc vùng bỏ qua khi chấm.
- Khi chấm, loại **0 box GT và 1 box output trong vùng bỏ qua**, như vòng 2. Không thay bộ chấm TrackEval 1.3.0: HOTA trung bình IoU 0,05–0,95, Identity/CLEAR ở IoU 0,5.
- Thời gian tracker + guard + bộ lọc trung bình **8,60 ms/ảnh đầu vào** trong một lượt CPU, không gồm đọc ảnh, YOLO, thuộc tính hay dịch vụ. Chênh lệch nhỏ với 8,73 ms vòng 2 không đủ để kết luận nhanh hơn.

## Phạm vi chốt

Chốt vòng 3 làm mốc **phát triển trên đoạn đợt 3 này**, vì cải thiện mục tiêu đã đặt mà không làm giảm điểm ô tô và xe máy trên mẫu. Vẫn còn 10 lần đổi ID xe máy và một lần của xe tải theo các dòng riêng. Không coi kết quả này là đã đạt chất lượng trên mọi video.

Hai vòng 5 FPS đều dùng 80 ảnh trung gian không có GT để cung cấp lịch sử; điểm chỉ tính trên 20 ảnh mốc. Đây chưa phải số đo trên toàn bộ 100 ảnh hoặc 599 frame của đoạn nguồn. Đoạn video đã được xem để điều chỉnh code, nên cần một đoạn chưa dùng để sửa code cho đánh giá độc lập. Trong cảnh hai xe thật có box gần trùng khít, bộ lọc có thể loại nhầm; ngưỡng cao giảm rủi ro này nhưng chưa thay thế kiểm thử thêm dữ liệu.

Mã đã cập nhật và kiểm thử offline, **chưa khởi động lại dịch vụ đang chạy**. Profile `npm run dev:offline:accuracy` vẫn dùng 5 FPS; camera cũ trong DB giữ FPS riêng, cần camera mới để nhận FPS=5 từ profile. Phép đo cô lập bốn lớp xe, không gồm rider/other, CLIP/OCR/thuộc tính, lưu DB hay liên kết giữa các lượt chạy.

## Bằng chứng

- [Xem từng ảnh vòng 3](../data/detection-labeling/dot3-0060-0080/tracking-round3/review.html).
- [Số liệu vòng 3](../data/detection-labeling/dot3-0060-0080/tracking-round3/metrics.json) và [bảng so sánh hiện tại](../data/detection-labeling/dot3-0060-0080/tracking-comparison.json).
- Trong `tracking-round3`: `identity-audit.json`, `identity-switches.csv`, `frame-matches.csv`, `all-tracked-frames.json` chứa ID và log loại trùng. `source-snapshot` lưu đúng mã thực thi; `replay.json` chứa hash nguồn, cache, nhãn và cấu hình.
- [Báo cáo hai vòng trước](cai-tien-bytetrack-dot3-hai-vong.md) và kết quả baseline được giữ riêng.
