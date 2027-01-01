# Kết quả kiểm tra ByteTrack vòng 3 trên đoạn 1:20–1:40

Cập nhật: sau phép kiểm tra này, đoạn 1:20–1:40 đã được dùng để phát triển [vòng 4](cai-tien-bytetrack-dot3-vong4.md). Bảng dưới giữ nguyên phép đo vòng 3; không thay bằng điểm mới rồi gọi đó là kiểm tra độc lập.

Đã chấm trên nhãn người dùng rà soát và xác nhận bằng tin nhắn **“nhãn ổn làm tiếp”**. Giữ nguyên cấu hình vòng 3 trước khi dự đoán đoạn mới: **IDF1 67,58%, HOTA 53,60%, 7 lần đổi ID**. Ô tô đạt **IDF1 92,75%, không đổi ID**. Chọn giữ vòng 3 làm bản hiện tại; chưa thay thuật toán theo lỗi của đoạn kiểm tra này.

## So sánh hai đoạn

| Phạm vi | 1:00–1:20, dùng phát triển | 1:20–1:40, kiểm tra tiếp |
|---|---:|---:|
| IDF1 gộp | 69,64% | **67,58%** |
| HOTA gộp | 53,19% | **53,60%** |
| Số lần đổi ID | 11 | **7** |
| Box GT / ID GT | 137 / 28 | **126 / 23** |
| Box output khớp / dư / GT không khớp (CLEAR) | 99 / 11 / 38 | **84 / 9 / 42** |

IDF1 đoạn mới thấp hơn 2,06 điểm phần trăm; HOTA cao hơn 0,42 điểm phần trăm. Hai đoạn có lượng xe, độ khó và support khác nhau, nên không suy ra 7 thay vì 11 lần đổi ID là một cải tiến thuật toán mới. Thuật toán không đổi. Mức điểm gần nhau bổ sung bằng chứng cải thiện không chỉ xuất hiện trên đúng 20 ảnh phát triển, nhưng chưa chứng minh khả năng tổng quát sang camera khác.

## Điểm từng lớp trên đoạn mới

| Lớp | IDF1 ↑ | HOTA ↑ | Đổi ID ↓ | GT box / ID | TP / FP / FN |
|---|---:|---:|---:|---:|---|
| Gộp bốn loại xe | **67,58%** | **53,60%** | **7** | 126 / 23 | 84 / 9 / 42 |
| Ô tô | **92,75%** | **78,01%** | **0** | 37 / 5 | 32 / 0 / 5 |
| Bus | **0%** | **0%** | 0 | **1 / 1** | 0 / 0 / 1 |
| Xe máy | **60,16%** | **40,23%** | **5** | 76 / 16 | 41 / 6 / 35 |
| Xe tải | **38,46%** | **40,99%** | **2** | 12 / 1 | 11 / 3 / 1 |

Bus chỉ được gán một box ở ảnh 14, phía sau hàng cây, và bị bỏ sót. Phải công bố số 0 cùng support này; không diễn giải 0 lần đổi ID là bus được theo dõi tốt. Không đủ chuỗi nhiều ảnh để đo khả năng giữ ID bus trên đoạn này.

Dòng gộp nối phương tiện không yêu cầu cùng lớp; các dòng từng lớp tính cả ảnh hưởng sai lớp. Số lần đổi ID các lớp cộng bằng dòng gộp là đặc điểm của lần chạy này, không phải quy tắc chung. IDF1 không phải tỷ lệ đếm đúng số xe.

## Nhãn đã chốt

- 20 ảnh PNG gốc, lấy 1 FPS từ `[80,100)` giây của `đợt 3.mp4`, không dùng camera1.
- Trợ lý gán nháp bằng quan sát ảnh gốc trước khi chạy detector/tracker đoạn mới. Người dùng rà soát trên giao diện và sửa **hai box xe máy ở ảnh 9** (`motorcycle_007`, `motorcycle_011`). Giữ nguyên các chỉnh sửa khi chốt.
- Khi người dùng xác nhận qua chat, file UI còn 0/20 cờ duyệt. Đã sao lưu `tracking-before-chat-approval.json`, ghi xác nhận trong `chat-approval.json`, rồi hoàn tất cờ duyệt theo đúng xác nhận đó. Không khai báo sai là đã bấm duyệt đủ trong UI.
- Không sửa box, lớp, ID hoặc vùng bỏ qua trong bước ghi nhận xác nhận; chỉ cập nhật trạng thái duyệt/nguồn nhãn. Nhãn cuối xuất phát từ `tracking-user.json` đã chỉnh, không lấy lại bản nháp gốc.
- Đây là nháp của trợ lý được một người dùng rà soát, chưa có hai lượt gán độc lập.

## Cấu hình và cách chấm

Đã giữ cố định hash năm module tracker và checkpoint từ vòng 3 trong `holdout-protocol.json` trước khi dự đoán. YOLOv8n `imgsz=960`, confidence cache thô 0,001, đầu vào tracker ≥0,25; ByteTrack + Buffered IoU + guard và lọc box trùng khác lớp IoU ≥0,85.

Tracker nhận **100 ảnh ở 5 FPS**; chỉ chấm 20 ảnh mốc đã duyệt. 20 ảnh mốc giống từng pixel với ảnh gốc dùng gán nhãn. 80 ảnh trung gian không có GT, chỉ cung cấp lịch sử. Dự đoán chạy mà không đọc box/ID nhãn; cache dự đoán và cấu hình không thay đổi sau khi nhãn được xác nhận.

TrackEval 1.3.0: HOTA trung bình các ngưỡng IoU 0,05–0,95; Identity/CLEAR ở IoU 0,5. Quy tắc vùng bỏ qua đối xứng được giữ nguyên. Lần này loại **0 GT và 0 output** do vùng bỏ qua; toàn bộ 126 box GT được tính. Không loại lớp khó, không xóa lỗi theo prediction.

## Đối chiếu lỗi còn lại

Audit tái hiện đúng CLEAR: **84 TP, 9 FP, 42 FN, 7 ID switches**. Precision tracking gộp 90,32%, recall 66,67%.

- Xe máy: năm lần đổi ID thuộc `motorcycle_002` (ảnh 4), `004` (ảnh 6), `009` (ảnh 10), `014` (ảnh 14), `015` (ảnh 16).
- Xe tải `truck_001`: 11/12 box khớp nhưng ID công khai có ba đoạn `10 → 20 → 40`, đổi tại ảnh 9 và 14. ID nội bộ đổi `9 → 14` ở lần đầu; lần sau nội bộ vẫn `14`, cho thấy còn cả lỗi liên kết và tách ID công khai.
- Bốn quỹ đạo không có output khớp trong ảnh mốc: `bus_001` (1 box), `motorcycle_001` (1 box), `motorcycle_010` (5 box), `motorcycle_011` (7 box).
- Với hai xe máy `010/011`, không có box YOLO cùng lớp đạt IoU 0,5 và confidence ≥0,25 tại các ảnh mốc của chúng. Một số ảnh có box khớp nhưng confidence khoảng 0,07–0,23; nhiều ảnh không có box khớp ngay cả ở cache confidence thấp. Vì vậy không quy toàn bộ lỗi mất xe cho bước nối ID. Tăng khả năng khôi phục bằng detection confidence thấp là giả thuyết cần thử riêng, không phải sửa đã kiểm chứng.

Sau khi xem lỗi, không tiếp tục chọn ngưỡng theo đoạn này trong lần kiểm tra hiện tại. Nếu dùng các quan sát ở đây để sửa code, đoạn này trở thành dữ liệu phát triển cho phiên bản tiếp theo và cần một đoạn kiểm tra mới.

## Kiểm chứng và giới hạn

- Hash cấu hình/module/checkpoint khớp bản vòng 3 đã giữ cố định; hash nhãn cuối khớp dữ liệu chấm. Cache dự đoán không bị ghi đè.
- Kiểm tra đủ 100 ảnh đầu vào, 20 ảnh mốc và các đường dẫn ảnh của trang đối chiếu.
- 3 test kiểm soát duyệt nhãn và 4 test audit qua. Việc chốt nhãn qua chat được lưu riêng, kèm bản trước khi chốt và checksum file đã được chấp nhận.
- Cùng video/camera với đoạn phát triển, chỉ khác khoảng thời gian; xe có thể xuất hiện hai bên ranh giới. Đây là kiểm tra theo thời gian, không phải đánh giá độc lập trên camera khác hoặc kết quả toàn bộ dataset.
- Số điểm chỉ tính trên 20 ảnh mốc, không phải toàn bộ 100 ảnh hoặc mọi frame video.
- Đo CPU một lượt: YOLO trung bình **313,87 ms/ảnh**, tracker + guard + lọc trùng **7,88 ms/ảnh**. Không gồm đọc ảnh, thuộc tính, DB hay truyền dữ liệu; 5 FPS là tần suất lấy ảnh nguồn, không bảo đảm 5 FPS thời gian thực trên CPU.
- Chưa khởi động lại dịch vụ đang chạy. Phép kiểm tra cô lập bốn lớp xe, không gồm toàn bộ tiền xử lý rider/other, thuộc tính hay liên kết giữa các lượt chạy.

## Xem kết quả

- [Đối chiếu từng ảnh](../data/detection-labeling/dot3-0080-0100/evaluation-v3/review.html).
- [Số liệu JSON](../data/detection-labeling/dot3-0080-0100/evaluation-v3/metrics.json), [các lần đổi ID](../data/detection-labeling/dot3-0080-0100/evaluation-v3/identity-switches.csv).
- [Audit theo quỹ đạo](../data/detection-labeling/dot3-0080-0100/evaluation-v3/identity-audit.json), [đối chiếu detector của các quỹ đạo bị bỏ sót](../data/detection-labeling/dot3-0080-0100/evaluation-v3/missed-identity-detector-audit.json).
- [Ghi nhận duyệt qua chat](../data/detection-labeling/dot3-0080-0100/chat-approval.json), [bản GT tracking cuối](../data/detection-labeling/dot3-0080-0100/final-tracking-annotations.json).
