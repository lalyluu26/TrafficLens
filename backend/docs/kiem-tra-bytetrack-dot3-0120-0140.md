# Kiểm tra thêm ByteTrack trên đợt 3, đoạn 1:20–1:40

Cập nhật: người dùng đã rà soát, sửa box và xác nhận “nhãn ổn làm tiếp”. Đã chấm cấu hình vòng 3 giữ nguyên; xem [báo cáo kết quả](ket-qua-bytetrack-dot3-0120-0140.md). Phần bên dưới lưu quy trình chuẩn bị trước khi chấm.

Đã chuẩn bị đoạn `[80,100)` giây của `đợt 3.mp4` theo lựa chọn người dùng, tách khỏi đoạn `[60,80)` đã dùng để sửa code. **Chưa công bố điểm chất lượng**: nhãn mới đang chờ người dùng rà soát như quy trình trước.

## Bộ nhãn và giao diện

- 20 ảnh PNG gốc ở 1 FPS, có PTS/số frame nguồn trong manifest.
- Đã gán trực quan **126 box, 23 ID nháp**: 5 ID ô tô, 16 xe máy, 1 truck và 1 bus ở xa cần kiểm tra lại.
- Nháp được tạo trước khi chạy YOLO/ByteTrack trên đoạn này. Không dùng ID dự đoán làm GT.
- Người dùng đã chọn quy trình **trợ lý gán sẵn, người dùng rà soát**. Không tự đánh dấu ảnh đã duyệt và không tự chấp nhận toàn bộ nháp.
- Giao diện: **http://127.0.0.1:8769**. Mỗi ảnh có ghi chú cần chú ý; có ảnh đối chiếu và tô sáng cùng ID giữa các ảnh.

Trong `backend/data/detection-labeling/dot3-0080-0100`:

- `tracking-assistant-draft.json`: box và ID nháp ban đầu, giữ nguyên.
- `tracking-user.json`: tạo khi người dùng lưu chỉnh sửa/duyệt, tách khỏi nháp.
- `run-tracking-labeling.cmd`: khởi động lại giao diện nếu server đã tắt.
- `score-reviewed-tracking.cmd`: chỉ chấm được sau khi rà soát đủ 20 ảnh; từ chối khi thiếu nhãn đã duyệt.

Khi rà soát, kiểm tra cả xe bị thiếu, loại xe, box phần xe nhìn thấy, vùng bỏ qua đề xuất và ID liên tục. Truck gồm đầu kéo và container gắn cùng nhau. Xe máy sau mái che ở ảnh 3–8, xe bị cắt mép dưới và bus xa ở ảnh 14 đã có ghi chú riêng. Không bỏ các trường hợp khó chỉ vì dự đoán không khớp.

## Cách kiểm tra giữ cố định

`holdout-protocol.json` và `frozen-candidate/` lưu cấu hình/hash mã của vòng 3 trước khi dự đoán đoạn mới: ByteTrack + guard đã sửa + lọc trùng car/bus/truck IoU ≥ 0,85, YOLOv8n 960, đầu vào tracker confidence ≥ 0,25, 5 FPS.

- Trích **100 ảnh ở 5 FPS** theo PTS nguồn; xác nhận 20 ảnh mốc giống từng pixel với ảnh dùng gán nhãn.
- YOLO và tracker chạy trên đủ 100 ảnh; 80 ảnh trung gian chỉ cung cấp lịch sử nối ID.
- Lưu cache thô, ID nội bộ/công khai và log guard/lọc trùng ở `holdout-predictions-v3/`.
- Bước dự đoán không đọc file nhãn box/ID. Bước chấm chỉ chạy sau khi toàn bộ ảnh đã được người dùng duyệt.
- Sau duyệt, tạo nhãn detection/tracking cuối từ cùng bản người dùng rà soát; TrackEval chấm trên đúng 20 ảnh mốc, cùng quy tắc như bài trước. Kết quả sẽ ở `evaluation-v3/`.

Thêm dữ liệu **không phải điều kiện bắt buộc để sửa thuật toán**, và bước này không huấn luyện lại YOLO. Mục đích đoạn mới là kiểm tra sửa đổi có hoạt động ngoài chính 20 ảnh đã dùng để điều chỉnh hay không.

Đây là kiểm tra theo thời gian trên **cùng video/camera**, không phải một camera độc lập; một số xe có thể đi qua ranh giới hai đoạn. Nếu dùng tiếp đoạn này để chọn tham số thì phải ghi thành dữ liệu phát triển, không tiếp tục gọi nó là kiểm tra độc lập. Nhãn vẫn xuất phát từ nháp trợ lý và một lượt người dùng rà soát, chưa có hai người gán độc lập.

## Lệnh sau khi rà soát

Từ thư mục gốc dự án:

```powershell
backend/.venv/Scripts/python.exe -X utf8 backend/scripts/tracking_eval/evaluate_tracking_holdout.py score --data backend/data/detection-labeling/dot3-0080-0100
```

Script từ chối chạy khi `tracking-user.json` chưa có hoặc còn ảnh chưa duyệt. Sau khi chấm, audit đối chiếu TP/FP/FN và số lần đổi ID với TrackEval. File GT cuối không bị ghi đè nếu đã tồn tại với một phiên bản nhãn khác.
