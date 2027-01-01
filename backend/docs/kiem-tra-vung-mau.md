# Kiểm tra vùng đo màu xe trong TrafficLens

Chạy `npm run dev:offline:accuracy` để dùng YOLOv8n ở cỡ 960, lấy 5 khung/giây và đưa các phát hiện từ 0,10 vào bước lọc trước ByteTrack. Phát hiện dưới 0,25 chỉ được khôi phục khi phù hợp với chuyển động của xe hai bánh đã có. Với chế độ chỉ chạy offline, camera đồng bộ FPS với cấu hình lúc bắt đầu công việc mới. Thay cấu hình không sửa kết quả cũ.

## Cách xem

1. Chờ video xử lý xong. Chọn đúng camera, bỏ chọn **Gộp các khung hình gần nhau** và thử tìm **xe máy** trước để thấy cả những xe chưa xác định màu.
2. Mở **Xem video**. Trong mục **Vùng đo màu xe** dưới trình phát, bấm từng mốc thời gian để dừng và tua video tới mẫu đó. Ảnh đại diện được chọn riêng, có thể khác ảnh đo màu.
3. Đối chiếu khung xe, vùng đo và các vật bị che. Nếu hai mốc cho thấy hai xe khác nhau trong cùng một kết quả, hãy kiểm tra bước theo dõi trước khi kết luận về bộ nhận diện màu.

## Dữ liệu hiển thị

- Mô hình 467 lưu ảnh đã cân màu 48 × 48 và hai vùng dùng tính đặc trưng. Nền ô vuông biểu thị điểm ảnh bị loại khỏi từng vùng. Nhánh toàn khung còn xem hai phần riêng, từ hàng 2 đến 29 và cột 4 đến 43, từ hàng 19 đến 41 và cột 5 đến 42, đánh số từ 0. Giao diện cho biết mỗi mẫu đóng góp vào nhánh nào. Vùng ưu tiên có thể giống vùng chính nếu quá ít điểm ảnh. Không thể suy ra mức ảnh hưởng của từng điểm ảnh chỉ từ vùng đo.
- Khi dùng CLIP hoặc HSV, giao diện hiển thị bản thu nhỏ của ảnh cắt, ảnh sau GrabCut nếu có và phiếu màu của từng mẫu. Mẫu bị loại không có phiếu. Màu cuối được tổng hợp qua nhiều khung.
- Endpoint `GET /api/media/tracks/{track_id}/color-views` chỉ tải các ảnh khi mở chi tiết. Dữ liệu cũ có thể trả về danh sách rỗng. Chức năng xử lý lại thay thế chỉ mục cũ của video, vì vậy hãy lưu lại những kết quả cần giữ trước khi chạy lại.
- Tìm bằng ảnh chỉ xếp hạng những đối tượng cùng loại đã nhận diện từ ảnh truy vấn. Khi loại xe sai, thử ảnh cận cảnh có một đối tượng nổi bật. Lịch sử chỉ giữ tên ảnh đã tải lên.
