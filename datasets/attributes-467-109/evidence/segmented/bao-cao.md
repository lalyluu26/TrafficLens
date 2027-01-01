# Kết quả nhận diện màu trên 109 mẫu kiểm thử

Mô hình nhận đúng màu của 71/107 xe có nhãn màu xác định, đạt 66,36%. Trong 98 xe có dự đoán màu, tỷ lệ đúng là 72,45%. Chỉ số chính tính cả 9 xe chưa ghép được quỹ đạo. Hai xe không có nhãn màu xác định được loại khỏi phép chấm màu xe.

| Phạm vi | Đúng / hợp lệ | Tỷ lệ đúng | Có dự đoán |
|---|---:|---:|---:|
| Màu xe toàn tập | 71/107 | 66,36% | 98/107 |
| Màu xe chấp nhận trắng và bạc thay nhau | 77/107 | 71,96% | 98/107 |
| Ô tô | 37/55 | 67,27% | 50/55 |
| Xe máy | 33/49 | 67,35% | 45/49 |
| Xe buýt | 0/2 | 0,00% | 2/2 |
| Xe tải | 1/1 | 100,00% | 1/1 |
| Màu áo | 30/54 | 55,56% | 48/54 |
| Màu mũ | 31/50 | 62,00% | 44/50 |

Màu áo và mũ chấm theo người. Trong bốn nhãn hợp lệ của người ngồi sau cho từng thuộc tính, màu áo đúng 2/4 và mũ đúng 1/4. Loại xe, hướng và số người dùng kết quả đã lưu, lần lượt đúng 98/109, 62/109 và 38/50. Phép chấm mũ chỉ áp dụng khi có nhãn màu mũ.

## Phương pháp

Giữ nguyên 467 mẫu huấn luyện từ 11 video và 109 mẫu kiểm thử từ bốn video khác. Các video kiểm thử gồm MVI_20051, MVI_63562, camera1_offline_1 và camera2_offline_1. Khi dự đoán, loại xe và số người do hệ thống xác định quyết định bộ phân loại được sử dụng. Khi lập bảng theo nhóm, dùng loại xe theo nhãn đã duyệt.

Mỗi quỹ đạo cung cấp tối đa 10 khung hình khác nhau. Có 5.026 lượt quan sát từ 3.435 khung hình trên cả hai tập. YOLOv8n-seg có sẵn trọng số, giữ cố định trong thử nghiệm, tách được vùng xe phù hợp ở 4.457 lượt. Khi thiếu vùng xe, dùng cửa sổ bên trong khung bao. Khi có thể, loại vùng người khỏi xe máy, tránh phần bánh và ưu tiên vùng ít cạnh trên ô tô. Vùng áo và mũ được ước lượng theo vị trí trong vùng người. Vị trí kính, sơn và vỏ mũ chỉ được ước lượng.

Sau khi cân bằng màu, trích đặc trưng về sắc độ, độ bão hòa, độ sáng tương đối và vùng phản sáng. Các cấu hình được kiểm tra bằng cách lần lượt giữ riêng một video train. Điểm chọn cấu hình gồm 80% độ chính xác và 20% F1 trung bình trên các lớp có từ ba nhãn. Thiếu dự đoán tính là sai. Khóa cấu hình trước khi chấm tập test.

Cả bốn bộ phân loại đều kết hợp đặc trưng cũ với đặc trưng từ các ảnh được ưu tiên theo kích thước, độ rõ và độ tin cậy. Số mẫu học được dùng lần lượt là 204 ô tô, 237 xe máy có nhãn màu, 285 vùng áo và 278 vùng mũ. Chỉ màu áo chọn cách phân loại hai bước, tách nhóm đen, xám, trắng, bạc trước khi chọn màu cụ thể trong nhóm. Các bộ còn lại dự đoán trực tiếp.

## Giới hạn

Toàn tập có 2/7 xe bạc và 0/3 xe xám được nhận đúng. Ba xe trắng bị đoán bạc và ba xe bạc bị đoán trắng. Việc chấp nhận hai màu này thay nhau cộng thêm sáu trường hợp đúng khi tính điểm, không làm thay đổi dự đoán. Mẫu xe buýt, xe tải và người ngồi sau còn ít. Các video kiểm thử đã dùng ở những lần đánh giá trước nên cần kiểm tra trên video mới trước khi kết luận về khả năng áp dụng cho camera khác.

Đã xác minh tách video, quỹ đạo, lựa chọn cấu hình, trọng số học lại và kết quả tính độc lập. Thử nghiệm chạy ngoại tuyến và chưa thay đổi dịch vụ đang chạy.

[Từng dự đoán](scores_by_label.csv) · [Lỗi màu và trường hợp thiếu dự đoán](errors.csv) · [Theo nhóm](color_groups.csv) · [Kiểm tra chéo](validation.csv) · [Xác minh](verification.json)

## Chạy lại

Từ thư mục gốc dự án, dùng thư mục đầu ra mới. Cần ảnh và nhãn gốc, các lượt chạy trước của dự án cùng trọng số backend/data/attribute-yolov8n-seg.pt. Thư mục kết quả có sẵn tệp segments.jsonl để xem lại các vùng đã tách.

```powershell
$out = "performance_logs/segmented-colors-467-test109-repeat"
.\tools\annotation\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/segment_tracks.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/segmented_features.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/fit_segmented.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_segmented.py $out
```
