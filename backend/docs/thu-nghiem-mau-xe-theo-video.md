# Thử nghiệm nhận diện màu thân xe theo video

Trên 205 mẫu có nhãn màu thuộc 8 video, phương án thử nghiệm nhận đúng 104 mẫu (50,73%). Cùng tập đó, hệ thống hiện tại nhận đúng 68 mẫu (33,17%). Cả hai cách đều yêu cầu đúng từng màu, kể cả trắng và bạc. Điểm này chỉ áp dụng cho phép thử ngoại tuyến trên 8 video.

## Cách thực hiện

Dùng quỹ đạo đã có từ bản 5 FPS. Với mỗi xe, chia chuỗi quan sát thành tối đa năm đoạn và lấy khung có diện tích xe lớn nhất trong từng đoạn. Đo độ sáng, sắc độ và độ bão hòa ở các vùng khác nhau trong khung bao dự đoán, rồi lấy trung vị qua các ảnh. Kết hợp các đặc trưng này với vector CLIP đã lưu để học một bộ phân loại tuyến tính có điều chuẩn (ridge).

Bốn video phát triển gồm MVI_20011, MVI_39821, MVI_40711 và camera1_offline_1. Khi luân phiên học trên ba video và chấm trên video còn lại, số mẫu đúng tăng từ 30 lên 36 trên 115 mẫu. Riêng camera1_offline_1 giảm từ 10 xuống 4 trên 29 mẫu. Khi chỉ dùng bộ mới để bổ sung màu còn trống, có 6/30 màu bổ sung đúng.

Từ phép thử đó, chọn dùng bộ mới cho xe hệ thống dự đoán là ô tô, xe buýt hoặc xe tải. Các loại khác giữ dự đoán hiện tại. Học một lần với 111 mẫu ghép được từ bốn video phát triển. Dùng đúng quy tắc đó trên tám video còn lại, trong đó 172/205 mẫu được bộ mới xử lý. Không dùng nhãn thật để chọn nhánh. Mẫu thiếu dự đoán tiếp tục nằm trong mẫu số. Không cộng điểm của bốn video phát triển vào điểm kiểm tra.

## Kết quả trên tám video ngoài tập học

| Video | Nhãn màu | Đúng hiện tại | Đúng thử nghiệm |
|---|---:|---:|---:|
| MVI_20012 | 29 | 11 | 14 |
| MVI_20032 | 9 | 1 | 5 |
| MVI_20051 | 28 | 8 | 19 |
| MVI_40131 | 30 | 12 | 17 |
| MVI_40204 | 30 | 12 | 17 |
| MVI_40902 | 29 | 10 | 16 |
| MVI_63562 | 30 | 13 | 15 |
| camera2_offline_1 | 20 | 1 | 1 |
| Tổng | 205 | 68 | 104 |

Số mẫu có màu dự đoán tăng từ 152 lên 182. Trong số đó, tỷ lệ đúng tăng từ 44,74% lên 57,14%. Có 51 trường hợp được sửa đúng và 15 trường hợp đang đúng bị đổi sai. Trung bình tỷ lệ nhận đúng của từng lớp màu tăng từ 26,11% lên 35,68%.

Màu đen tăng từ 13 lên 29 mẫu đúng trên 67 mẫu, trắng từ 36 lên 43 trên 56 mẫu và “khác” từ 0 lên 14 trên 20 mẫu. Có 27 dự đoán “khác” và 13 trong số đó sai. Màu xám giảm từ 7 xuống 4 trên 11 mẫu. Cả hai cách đều sai 13 xe bạc. Phương án thử nghiệm gán 12 xe bạc thành trắng, một xe thành đen. Có 6 xe được gán bạc nhưng đều sai.

## Phạm vi áp dụng

Đây là thử nghiệm khả thi trên dữ liệu đã từng được phân tích. Tám video không tham gia huấn luyện bộ phân loại mới, nhưng đã được dùng trong đánh giá các phiên bản trước. Dữ liệu ít ở một số màu. Bộ phân loại luôn chọn một màu khi đủ đặc trưng. Cần hiệu chỉnh khả năng từ chối dự đoán yếu và thử thêm trên camera mới. Khi tích hợp cần lưu đặc trưng theo thời gian vì phép thử có thể đọc lại toàn bộ ảnh gốc. Chưa đo ảnh hưởng lên tìm kiếm hay tốc độ xử lý trực tiếp.

Mã thử nghiệm nằm trong [probe_vehicle_color.py](../scripts/attribute_eval/probe_vehicle_color.py). Hai lệnh sau chạy từ thư mục gốc và cần thư mục đầu ra mới cho từng lượt.

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/probe_vehicle_color.py --dev performance_logs/attributes-dev-20270101-r2 --full performance_logs/attributes-final-20270101 --images tools/annotation/data/images --out performance_logs/color-probe-repeat
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/probe_vehicle_color.py --dev performance_logs/attributes-dev-20270101-r2 --full performance_logs/attributes-final-20270101 --images tools/annotation/data/images --out performance_logs/color-probe-repeat-remaining --remaining
```

[Chi tiết bốn video phát triển](../../performance_logs/color-probe-20270101/samples.csv) · [Chi tiết tám video kiểm tra](../../performance_logs/color-probe-20270101-remaining/samples.csv) · [Tổng hợp từng màu](../../performance_logs/color-probe-20270101-remaining/summary.json)
