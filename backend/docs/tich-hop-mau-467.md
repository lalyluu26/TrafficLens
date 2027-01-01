# Nhận diện màu trong TrafficLens

Phiên bản `segmented-467-shirt-fusion-v1` được bật mặc định ở dịch vụ AI. Trọng số, cấu hình và mã trích đặc trưng nằm trong `backend/trafficlens/ai/track_colors`. Dịch vụ đọc trực tiếp thư mục này, không cần thư mục báo cáo hay cơ sở dữ liệu gán nhãn. Dockerfile.ai sao chép thư mục cùng mã ứng dụng. Cấu hình Docker ngoại tuyến gắn thư mục mã nguồn vào container.

## Dữ liệu được áp dụng

- Các video được xử lý từ khi dịch vụ nạp phiên bản mới sẽ nhận màu theo quỹ đạo. Dữ liệu đã lập chỉ mục giữ nguyên cho đến khi được xử lý lại.
- Bộ màu sơn dùng hai bộ phân loại riêng cho ô tô và xe máy. Trắng và bạc là hai nhãn riêng trong tìm kiếm. Xe buýt, xe tải, xe đạp và loại khác tiếp tục dùng cách xử lý đã có.
- Với người đi xe máy, hệ thống ghép vùng người theo hình học, yêu cầu ít nhất hai quan sát và kết hợp màu áo từ vùng người với vùng thân xác định theo vai và hông. Chỉ gán màu mũ khi bước xác định tình trạng đội mũ đã trả về `helmet`. Các bộ màu không thay đổi số người, vai trò hoặc tình trạng đội mũ.
- Mỗi quỹ đạo lấy tối đa mười lượt quan sát cho mỗi loại xe. Do xử lý tuần tự, mô hình lấy mẫu theo số lần nhìn thấy xe. Nếu không đủ vùng ảnh hoặc điểm màu sơn thấp hơn ngưỡng hiện tại, hệ thống giữ cách xử lý CLIP và HSV. Điểm màu là điểm mô hình, chưa được hiệu chuẩn thành xác suất đúng.
- Khi tìm bằng ảnh, hệ thống có thể dùng bộ màu xe trên một ảnh nếu phát hiện được xe và đủ độ tin cậy. Dữ liệu quỹ đạo dùng chung cho tìm kiếm văn bản, lọc thuộc tính và hiển thị kết quả.

## Kiểm tra và vận hành

Đọc `GET /health` của dịch vụ AI. Trường `trained_colors` cho biết phiên bản đang hoạt động. Trường `color_error` cho biết lỗi nếu quá trình nạp hoặc trích đặc trưng thất bại. Để tắt, đặt `TL_TRAINED_COLORS=false` và tạo lại riêng dịch vụ AI bằng cùng cấu hình Compose, khi không có video đang xử lý. Tránh thay đổi phiên bản giữa lượt xử lý.

Các lệnh kiểm tra sau chạy từ thư mục gốc. Lệnh thứ hai cần lưu trữ các lượt đánh giá cũ, chỉ đối chiếu kết quả bộ phân loại trên cùng đặc trưng. Lệnh cuối gửi khung hình tới dịch vụ AI cục bộ, tổng hợp trong bộ nhớ và giải phóng phiên thử. Lệnh này không lập chỉ mục video.

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 -m pytest backend/tests/test_trained_colors.py -q
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_runtime_colors.py
$port = (docker port trafficlens-ai-1 8100 | Select-Object -First 1).Split(':')[-1]
$images = Get-ChildItem performance_logs/new-training-clips/scan/images/clip_b586d1b4/*.jpg | Sort-Object Name | Select-Object -First 6 -ExpandProperty FullName
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_color_service.py $port $images
```

Kết quả kiểm tra lúc tích hợp gồm 205 dự đoán trùng khớp khi dùng cùng đặc trưng ngoại tuyến. Ba đoạn thử qua API có 16 khung hình. Sau khi tổng hợp, có 16 quỹ đạo sử dụng màu sơn mới và 3 quỹ đạo sử dụng màu áo mới. Không có quỹ đạo nào trả màu mũ từ bộ mới trong ba đoạn này. Việc nạp bộ màu mũ và điều kiện lưu, lọc màu mũ được kiểm tra riêng. Chưa đo lại độ chính xác trên toàn bộ luồng vận hành. Chi phí xử lý trên CPU tăng do chạy thêm phân đoạn và ước lượng tư thế.
