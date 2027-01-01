# Chạy sửa vùng người và học lại thuộc tính

Chạy từ thư mục gốc dự án. Thư mục đầu ra phải mới ở bước tìm vùng người.

```powershell
$resultFolder = "performance_logs/reviewed-attributes-v2-repeat"
.\tools\annotation\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/refine_rider_regions.py performance_logs/reviewed-attributes-283 $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/refined_features.py $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/fit_refined.py $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_refined.py $resultFolder
```

Trọng số xác định đầu và vai ở backend/data/attribute-yolov8n-pose.pt, lấy từ Ultralytics assets phiên bản v8.3.0. Mã SHA-256 của trọng số và cấu hình chạy nằm trong region_settings.json. Vùng người được đọc từ ảnh gốc của các lô đã chuẩn bị. Đặc trưng của lần trước được dùng như một phương án lựa chọn trong kiểm tra chéo theo video. Không cần scikit-learn. Rừng cây và hồi quy ridge dùng NumPy.

Để kiểm tra lại trọng số và điểm đã lưu, chạy riêng check_refined.py với đường dẫn performance_logs/reviewed-attributes-v2. Mã này kiểm tra vùng trùng, người thuộc xe khác, trường hợp hai người thật, khả năng nạp lại rừng cây, tái tạo dự đoán, phép ghép thời gian–IoU và công thức chấm bằng mã đánh giá sẵn có.

Tập kiểm thử đã được sử dụng trong các lượt đánh giá trước. Toàn bộ cấu hình ở model/training.json được chọn bằng ba video học và khóa trong frozen.json trước khi chấm lại. Các số liệu không phải phép đo trực tiếp dịch vụ đang chạy.
