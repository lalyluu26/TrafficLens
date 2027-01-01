# Chạy lại thử nghiệm thuộc tính với nhãn B

Chạy từ thư mục gốc TrafficLens trên Windows. Tên thư mục đầu ra phải mới ở bước trích ảnh. Môi trường của công cụ gán nhãn có Ultralytics và trọng số YOLOv8n ở backend/data/validation-yolov8n.pt. Môi trường backend có các thư viện để chấm và kiểm tra kết quả.

```powershell
$resultFolder = "performance_logs/reviewed-attributes-repeat"
.\tools\annotation\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/train_reviewed.py $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/reviewed_features.py $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/fit_reviewed.py $resultFolder
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_reviewed.py $resultFolder
```

Hai bước đầu đọc các lô trong performance_logs/new-training-clips và performance_logs/new-video-e891d3ba, ảnh gốc trong tools/annotation/data/images và kết quả đã khóa ở performance_logs/attributes-final-20270101. Bước học chỉ dùng train.json để chọn tham số. Bước cuối dùng mã chấm trong dự án, tệp tham chiếu XML đã chuyển thành reference-batch.json và nhãn đã phân xử của lô kiểm thử.

Để kiểm tra lại từ đặc trưng và trọng số đã lưu, chạy riêng check_reviewed.py với đường dẫn performance_logs/reviewed-attributes-283 trong dự án. Thư mục model chứa bốn bộ trọng số định dạng NumPy và cấu hình học. Gói ZIP kèm báo cáo chứa đặc trưng và mã thử nghiệm. Tệp video, ảnh gốc, môi trường Python và bộ tham chiếu cũ nằm trong dự án.
