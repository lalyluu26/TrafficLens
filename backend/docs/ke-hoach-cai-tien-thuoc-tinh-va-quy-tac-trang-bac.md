# Kế hoạch cải tiến thuộc tính và phép tính trắng–bạc

Nhãn đã duyệt được dùng làm chuẩn. Bộ dữ liệu gồm 326 mẫu giữ lại, trong đó 320 mẫu có nhãn màu hợp lệ. Phép tính dưới đây dùng dự đoán đã kiểm tra của một cấu hình YOLOv8n 960, ByteTrack vòng 4 và 5 FPS.

Quy tắc nới lỏng chỉ chấp nhận trắng và bạc thay thế nhau theo cả hai chiều. Xám và các màu khác vẫn phải đúng màu riêng. Nhãn thiếu, dự đoán không rõ và mẫu chưa ghép đều không được tính đúng.

| Chỉ số màu xe | Phân biệt từng màu | Chấp nhận trắng ↔ bạc |
|---|---:|---:|
| Nhãn hợp lệ | 320 | 320 |
| Đúng | 100 | 117 |
| Có màu dự đoán nhưng sai | 133 | 116 |
| Thiếu dự đoán màu | 87 | 87 |
| Tỷ lệ đúng trên nhãn hợp lệ | 31,25% | 36,56% |
| Tỷ lệ có dự đoán | 72,81% | 72,81% |
| Tỷ lệ đúng trong 233 mẫu có dự đoán | 42,92% | 50,21% |

Trong 87 mẫu thiếu màu, 14 mẫu chưa ghép được và 73 mẫu đã ghép nhưng không có màu xác định. Việc gộp màu không thay đổi hai nhóm này.

| Nhãn thật | Số mẫu | Đúng khi phân biệt riêng | Đúng khi nới lỏng |
|---|---:|---:|---:|
| Trắng | 82 | 47 | 47 |
| Bạc | 30 | 0 | 17 |
| Toàn bộ màu còn lại | 208 | 53 | 53 |

Có 17 xe bạc được dự đoán thành trắng và không có trường hợp theo chiều ngược lại. Điểm tăng đúng 17/320 × 100 = 5,3125 điểm phần trăm. Trong riêng nhóm 112 xe trắng hoặc bạc, tỷ lệ đúng đổi từ 47/112 = 41,96% thành 64/112 = 57,14%.

Đây là phép tính lại tiêu chí màu trên cùng dự đoán. Điểm tìm kiếm chưa được tính lại. Nếu mở rộng truy vấn “trắng” để tìm cả “bạc”, danh sách xe phù hợp và thứ tự kết quả đều cần được chấm lại.

Nếu dùng 50% làm mốc kế hoạch, cần đạt 160/320 mẫu đúng. Từ kết quả hiện tại, còn cần thêm 60 mẫu đúng theo tiêu chí màu riêng hoặc 43 mẫu đúng theo tiêu chí gộp. Các số này thể hiện khoảng cách đến mốc kế hoạch, chưa dự báo mức tăng sau sửa code.

1. **Thu thập bằng chứng để phân loại nguyên nhân lỗi.** Với mỗi xe, lưu vùng thân xe sau tách nền, các màu có điểm cao nhất, độ tin cậy và lý do bỏ dự đoán. Xuất ảnh có quỹ đạo cho các lỗi hướng. Ưu tiên 30 mẫu bạc, các lỗi đen–xám, 73 mẫu đã ghép nhưng thiếu màu và 68 lỗi lên/xuống thành trái/phải. Kết quả cần có là danh sách mẫu cho từng nguyên nhân và ảnh kiểm tra tương ứng.

2. **Cải thiện màu trong phần ảnh thân xe.** Mã hiện đã có GrabCut và bỏ phiếu nhiều khung hình. Kiểm tra vùng GrabCut còn giữ kính, lốp, phản chiếu hoặc nền được tô xám hay không. Giữ mặt nạ vùng xe để thống kê màu chỉ trên pixel hợp lệ. Tách việc chọn ảnh rõ với việc chọn ảnh có thân xe nhìn rõ, vì chất lượng ảnh toàn xe chưa phản ánh đầy đủ chất lượng nhận diện màu.

   Với nhóm màu trung tính, dùng đặc trưng độ sáng, độ bão hòa và mức thay đổi qua nhiều ảnh làm thông tin hỗ trợ CLIP. Xử lý riêng các cặp trắng–bạc và đen–xám. Các ngưỡng cần được xác định trên dữ liệu phát triển riêng. Giữ đầu ra từng màu để có thể tính cả tiêu chí chi tiết và tiêu chí gộp. Giảm ngưỡng tin cậy chỉ được cân nhắc khi bằng chứng cho thấy sẽ giảm mẫu thiếu mà không làm tăng quá nhiều màu sai.

   Các vị trí sửa chính là `backend/trafficlens/ai/appearance.py`, `backend/trafficlens/ai/engine.py` và phần tổng hợp màu trong `backend/trafficlens/pipeline/aggregation.py`. Kiểm tra phần overlay có ghi đè kết quả màu trước khi khóa cấu hình mới.

3. **Cải thiện hướng theo tọa độ hình camera.** Giữ quy tắc so độ dịch chuyển ngang chia chiều rộng với độ dịch chuyển dọc chia chiều cao. Code hiện dùng tâm đầu và tâm cuối, đồng thời bỏ hướng nếu dịch chuyển dưới 0,12 kích thước ảnh. Kiểm tra điểm đầu/cuối bị lệch vì box rung, xe bị che hoặc đổi phạm vi box. Dùng trung vị của một số quan sát đầu và cuối để giảm lệch. Đánh giá ngưỡng bỏ hướng theo độ rung và thời gian quan sát, thay vì hạ đồng loạt.

   Phân loại riêng xe rẽ hoặc đổi hướng để kiểm tra việc tổng hợp cả quỹ đạo có phù hợp thời điểm cần mô tả không. Chỉ quyết định cách xử lý sau khi xem quỹ đạo. Dữ liệu chuẩn vẫn là nhãn người dùng.

   Vị trí sửa chính là `direction_of` và phần trạng thái đứng yên trong `backend/trafficlens/pipeline/aggregation.py`. Các trường hợp cần kiểm tra gồm bốn hướng cơ bản, đi chéo, đứng yên có box rung, di chuyển ít nhưng có thật và quỹ đạo rẽ.

4. **Cải thiện thuộc tính người và chạy lại tìm kiếm.** Kiểm tra các trường hợp người bị ghép nhầm xe, vùng áo lẫn ba lô và vùng đầu bị che. Ưu tiên bằng chứng từ nhiều ảnh rõ trước khi điều chỉnh ngưỡng. Sau khi thay đổi thuộc tính, dựng lại kết quả từ một lượt dự đoán hoàn chỉnh rồi chấm 12 câu hỏi. Nếu áp dụng nhóm trắng–bạc cho tìm kiếm, quy tắc truy vấn và đáp án chuẩn phải dùng cùng nhóm màu.

5. **Kiểm tra phiên bản hoàn chỉnh.** Trước khi chạy, khóa mã nguồn, cấu hình, quy tắc màu, quy tắc hướng và danh sách câu hỏi. Chấm trên nhãn đã duyệt, ghi cả tỷ lệ đúng và tỷ lệ có dự đoán. Các mốc hiện tại để kiểm tra tác động là 100/320 màu đúng theo tiêu chí chi tiết, 233/320 có màu, 196/325 hướng đúng và 278/325 có hướng. Xuất ma trận nhầm lẫn cùng số mẫu được sửa đúng hoặc bị nhận sai thêm. Cải tiến trên lô đã phân tích này cần kiểm tra thêm trên video mới nếu muốn kết luận khả năng tổng quát.

[Số liệu máy tính được](../../performance_logs/accuracy-eval-20270101/white-silver-analysis/summary.json) và [kết quả của từng mẫu](../../performance_logs/accuracy-eval-20270101/white-silver-analysis/samples.csv) cho phép kiểm tra lại phép gộp màu. Có thể tái tạo bằng lệnh dưới đây với một thư mục kết quả chưa tồn tại.

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/analyze_white_silver.py --session performance_logs/accuracy-eval-20270101
```
