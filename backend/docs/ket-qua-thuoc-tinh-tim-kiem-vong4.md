# Kiểm thử nhận diện thuộc tính và tìm kiếm xe với ByteTrack vòng 4

Ngày 01/01/2027, hệ thống xử lý 2.185 khung hình từ 12 video bằng YOLOv8n với kích thước đầu vào 960, tốc độ lấy mẫu 5 FPS và ByteTrack vòng 4. Các phát hiện có độ tin cậy từ 0,10 đến dưới 0,25 chỉ được dùng để khôi phục xe hai bánh đã có quỹ đạo phù hợp. Cả hai nhánh ô tô và xe máy dùng CLIP vì máy kiểm thử chưa có bộ mã hóa riêng.

Sau khi phân xử 241 bất đồng, người duyệt giữ 326 trong 329 mẫu. Hệ thống ghép được **310/326 mẫu (95,09%)** với quỹ đạo dự đoán theo cùng video, thời gian và độ giao nhau của hai khung bao (IoU ≥ 0,5). Mỗi quỹ đạo chỉ được gán cho một mẫu. Trong 16 mẫu còn lại, 14 mẫu thiếu khung bao đạt ngưỡng và 2 mẫu tranh cùng quỹ đạo với xe khác.

## Nhận diện thuộc tính

| Thuộc tính | Nhãn hợp lệ | Đúng | Sai | Thiếu dự đoán | Tỷ lệ đúng | Tỷ lệ có dự đoán |
|---|---:|---:|---:|---:|---:|---:|
| Loại xe | 326 | 303 | 7 | 16 | 92,94% | 95,09% |
| Màu xe | 320 | 100 | 133 | 87 | 31,25% | 72,81% |
| Hướng đi | 325 | 196 | 82 | 47 | 60,31% | 85,54% |

Mỗi tỷ lệ dùng toàn bộ nhãn hợp lệ của thuộc tính đó làm mẫu số. Thiếu dự đoán bao gồm mẫu chưa ghép được và mẫu đã ghép nhưng hệ thống chưa xác định được thuộc tính.

- **Màu xe** có 24 trường hợp đen bị nhận thành xám và 17 trường hợp bạc bị nhận thành trắng. Cả 30 mẫu màu bạc đều chưa được nhận đúng. Bộ nhãn còn có 32 mẫu màu “khác”, trong khi bộ dự đoán màu thân xe chỉ xuất 10 màu cụ thể. Các mẫu này vẫn được giữ nguyên khi chấm.
- **Hướng đi** có 68 trong 82 lỗi do xe được gán nhãn đi lên hoặc xuống nhưng hệ thống trả về trái hoặc phải. Nên kiểm tra quy ước hướng trên các đoạn xe đi chéo trước khi điều chỉnh thuật toán.

## Tìm kiếm

| Precision@5 | Recall@5 | MRR |
|---:|---:|---:|
| 22,22% | 20,22% | 0,5556 |

Trong 12 câu hỏi cố định, 9 câu có xe phù hợp trong nhãn đã duyệt. Q04, Q06 và Q07 thiếu đáp án chuẩn nên không tham gia tính trung bình. Sau khi loại các kết quả chưa thể chấm, 5 câu có xe đúng ở vị trí đầu tiên. Bốn câu còn lại không tìm được xe đúng, gồm ba câu về màu áo hoặc mũ bảo hiểm và một câu về xe đạp.

Precision@5 chia số xe đúng trong năm vị trí đầu cho 5, kể cả khi hệ thống trả về ít hơn năm xe. Recall@5 tính trên tất cả xe phù hợp trong bộ nhãn, bao gồm xe chưa ghép được. MRR là trung bình nghịch đảo vị trí xe đúng đầu tiên, với giá trị 0 khi không tìm thấy xe đúng.

Đây là phép đo ngoại tuyến trên tập có nhãn. Hệ thống xếp hạng trước rồi loại kết quả chưa đủ nhãn để chấm. Cả 12 câu đều được phân tích thành bộ lọc thuộc tính. Điểm số chưa phản ánh tìm kiếm theo mô tả mở hoặc toàn bộ thư viện. Một số cảnh đã được dùng trong quá trình phát triển hoặc kiểm tra bộ theo dõi.

[Báo cáo chi tiết](../../performance_logs/accuracy-eval-20270101/official-report/bao-cao-ket-qua.md) · [Kết quả từng câu hỏi](../../performance_logs/accuracy-eval-20270101/official-report/search-queries.csv)
