# Kiểm thử thuộc tính và tìm kiếm của phiên bản hiện tại

**Kết quả sau khi duyệt nhãn:** dùng `performance_logs/current-eval-20261231/official-report-v2/bao-cao-ket-qua.md` và gói `ket-qua-kiem-thu-hien-tai-da-sua.zip`. Bản tại `official-report/` đã được thay thế vì bước ghép cũ chỉ dùng vài ảnh đại diện. Bản chấm sửa bổ sung vị trí cùng xe từ XML gốc tại các khung dự đoán, xác thực với ảnh/khung người dùng đã duyệt. Mô hình, dự đoán, nhãn cuối, truy vấn và ngưỡng không đổi; đây vẫn là đánh giá một cấu hình hiện tại.

Chỉ đánh giá **một cấu hình đang dùng**, không chạy bảng so sánh CLIP/HSV/GrabCut hoặc các phiên bản khác. Bộ kiểm thử đã khóa tại `performance_logs/current-eval-20261231`: 329 mẫu, 12 video, YOLOv8n, kích thước 960, lấy mẫu 1 FPS, CLIP và nhánh thuộc tính hiện tại. Mã nguồn được sao chép trước khi dự đoán; thông tin image Docker, tham số và hash đầu vào nằm cùng thư mục.

## Việc bạn cần làm: phân xử nhãn

Đã nhập A và file B bạn cung cấp vào **bản làm việc riêng** `performance_logs/current-eval-20261231/review.sqlite`. A có 325 mẫu giữ và 4 mẫu loại; B có 327 mẫu giữ và 2 mẫu loại. Hai bên đồng thuận 88 mẫu, còn **241 mẫu cần phân xử**. Một mẫu có thể bất đồng nhiều thuộc tính: màu xe 181, hướng 91, loại xe 24, trạng thái giữ/loại 4 và khung 8; ngoài ra có thuộc tính người đi xe. Đây là thống kê nhãn, chưa phải chất lượng mô hình.

1. Mở **http://127.0.0.1:8766**. Chọn Người A hoặc Người B đều được, rồi bấm **Đối chiếu**.
2. Giữ bộ lọc **Chưa phân xử**. Có thể lọc thêm theo thuộc tính để làm từng nhóm.
3. Xem ảnh toàn cảnh và các ảnh của cùng xe. Bấm giá trị A/B hoặc sửa cột **Giá trị cuối**; với khung sai, chọn khung đúng hoặc **Vẽ mới**. Giữ nhãn đã đồng thuận nếu ảnh không cho thấy lỗi.
4. Nếu không đọc được thuộc tính, chọn **Không xác định**. Nếu mẫu không thể dùng, chọn **Loại mẫu**. Không đoán theo dự đoán của mô hình.
5. Ghi lý do cụ thể, ví dụ “Thân xe trắng, vùng tối do bóng cây” hoặc “Xe đi xuống qua các khung liên tiếp”. Bấm **Lưu phân xử và tiếp tục →**. Công cụ tự lưu, có thể nghỉ và làm tiếp.
6. Khi màn hình báo **0 mẫu chờ phân xử**, báo lại để tổng hợp. Không cần tải CSV rồi gửi lại vì kết quả đã lưu trên máy. Nút **Tải 8 CSV** có thể dùng để sao lưu; xuất trước khi phân xử hết sẽ thiếu nhãn cuối.

Để xem lại quyết định đã lưu, chọn bộ lọc **Đã phân xử**, chọn mẫu trong danh sách hoặc dùng nút trước/sau. Sửa **Giá trị cuối** và lý do rồi bấm **Lưu cập nhật phân xử**. Nút **Mở mẫu vừa lưu** đưa bạn về mẫu đã lưu gần nhất bằng trình duyệt này.

Để xác định chuyển động, dùng **Phát đoạn ±2 giây**, nút **−1 giây / +1 giây**, bước từng khung hoặc thanh kéo trên ảnh toàn cảnh. So vị trí cùng một xe với vạch đường, mép đường hoặc cột mốc qua nhiều thời điểm; không suy ra đứng yên từ một ảnh hay từ các ảnh cắt luôn giữ xe ở giữa. Nếu xe gần như giữ nguyên vị trí so với nền thì chọn **Đứng yên**; thay đổi rõ thì chọn hướng tương ứng; chưa đủ bằng chứng thì chọn **Không xác định**. Khung vàng ở các mốc khác là vị trí tham chiếu có sẵn, cần xác nhận đúng xe. Bấm **Về khung gốc** trước khi sửa khung xe; xem chuyển động không thay đổi thời điểm gán nhãn.

Nếu cần mở lại máy chủ, chạy tại thư mục gốc dự án và giữ cửa sổ PowerShell:

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 tools/annotation/app.py --data tools/annotation/data --db performance_logs/current-eval-20261231/review.sqlite --port 8766
```

## Phần đã tự động hóa

- Xác thực đủ 329 ID mẫu, đúng lô, video, track, khung, thời điểm và giá trị hợp lệ khi nhập A/B; giữ nguyên các bản đầu vào.
- Xuất danh sách bất đồng tại `performance_logs/current-eval-20261231/review-export/disagreements.csv`.
- Chạy dự đoán riêng trên 12 video, giữ nguyên mô hình và ngưỡng hiện tại. Không dùng nhãn để sinh dự đoán; không bật các phép so sánh màu. Mỗi video hoàn tất có một checkpoint.
- Khóa 12 câu hỏi trong `performance_logs/current-eval-20261231/queries.yaml` trước khi chấm. Đáp án được suy từ nhãn cuối, không dùng để xếp hạng.
- Chuẩn bị lệnh xuất nhãn cuối và tính số liệu. Lệnh sẽ dừng nếu còn bất đồng hoặc chưa dự đoán xong toàn bộ video.

Xem tiến độ dự đoán:

```powershell
docker logs --tail 15 trafficlens-current-eval-20261231
Get-Content -Raw -Encoding utf8 performance_logs/current-eval-20261231/predictions/run.json
```

Lượt này chạy nền, giới hạn 2 CPU và 4 GB RAM, dùng cache model có sẵn. Giữ Docker hoạt động trong khi dự đoán. `run.json` chỉ ghi `status: complete` sau khi dự đoán và mã hóa câu hỏi hoàn tất.

## Xuất kết quả sau khi bạn duyệt xong

Chạy tại thư mục gốc:

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/finish_current_eval.py --session performance_logs/current-eval-20261231
```

Đầu ra:

- `final-export/`: 8 CSV, gồm nhãn cuối và quyết định phân xử.
- `official-report/report.md`: bảng kết quả để đưa vào báo cáo.
- `official-report/attributes.csv`: số liệu thuộc tính.
- `official-report/report.json`: đầy đủ ánh xạ mẫu–track, ma trận nhầm lẫn, đáp án và kết quả từng truy vấn.

Số mẫu được giữ sau phân xử có thể khác 329. Mỗi thuộc tính có mẫu số riêng, loại nhãn trống/không xác định; không tự chia mọi chỉ số cho 329.

## Chỉ số và phạm vi kết luận

| Phần | Chỉ số cần báo |
|---|---|
| Màu xe, loại xe, hướng | Số nhãn hợp lệ, tỷ lệ đúng, tỷ lệ có dự đoán |
| Tìm kiếm | Precision@5, Recall@5, MRR, số câu có ít nhất một đáp án chuẩn |

**Tỷ lệ đúng** = số dự đoán đúng / số nhãn hợp lệ. **Tỷ lệ có dự đoán** = số có dự đoán / số nhãn hợp lệ. Bỏ sót và từ chối dự đoán không tính là đúng. Việc ghép mẫu với track dùng video, thời gian và IoU ≥ 0,5, không dùng loại/màu thật để chọn track.

**P@5** = số xe đúng trong 5 kết quả / 5, kể cả khi trả thiếu. **R@5** = số xe đúng trong 5 kết quả / tổng số xe liên quan trong nhãn cuối. **MRR** = trung bình nghịch đảo vị trí xe đúng đầu tiên; câu có đáp án nhưng không tìm được xe đúng nhận 0. Câu không có đáp án chuẩn được ghi riêng, không đưa vào trung bình.

Phép chấm tìm kiếm này dùng lại mã lọc, ngưỡng CLIP, dự phòng về điểm chất lượng và cách xếp hạng hiện tại cho câu hỏi về một xe; **tắt gộp kết quả**, dùng SQLite và cosine chính xác cục bộ. Các track chưa có nhãn được bỏ sau xếp hạng; xe liên quan bị bỏ sót vẫn nằm trong mẫu số recall. Vì vậy phải ghi rõ **tìm kiếm trên tập mẫu có nhãn**, không gọi đây là precision của toàn thư viện hoặc phép đo đầy đủ PostgreSQL/Qdrant/API/giao diện. Lô này không đủ nhãn để chấm lọc giờ, biển số hoặc quan hệ giữa nhiều xe.

Không thay ngưỡng, mô hình hoặc câu hỏi theo kết quả bộ kiểm thử này. Chưa xuất số liệu chất lượng trước khi người dùng duyệt hết bất đồng.
