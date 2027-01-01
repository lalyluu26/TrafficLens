# Đánh giá ByteTrack trên bộ nhãn đợt 3

Đã có [đối chiếu vòng 3/vòng 4 trên UA-DETRAC MVI_20011 và MVI_20032](../../docs/doi-chieu-bytetrack-ua-v3-v4.md): cùng 221 ảnh lấy mẫu 5 FPS, chỉ chấm ô tô/van và bus. Hai bản bằng điểm: IDF1 gộp 85,25%, HOTA 67,37%, 3 đổi ID. Bus riêng IDF1 34,78% với chỉ một xe GT. Công cụ riêng: `compare_ua_tracking.py`, `audit_ua_tracking.py`; không tinh chỉnh theo UA.

**Bản phát triển được chọn hiện tại: [vòng 4](../../docs/cai-tien-bytetrack-dot3-vong4.md)**, thêm khôi phục xe máy confidence thấp có kiểm tra chuyển động và giữ ID khi box toàn xe/đầu xe thay đổi. Hai đoạn đạt IDF1 72,58%/71,11%, đổi ID 9/4; ô tô giữ điểm. Profile accuracy dùng 5 FPS và detector confidence 0,10. Chưa khởi động lại dịch vụ; cả hai đoạn hiện đã dùng phát triển, không gọi kết quả vòng 4 là holdout.

Đã chấm [đoạn 1:20–1:40 sau khi người dùng rà soát và xác nhận](../../docs/ket-qua-bytetrack-dot3-0120-0140.md): cấu hình vòng 3 giữ nguyên đạt IDF1 67,58%, HOTA 53,60%, 7 đổi ID; ô tô IDF1 92,75%/0 đổi ID. Xác nhận qua chat được ghi riêng; không đổi GT theo prediction. Giữ vòng 3 làm bản hiện tại.

Đang chuẩn bị [kiểm tra đoạn 1:20–1:40 chưa dùng sửa code](../../docs/kiem-tra-bytetrack-dot3-0120-0140.md). Nhãn gán sẵn chờ người dùng rà soát tại http://127.0.0.1:8769; công cụ `evaluate_tracking_holdout.py` chỉ chấm sau khi duyệt đủ 20 ảnh.

Mốc được chọn hiện tại: [vòng 3 — lọc box xe trùng khác lớp trước ByteTrack](../../docs/cai-tien-bytetrack-dot3-vong3.md). Cùng cache 5 FPS với vòng 2, chấm đúng 20 ảnh; IDF1 69,64%, HOTA 53,19%, 11 lần đổi ID. Chưa phải kết quả kiểm tra độc lập hoặc điểm toàn ứng dụng.

Đã có [hai vòng cải tiến và kiểm thử](../../docs/cai-tien-bytetrack-dot3-hai-vong.md): sửa guard ở 1 FPS, sau đó tăng đầu vào lên 5 FPS và chấm trên cùng 20 ảnh mốc. `experiment_manual_tracking.py` tạo context/replay; giữ nhãn, cache ảnh mốc và baseline riêng. Profile ứng dụng: `npm run dev:offline:accuracy` (camera cũ vẫn giữ FPS đã lưu trong DB).

Phép đánh giá hiện tại dùng **`đợt 3.mp4`, đoạn 1:00–1:20, 20 ảnh 1 FPS**, cùng bộ ảnh YOLOv8n và nhãn ID đã được người dùng duyệt. Xem [báo cáo, số liệu và lệnh tái hiện](../../docs/danh-gia-bytetrack-dot3.md).

- `evaluate_manual_tracking.py replay`: YOLOv8n 960 → ByteTrack + guard đang dùng; ghi riêng detection thô và ID, không sửa nhãn.
- `evaluate_manual_tracking.py score`: TrackEval HOTA, IDF1, CLEAR; vùng bỏ qua được áp dụng sau tracking.
- `audit_manual_tracking.py`: đối chiếu số ghép/đổi ID, tạo trang `review.html` để xem từng ảnh.
- `test_manual_tracking.py`: kiểm tra phép ghép khi giao cắt, mất detection và guard đổi ID.

Các script `cache.py`, `compare.py`, `report.py` và phần bên dưới thuộc thí nghiệm camera 1 trước đây; không dùng chúng để chấm bộ nhãn đợt 3.

# Đối chứng Tracking trên camera 1 (thí nghiệm trước)

Phạm vi cố định là `camera1_offline_1`, khoảng `0 <= t < 20` giây. Không đổi FPS mặc định của ứng dụng. Các công cụ này không gọi database, tìm kiếm hoặc nhận diện thuộc tính người. Giữ bước đổi nhãn người thành xe hiện có trước tracking vì nó ảnh hưởng đầu vào detector.

## Thay đổi thuật toán

`trafficlens/ai/tracking_guard.py` kiểm tra danh tính công khai sau lượt ByteTrack có Buffered IoU hiện có. Một detection đủ tin cậy chuyển giữa nhóm người, xe hai bánh và xe bốn bánh sẽ kết thúc ID cũ, kể cả khi ByteTrack giữ nguyên ID gốc. Dao động ô tô/xe tải/xe buýt hoặc xe đạp/xe máy không tự động gây tách. Lịch sử có độ tin cậy thấp không tự thay nhóm đã xác nhận.

Giữ giới hạn mất dấu 3 giây, kết thúc danh tính khi khoảng không quan sát chạm giới hạn này. Lịch sử tối đa bốn quan sát cho mỗi ID. Đối chiếu chuyển động, kích thước và tỷ lệ khung, thời gian, ngoại hình và dự đoán xe đi hẳn ra khỏi ảnh. Đứng sát biên đơn thuần chưa đủ để kết thúc ID. Khung bị cắt ở biên có thể đổi phân bố pixel, vì vậy cần bằng chứng mạnh hơn để tách. ID mới có thể tiếp nối một quỹ đạo lân cận nếu vị trí, chuyển động và ngoại hình cùng hỗ trợ, với khoảng cách đủ giữa ứng viên thứ nhất và thứ hai.

Ngoại hình dùng pixel và các thuật toán OpenCV. Tách histogram màu có độ bão hòa đủ khỏi các pixel trung tính, chia ảnh thành các vùng không gian và so cấu trúc ảnh xám thu nhỏ đã chuẩn hóa độ sáng. Không thêm model. Tại các khoảng quan sát ngắn, chuyển động và màu nhất quán có thể bảo vệ ID khỏi dao động hình dạng khung do che khuất hoặc detector chuyển giữa phần thân và vùng rộng hơn. Tín hiệu cấu trúc ảnh không tự gây tách. Kiểm tra đổi nhóm phương tiện chắc chắn vẫn có hiệu lực.

Các ngưỡng là quy tắc phát triển trên đoạn camera này. Kết quả bên dưới chưa phải đánh giá trên một tập kiểm thử độc lập. Không sửa `trafficlens/ai/continuity.py` vì mô-đun đó còn phục vụ luồng tìm kiếm bằng hình ảnh.

## Cache và đối chứng

Kết quả cục bộ nằm trong `performance_logs/tracking-camera1-20s`. `before_patches.py` là bản sao mã trước thay đổi tracking của task này, dùng làm đối chứng. Thư mục kết quả được gitignore và không ghi vào dữ liệu gán nhãn.

`cache.py` thực hiện YOLO và tiền xử lý hiện có một lần trên hợp của các frame 1/3/5 FPS, tổng cộng 140 frame từ 600 frame nguồn 30 FPS. Lưu riêng detection gốc và đầu vào tracking, JPEG đúng kích thước/chất lượng của bộ chạy cũ, hash ảnh nguồn và cấu hình. Log chẩn đoán trước đó chỉ có detection của đối tượng mục tiêu, không đủ tái sử dụng cho cả ba mức FPS.

`compare.py` phát lại 20/60/100 frame ở 1/3/5 FPS. Mỗi bản trước/sau dùng cùng cache, cùng ByteTrack và ngưỡng detector, Buffered IoU. Giữ nguyên ID ByteTrack để đối chiếu với ID công khai. Mỗi cấu hình chạy trong tiến trình riêng. Không tải trọng số hoặc chạy lại detector khi phát lại. `comparison.json` có hash mã, cache và chi phí từng cấu hình. Các JSON trước/sau lưu cả quyết định của guard.

Các lệnh sau chạy trong image AI hiện có, với thư mục backend gắn vào `/app`, cache ảnh gốc vào `/images/camera1_offline_1`, cache trọng số vào `/models`, và `performance_logs` vào `/reports`. Cần gắn riêng mã nguồn overlay aifix/dualbranch như cấu hình Offline. Giới hạn CPU/RAM giống nhau cho các bản so sánh.

```sh
python scripts/tracking_eval/cache.py
python scripts/tracking_eval/compare.py
```

Lệnh cache chỉ chạy một lần vào thư mục mới. Để giữ đối chứng trước thay đổi, sao lưu `aifix_overlay/patches.py` trước khi sửa. Không ghi đè bản đối chứng bằng mã đã cải tiến. Chạy lại `compare.py` chỉ dùng detection đã lưu.

## Đánh giá bằng ảnh

`audit-reference.json` là danh sách quan sát đã được trợ lý kiểm tra trực tiếp trên ảnh trong chính đoạn phát triển này, gồm các phương tiện bị gộp vào track 62 và các xe đối chứng đang đúng. Tọa độ trỏ vào cùng detection nguồn, không lấy ID dự đoán làm đáp án chuẩn. Không nhập các tham chiếu này vào dataset 329 mẫu.

```powershell
.\backend\.venv\Scripts\python.exe backend/scripts/tracking_eval/report.py --directory performance_logs/tracking-camera1-20s
```

`audit-metrics.json` báo số cặp phương tiện khác nhau dùng chung ID, số mảnh ID dư trên cùng phương tiện, số quan sát không có track xác nhận và thông tin riêng từng đối tượng. Một ID gộp nhiều xe có thể tạo nhiều cặp sai. Mảnh dư bằng số ID phân biệt của một phương tiện trừ một, chỉ tính trên các quan sát đã kiểm tra. Chưa phải IDF1/HOTA hay thống kê toàn video.

`before-after.png` đối chiếu cùng khung ảnh ở cả ba mức FPS. `fragmentation-controls.png` kiểm tra xe đúng và trường hợp ô tô trắng tương tự nhau. `target-audit.png`, `control-audit.png` và `extra-split-check.png` giữ bằng chứng kiểm tra trực quan. `histogram-analysis.json` phân rã điểm histogram cũ để thấy ảnh hưởng của các pixel trung tính.

## Diễn giải chi phí

Thời gian tracking gồm ByteTrack và guard, loại trừ đọc ảnh. Thời gian detection lấy từ một lượt tạo cache, gồm YOLO và bước đổi nhãn hiện có, loại trừ tải model và chuẩn bị JPEG. Tổng hai phần là chi phí các bước đã đo, không phải thời gian toàn ứng dụng. CPU 100% tương ứng một lõi. RAM là đỉnh RSS của tiến trình phát lại có cache ảnh, không phải RAM AI đầy đủ. Chỉ đo một lượt cho mỗi cấu hình nên không kết luận về khác biệt nhỏ.

Không có thay đổi nhận diện thuộc tính, ReID, tìm kiếm hoặc FPS mặc định. Chưa commit.
