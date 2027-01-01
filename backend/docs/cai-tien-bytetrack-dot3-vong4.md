# Vòng 4: khôi phục xe máy có điều kiện và giữ ID khi box xe tải đổi phạm vi

Kiểm tra bổ sung: [hai chuỗi UA-DETRAC](doi-chieu-bytetrack-ua-v3-v4.md) cho điểm vòng 3/vòng 4 bằng nhau ở scope ô tô/bus (IDF1 85,25%, HOTA 67,37%, 3 đổi ID). Chưa thấy giảm điểm trong mẫu đó; không dùng UA này để kết luận cải thiện xe máy hoặc bus đã tốt.

**Chọn bản vòng 4 cuối làm cấu hình phát triển hiện tại.** So với vòng 3, điểm tổng và số lần đổi ID cải thiện trên cả hai đoạn đã có nhãn. Điểm ô tô và bus giữ nguyên. Đoạn thứ hai vẫn có đánh đổi: thêm 3 box đúng đồng thời thêm 3 box dư.

## Kết quả tổng

| Đoạn video | Bản | IDF1 ↑ | HOTA ↑ | Đổi ID ↓ | TP / FP / FN |
|---|---|---:|---:|---:|---|
| 1:00–1:20 | Vòng 3 | 69,64% | 53,19% | 11 | 99 / 11 / 38 |
| 1:00–1:20 | **Vòng 4 cuối** | **72,58%** | **54,84%** | **9** | **100 / 11 / 37** |
| 1:20–1:40 | Vòng 3 | 67,58% | 53,60% | 7 | 84 / 9 / 42 |
| 1:20–1:40 | **Vòng 4 cuối** | **71,11%** | **55,45%** | **4** | **87 / 12 / 39** |

Trên đoạn đầu, IDF1 tăng 2,95 điểm phần trăm, HOTA tăng 1,66 điểm phần trăm. Đoạn sau tăng tương ứng 3,53 và 1,84 điểm phần trăm. Tính mức tăng từ giá trị đầy đủ trước khi làm tròn bảng.

Không cộng hoặc lấy trung bình hai dòng phần trăm để tạo điểm toàn video. Đây là hai phép chấm theo đoạn, mỗi đoạn có 20 ảnh mốc và bộ ID riêng.

## Hai thay đổi được chọn

### 1. Detection yếu chỉ được dùng để khôi phục xe máy đang có

Profile accuracy cho detector xuất box từ confidence **0,10**, thay vì 0,25. `gate_weak_recovery` trong `trafficlens/ai/tracking_inputs.py` lọc những box dưới 0,25 trước khi đưa vào ByteTrack:

- Chỉ xe máy/xe đạp cùng lớp với một track đã được xác nhận trong lịch sử guard. Không dùng box yếu để tạo xe mới, không mở thêm đường khôi phục yếu cho ô tô/bus/truck/người.
- Track phải vừa xuất hiện, có thời gian hợp lệ. Dùng lịch sử vận tốc để dự đoán vị trí, không đọc nhãn GT hay ảnh tương lai.
- Box yếu phải đạt IoU ≥0,25 với box dự đoán, sai lệch tâm ≤0,35 đường chéo và tỷ lệ diện tích từ 0,5 đến 2.
- Nếu box tin cậy hơn đã bao phủ track đó thì không nhận thêm box yếu. Nếu hai track cạnh tranh gần ngang nhau thì từ chối; mỗi track chỉ được cấp một box yếu ở mỗi lượt.
- Giữ nguyên confidence/tọa độ/lớp của box. Các ngưỡng ByteTrack tách high/low và tạo track mới giữ nguyên; không nâng confidence giả tạo.

Trong 100 ảnh đoạn đầu, chấp nhận **17/397** ứng viên yếu sau bước lọc trùng; trong đoạn sau chấp nhận **23/277**. Trên các ảnh mốc, lần lượt 1 và 5 box yếu được chấp nhận. Đây là số quyết định lọc, không phải số GT hoặc TP; một box khôi phục được chấp nhận vẫn có thể sai.

### 2. Giữ ID khi detector đổi giữa box toàn xe và box phần đầu xe

Thêm `crop_continuity` trong `trafficlens/ai/tracking_guard.py`. Với xe bốn bánh, trong khoảng thời gian ngắn và không mất quan sát, guard có thể giữ ID khi:

- Lịch sử vận tốc phù hợp, sai lệch chuyển động nhỏ, kích thước/hình dạng thay đổi có giới hạn.
- Phân bố sắc độ, vùng trung tính và bố cục màu còn phù hợp, dù cấu trúc texture/crop thay đổi.
- Không có thay đổi ngoại hình nghiêm trọng. Các kiểm tra đổi nhóm loại xe, timeout, ra khỏi ảnh và chuyển động bất thường vẫn có hiệu lực.

Quy tắc không dùng tên video, số ảnh, tọa độ GT hay tên ID riêng của dataset. Nó sửa một dạng lỗi tổng quát, nhưng các ngưỡng vẫn là tham số phát triển cần được kiểm tra thêm trên dữ liệu khác.

## Điểm từng lớp

| Đoạn | Lớp | IDF1 vòng 3 → vòng 4 | HOTA vòng 4 | Đổi ID vòng 3 → vòng 4 |
|---|---|---:|---:|---:|
| 1:00–1:20 | Ô tô | 90,32% → **90,32%** | 76,79% | 0 → **0** |
| 1:00–1:20 | Bus | 88,89% → **88,89%** | 73,52% | 0 → **0** |
| 1:00–1:20 | Xe máy | 64,41% → **68,54%** | 47,47% | 10 → **8** |
| 1:00–1:20 | Xe tải | 57,14% → **57,14%** | 46,28% | 1 → **1** |
| 1:20–1:40 | Ô tô | 92,75% → **92,75%** | 78,01% | 0 → **0** |
| 1:20–1:40 | Bus | 0% → **0%** | 0% | 0 → **0** |
| 1:20–1:40 | Xe máy | 60,16% → **63,57%** | 42,46% | 5 → **3** |
| 1:20–1:40 | Xe tải | 38,46% → **53,85%** | 50,10% | 2 → **1** |

Bus đoạn sau chỉ có một box GT ở xa và vẫn bị bỏ sót. Không diễn giải 0 lần đổi ID bus là đã theo dõi được xe. Dòng gộp tracking không ràng buộc cùng lớp xe, còn các dòng riêng chấm theo lớp; không mặc định tổng ID switches các lớp luôn bằng dòng gộp.

Audit xe tải đoạn sau: ID ByteTrack nội bộ vẫn đổi `9 → 14` một lần; ID công khai nay chỉ còn `9 → 19`, thay vì ba đoạn ID. Sự kiện tách thêm do box/crop đổi ở khoảng 92,42 giây đã được tránh. Vẫn còn lỗi ByteTrack đổi ID đầu tiên, không coi xe tải đã hoàn toàn ổn định.

## Các phương án đã đo, không giấu kết quả kém

1. **Chỉ hạ ngưỡng detector xuống 0,10**, dùng native low-confidence matching: trên đoạn đầu IDF1 giảm **69,64% → 67,92%**, FP tăng **11 → 23**, đổi ID tăng **11 → 15**. Không chọn. Lưu tại `tracking-round4/`.
2. **Khôi phục yếu có kiểm tra chuyển động:** đoạn đầu đạt 72,58% IDF1/9 đổi ID; đoạn sau đạt 69,33%/5 đổi ID. Được giữ làm phần sửa xe máy. Lưu tại `tracking-round4-gated/` và `evaluation-v4/`.
3. **Kết hợp khôi phục có kiểm tra và crop continuity:** giữ kết quả đoạn đầu, cải thiện thêm xe tải đoạn sau; chọn bản này. Lưu tại `tracking-round4-final/` và `evaluation-v4-final/`.

Đoạn sau **đã được xem lỗi và dùng để phát triển quy tắc crop continuity**, nên số liệu vòng 4 của đoạn đó không còn là điểm holdout. Kết quả kiểm tra vòng 3 trước khi sửa vẫn giữ riêng trong báo cáo cũ.

## Kiểm chứng và các yếu tố giữ nguyên

- Cùng cache YOLO thô, checkpoint YOLOv8n, `imgsz=960`, 100 ảnh nguồn/đoạn ở 5 FPS. Không chạy lại YOLO, không huấn luyện model, không tăng FPS nữa trong vòng này.
- Chấm đúng 20 ảnh mốc/đoạn, cùng GT đã được người dùng duyệt: đoạn đầu 137 box/28 ID; đoạn sau 126 box/23 ID. Giữ cả các box người dùng đã sửa.
- **Đầu vào tracker có thay đổi** vì dùng thêm box yếu qua gate. Ảnh và cache detector không đổi; không tuyên bố hai bản có danh sách input tracker giống nhau.
- Không đổi nhãn, vùng bỏ qua, phạm vi lớp hay cách chấm. TrackEval 1.3.0: HOTA trung bình IoU 0,05–0,95; Identity/CLEAR ở IoU 0,5. Không bỏ box khó theo kết quả dự đoán.
- **123 test aifix qua**, gồm 31 test riêng guard/lọc input: box yếu không tạo track, khôi phục đúng ID sau checkpoint, từ chối lịch sử cũ/sai lớp/không thời gian, tránh hai track cạnh tranh và giữ xe gần nhau; kiểm tra crop thay đổi nhưng màu/chuyển động phù hợp và trường hợp xe mới khác màu.
- **4 test audit và 3 test kiểm soát nhãn qua**. Audit tái hiện đúng TP/FP/FN và số đổi ID của hai bản cuối.
- Mã thực thi và hash được lưu trong `source-snapshot/` cùng từng kết quả. Các phép đo cũ không bị ghi đè.

## Chi phí và áp dụng

Tracker + guard + hai bước lọc: trung bình khoảng **9,12 ms/ảnh** trên đoạn đầu, **9,99 ms/ảnh** trên đoạn sau, một lượt CPU/container giới hạn 2 CPU/3 GB RAM. Không tính đọc ảnh, YOLO, thuộc tính, DB hay truyền dữ liệu. Không so sánh chênh lệch nhỏ thành kết luận nhanh/chậm; chưa đo lại tốc độ detector ở cấu hình confidence mới.

Đã cập nhật profile `docker-compose.tracking-accuracy.yml`: API/AI đều 5 FPS, detector AI confidence 0,10. Đã kiểm tra Compose hợp nhất đúng hai giá trị. Khởi động bằng:

```powershell
npm run dev:offline:accuracy
```

Camera đã lưu trong DB giữ FPS riêng; tạo camera mới sau khi bật profile để nhận FPS=5. Profile không tự sửa camera cũ hoặc tính lại dữ liệu đã lưu. Cấu hình detector confidence 0,10 làm ứng dụng xét thêm ứng viên; lớp lọc chỉ cho box yếu phù hợp tham gia tracking. Phép đo hiện tại giới hạn bốn loại xe, không phải phép đo toàn bộ tiền xử lý rider/other hoặc thuộc tính của dịch vụ.

**Chưa khởi động lại dịch vụ đang chạy trong lượt cải tiến này.** Mã và cấu hình sẵn sàng cho lần chạy mới; không gán kết quả replay này thành số liệu của dữ liệu cũ trong DB.

## Bằng chứng

- Đoạn đầu: [xem từng ảnh](../data/detection-labeling/dot3-0060-0080/tracking-round4-final/review.html), [metrics](../data/detection-labeling/dot3-0060-0080/tracking-round4-final/metrics.json).
- Đoạn sau: [xem từng ảnh](../data/detection-labeling/dot3-0080-0100/evaluation-v4-final/review.html), [metrics](../data/detection-labeling/dot3-0080-0100/evaluation-v4-final/metrics.json).
- [Bảng đối chiếu vòng 4](../data/detection-labeling/dot3-0060-0080/tracking-round4-comparison.json), [kết quả vòng 3 trên đoạn sau](ket-qua-bytetrack-dot3-0120-0140.md).

Cả hai đoạn cùng video/camera, mỗi đoạn chỉ 20 ảnh chấm có tương quan thời gian. Sau vòng 4, cả hai đều là dữ liệu đã tham gia phát triển; cần một đoạn/camera chưa dùng để sửa code nếu muốn đánh giá khả năng tổng quát của phiên bản tiếp theo.
