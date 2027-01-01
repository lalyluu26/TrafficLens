# Báo cáo cải tiến Tracking và thuộc tính người trên xe

Ngày chốt: 30/12/2026. Trạng thái: đã triển khai và kiểm thử các phần liên quan, chưa commit. Báo cáo dùng số liệu trong các tệp kết quả đã lưu; lượt rà soát cuối không chạy video, model, benchmark hoặc toàn bộ dataset.

## 1. Phạm vi và cấu hình đã chốt

- Giữ YOLOv8n, ByteTrack, CLIP, GrabCut, HSV và các thuật toán xử lý ảnh hiện có. Không thêm dataset, trọng số, huấn luyện hoặc fine-tune.
- Giữ cải tiến Tracking, crop từ ảnh gốc, thuộc tính từng người độc lập và phương pháp đếm người rider-v3. Không chỉnh tiếp thuật toán hoặc ngưỡng.
- HSV + CLIP đầy đủ là mặc định. `selective_shirt_clip=False`; nhánh HSV chính chỉ là thử nghiệm vì chưa chứng minh giảm chi phí.
- Không tích hợp RTMPose-tiny, MobileNetV3-Small hoặc SigLIP 2. GĐ8 chưa thực hiện. Giao diện `ImageEmbedder` vẫn cho phép thay adapter trong một thực nghiệm riêng sau này.
- Giữ nguyên FPS cấu hình. `Settings.sample_fps` mặc định 2; cấu hình Offline đặt `TL_SAMPLE_FPS=${TL_SAMPLE_FPS:-1}`. Các lượt 1/3/5 FPS dưới đây là đối chứng cục bộ, không đổi mặc định toàn hệ thống.
- Detection người lấy từ lượt YOLO hiện có, trước bước loại người lái khỏi đối tượng Tracking. Không chạy thêm YOLO toàn frame cho thuộc tính người.

Các số track là danh tính dự đoán, không phải số phương tiện thật đã được gán nhãn. Track xe máy trong các bảng thuộc tính cần ít nhất hai frame và bỏ phiếu loại xe theo confidence; không gộp danh tính liên camera.

## 2. Hiện trạng trước cải tiến và nguyên nhân

| Vấn đề quan sát | Nguyên nhân có bằng chứng |
|---|---|
| Camera 1, ID 62 chứa xe máy đỏ, xe máy đen và ô tô trắng | ByteTrack duy trì cùng ID gốc qua nhiều phương tiện; SplittingTracker cũ không chặn được khi ID gốc không đổi. Đây là lỗi gán danh tính, không phải chỉ ánh xạ ảnh/timestamp. |
| Histogram cho điểm cao giữa xe máy và ô tô | Cặp giây 14/17 có điểm cũ 0,860; các bin bão hòa thấp đóng góp 79,2%. Hue của vùng trung tính/nền không phản ánh tốt màu vật thể. |
| Crop đầu/áo ít pixel, lẫn tay lái hoặc thân xe | Crop lấy từ ảnh detection 960×540 thay vì nguồn 1280×720; vùng áo cũ xuống thấp và rộng hơn. |
| Có người liên kết nhưng không lưu được áo/mũ | Tổng hợp thuộc tính từng người phụ thuộc kết luận tổng số người. |
| Mũ luôn unknown | Nhãn blurred/obstructed cạnh tranh trực tiếp với lớp có/không mũ; ROI đầu vẫn rất nhỏ và prompt trạng thái chưa đủ thống nhất. |
| Chỉ 4/63 track có số người tại 3 FPS | 37 track thiếu hai frame người hợp lệ; 21 track thiếu đồng thuận hoặc từng thấy số người lớn hơn; 1 track liên kết yếu. Mẫu số cũ gồm cả frame không có người liên kết. |

Rà soát sâu nhóm 37: 25 track có 0 frame liên kết hợp lệ, 12 track có 1 frame; số frame thực tế mỗi track từ 2–17, chỉ 8 track có đúng hai frame. Nhóm 21 gồm 18 chỉ thiếu tỷ lệ hỗ trợ, 2 vừa thiếu hỗ trợ vừa từng thấy số người lớn hơn và 1 chỉ từng thấy số người lớn hơn. Lịch sử tổng hợp giới hạn 36 quan sát, khác số frame thực tế; ví dụ track 10 có 59 frame.

Trong chẩn đoán 3 FPS có 521 detection người, gồm cả người đi bộ: 129 dưới confidence 0,3; 203 không đạt hình học ghép; 6 không khớp xe đang track; 1 mơ hồ; 5 ở frame chưa có xe đủ điều kiện; 177 lượt được ghép. Đây là số quan sát, không phải 521 người thật.

Năm ứng viên qua các ràng buộc hình học riêng lẻ nhưng có điểm ghép khoảng 0,51–0,60, dưới 0,62; ảnh nhìn giống người ngồi xe. Chưa nới ngưỡng đại trà vì chưa đủ bằng chứng để xác nhận tổng số và loại người ở xe bên cạnh.

## 3. Giải pháp đã triển khai

### Tracking

`IdentityGuard` kiểm tra cả trường hợp ByteTrack giữ nguyên ID. Đổi nhóm phương tiện bất hợp lý với confidence cao sẽ kết thúc danh tính cũ; dao động trong nhóm xe hai bánh hoặc xe bốn bánh không tự động tách.

Giữ timeout 3 giây; kết hợp vị trí, chuyển động, kích thước/tỷ lệ khung, thời gian, ngoại hình và dự đoán rời biên. Đứng sát biên đơn thuần không đủ để kết thúc ID. Nối ID cần bằng chứng chuyển động/ngoại hình rõ và ứng viên không mơ hồ. Không đổi điều kiện AND thành OR đơn giản.

Histogram mới tách pixel trung tính khỏi chroma, có phân bố không gian và cấu trúc xám. Không thêm ReID/model mới. Lượt rà soát cuối giữ nguyên hash Tracking đã đo.

### Crop và thuộc tính độc lập

Offline/simulator gửi thêm JPEG gốc qua `source_jpeg_b64` khi cần. Spark và worker chuyển tiếp trường tùy chọn; dữ liệu cũ không có trường này vẫn dùng ảnh detection. Bounding box được ánh xạ sang ảnh gốc sau Tracking, không đổi pixel đầu vào detector/tracker.

ROI đầu lấy 18–82% chiều rộng, 0–23% chiều cao khung người; ROI áo lấy 24–76% chiều rộng, 23–48% chiều cao. Ưu tiên chất lượng, kích thước, độ nét và mức che khuất. Không coi việc phóng crop nhỏ lên kích thước CLIP là phục hồi chi tiết.

Các quan sát người được ghép một-một bằng hình học tương đối, kích thước và thời gian; từ chối ghép mơ hồ. Màu áo không dùng để quyết định danh tính. Có thể lưu áo/mũ khi số người và vai trò còn unknown; không ghép thuộc tính từ hai nhóm người khác nhau.

HSV và CLIP bỏ phiếu riêng qua nhiều quan sát. Có thể dùng một phương pháp đủ mạnh; mâu thuẫn lặp lại giữ unknown. Prompt chất lượng đầu đã tách khỏi phân loại mũ. Hai bộ prompt trạng thái phải thống nhất đủ mạnh; chỉ xét màu mũ sau khi có bằng chứng đội mũ. Phần mũ được giữ nguyên trong các vòng sau.

### Đếm người rider-v3

Frame không thấy người là thiếu bằng chứng, không phải phiếu cho 0 người. `countEvidence` phân loại frame usable/missing/partial/ambiguous. Frame mơ hồ, người cắt biên, liên kết yếu hoặc còn ứng viên gần xe chưa giải quyết không chứng nhận tổng số.

Mẫu số đồng thuận chỉ gồm frame usable. Vẫn cần ít nhất hai frame cách nhau 150 ms, đồng thuận 60%, khớp người một-một, không đứt chuỗi quá hai giây; giữ unknown khi có bằng chứng số người lớn hơn chưa giải quyết. Lưu riêng số frame có bằng chứng, số phiếu và tỷ lệ phủ quan sát. Không suy ra độ chính xác từ `countConf`.

## 4. Kết quả từng vòng

### Vòng đầu trên hai camera

Lượt thử 12 video đã dừng; chỉ có kết quả hai video camera trong các thư mục `attr-*`. Mỗi lượt hiệu năng lấy 40 frame ở 1 FPS. Bản lưu cuối `attr-final` có 101 track, 49 track xe máy, 6 track có số người, 5 track có người lái và 6 bản ghi người; chưa có kết luận màu áo, trạng thái mũ hoặc màu mũ. Baseline `attr-before` tắt nhánh thuộc tính; không diễn giải việc thiếu đầu ra thành độ chính xác 0%.

### Đối chứng Tracking camera 1, 0–20 giây

13 phương tiện và 46 quan sát đã kiểm tra bằng ảnh trên đoạn phát triển này.

| FPS mẫu | Frame | Cặp gộp nhầm trước → sau | Mảnh ID dư trước → sau |
|---|---:|---:|---:|
| 1 | 20 | 21 → 1 | 10 → 10 |
| 3 | 60 | 0 → 0 | 1 → 1 |
| 5 | 100 | 0 → 0 | 0 → 0 |

Một ID gộp nhiều xe tạo nhiều cặp sai. Mảnh dư là số ID của cùng phương tiện trừ một trên các quan sát đã kiểm tra. Đây không phải IDF1/HOTA, không phải đánh giá toàn video; 1 FPS vẫn còn một cặp ô tô trắng gần biên bị gộp. Các track đối chứng không phát sinh thêm mảnh tại các mốc đã kiểm tra.

### Chẩn đoán thuộc tính sau Tracking, trước crop gốc

| Chỉ số | 1 FPS, 20 frame | 3 FPS, 60 frame |
|---|---:|---:|
| Track xe máy ≥2 frame | 17 | 63 |
| Track có số người | 1 | 4 |
| Track có người lái | 0 | 4 |
| Bản ghi người | 1 | 4 |
| Có màu áo / trạng thái mũ / màu mũ | 0 / 0 / 0 | 0 / 0 / 0 |
| Vùng mã hóa CLIP | 35 | 91 |

Hai mức FPS có đầu ra Tracking khác nhau; không coi chênh lệch số track là chênh lệch số xe thật hoặc độ chính xác.

### Vòng crop gốc và thuộc tính độc lập, camera 1, 3 FPS

| Chỉ số | Trước | Sau rider-v2 |
|---|---:|---:|
| Track xe máy | 63 | 63 |
| Track có số người / người lái | 4 / 4 | 4 / 4 |
| Bản ghi người | 4 | 22 |
| Người có màu áo | 0 | 8 |
| Người có trạng thái mũ / màu mũ | 0 / 0 | 0 / 0 |
| Vùng áo / đầu mã hóa CLIP | 49 / 42 | 78 / 65 |
| Quan sát áo HSV chấp nhận | 23/49 | 48/78 |
| Quan sát áo CLIP chấp nhận | 7/49 | 20/78 |

Các hàng HSV/CLIP là số quan sát qua điều kiện nội bộ, không phải số dự đoán đúng. Kết quả áo cuối đã giữ unknown ở trường hợp áo hồng mà HSV nghiêng trắng nhưng CLIP lặp nhãn khác.

### Vòng đếm người mới và thử HSV chính, cùng camera 1, 3 FPS

| Chỉ số | Trước rider-v3 | Bản chốt |
|---|---:|---:|
| Track xe máy | 63 | 63 |
| Track có dự đoán số người | 4 | 16 |
| Bản ghi người | 22 | 22 |
| Người có dự đoán màu áo | 8 | 8 |
| Người có trạng thái mũ / màu mũ | 0 / 0 | 0 / 0 |

Giữ bốn dự đoán đếm cũ, thêm 12 dự đoán một người. 47 track còn unknown gồm 41 thiếu hai frame đủ bằng chứng, 3 có số người mâu thuẫn/lớn hơn và 3 không đủ ổn định liên kết/thời gian. Kết quả này chưa chứng minh không đếm thiếu hành khách.

Trên đúng cùng nhóm quan sát của 22 bản ghi người, HSV độc lập có 8 kết luận áo, CLIP độc lập 1, kết hợp 8, HSV chính thử nghiệm 8. Tập kết quả không giống nhau: CLIP bổ sung xanh lá ở bản ghi `6:0`; kết hợp từ chối trắng ở `36:0` do mâu thuẫn. Nhánh chọn lọc giữ cùng tám nhãn với kết hợp trên tập này. Chưa có nhãn chuẩn để xếp hạng độ chính xác các phương pháp.

## 5. Chi phí đã đo và giới hạn phép đo

### Hai camera, 40 frame 1 FPS, trung vị ba lượt cũ

| Chỉ số | Trước bật thuộc tính | Vòng thuộc tính đầu |
|---|---:|---:|
| Thời gian, giây | 171,02 | 238,35 |
| Khoảng ba lượt, giây | 162,48–230,91 | 144,20–249,61 |
| CPU, giây CPU | 316,62 | 430,65 |
| CPU, % một lõi | 185,13 | 180,68 |
| RSS đỉnh, MiB | 1.534,41 | 1.531,95 |
| Frame xử lý/giây | 0,234 | 0,168 |

Đo đọc ảnh, resize, JPEG, AI và tổng hợp sau warm-up; loại tải model, giải mã video gốc, mạng, DB và UI. Giới hạn container hai CPU, RAM 4 GiB. Dao động lớn và có dịch vụ nền; không quy toàn bộ chênh lệch cho thuộc tính. Đây là bản cũ, không phải hiệu năng bản chốt.

### Tracking trên detection dùng chung, một lượt mỗi cấu hình

| FPS mẫu | Detection dùng chung, giây | Tracking trước → sau, giây | CPU Tracking trước → sau, giây | RSS trước → sau, MiB | FPS xử lý riêng Tracking trước → sau |
|---|---:|---:|---:|---:|---:|
| 1 | 27,811 | 0,085 → 0,475 | 0,085 → 0,475 | 381,58 → 382,06 | 236,51 → 42,11 |
| 3 | 65,560 | 0,559 → 1,682 | 0,559 → 1,681 | 381,74 → 384,57 | 107,40 → 35,68 |
| 5 | 108,651 | 0,784 → 3,558 | 0,784 → 3,185 | 382,54 → 387,58 | 127,59 → 28,11 |

Tracking loại đọc ảnh; detection loại tải model và chuẩn bị JPEG. RSS gồm ảnh cache/thư viện của tiến trình Tracking, không gồm model AI. Không lấy FPS của bước Tracking làm FPS toàn hệ thống.

### Các lượt thuộc tính camera 1

| Phép đo | Trước, giây | Sau/thử nghiệm, giây | CPU trước → sau, giây CPU |
|---|---:|---:|---:|
| Chẩn đoán sau Tracking, 1 FPS | — | 11,665 | — → 22,812 |
| Chẩn đoán sau Tracking, 3 FPS | — | 16,461 | — → 32,166 |
| Rider-v2, crop gốc và thuộc tính độc lập, 3 FPS | 24,873 | 34,971 | 47,383 → 63,750 |
| HSV chính thử nghiệm, trung vị hai lượt, 3 FPS | 30,502 | 41,096 | 59,111 → 75,946* |

\* Hàng cuối là CPU riêng CLIP; các hàng trên là CPU của phần thuộc tính đã đo. Không so các cột khác ranh giới như cùng một phép đo. Các baseline cùng thuật toán được đo ở thời điểm khác nhau cũng dao động.

Rider-v2 đo một lượt liên kết/crop, mã hóa và tổng hợp; không gồm tải model/prompt hoặc đọc ghi ảnh. Quy tắc từ chối mâu thuẫn lặp lại được tổng hợp bổ sung từ điểm cache sau lượt mã hóa, thêm 0,060 giây đã lưu; không phải chạy lại toàn luồng.

Thử HSV chính giảm crop áo CLIP 78 → 73, giữ 65 crop đầu (tổng 143 → 138). Thứ tự đo trước/sau/sau/trước, CLIP có sẵn mã hóa lại crop chỉ để tính chi phí, quyết định dự đoán dùng điểm đã lưu. Hai lượt trước 27,983–33,021 giây; hai lượt thử 29,676–52,516 giây. CPU/RAM container giới hạn hai CPU/4 GiB. Chưa chứng minh tăng tốc, do đó nhánh này **không bật mặc định**.

Bản chốt giữ đủ 143 crop CLIP trên cache đã kiểm tra cùng cách đếm mới. Chưa đo lại hiệu năng toàn luồng sau chốt/dọn debug; không sử dụng thời gian lookup cache làm thời gian inference. Chi phí truyền thêm JPEG gốc qua mạng/Kafka cũng chưa được đo toàn luồng.

## 6. Lưu trữ, API, tìm kiếm và unknown

Luồng dữ liệu: frame gốc + frame detection → YOLO hiện có → ByteTrack/IdentityGuard → ghép người và ROI → HSV/CLIP → tổng hợp track → `tracks`/`track_riders` → API camelCase → tìm kiếm và chi tiết kết quả.

PostgreSQL lưu từng người ở một dòng, dữ liệu bổ sung trong JSON. Query màu áo và mũ của một mô tả cùng ràng buộc một người; hai mô tả phải khớp hai slot khác nhau. Không lọc bỏ nhãn chỉ vì ít mẫu. Truy vấn quan hệ giữa các xe cũng giữ điều kiện người thuộc đúng xe.

| Trạng thái | Ý nghĩa và hành vi |
|---|---|
| Chưa xử lý | Bản ghi cũ thiếu `riderStatus`; không tự xem là không có người/không đội mũ. |
| `not_applicable` | Thuộc tính không áp dụng; phân biệt với thiếu bằng chứng. |
| Số người unknown, có áo/mũ | Vẫn lưu, lọc và hiển thị thuộc tính riêng của người liên kết đủ tin cậy. |
| Vai trò unknown | Không tự gán người lái hoặc vị trí; có thể tìm người không chỉ định vai trò. |
| `helmetStatus=unknown` | Thiếu bằng chứng về đội mũ; không đồng nghĩa `no_helmet`. |
| `no_helmet` | Có bằng chứng không đội mũ; màu mũ không áp dụng. |
| Có mũ, màu mũ unknown | Truy vấn màu mũ unknown chỉ khớp người đã xác nhận có mũ. |

Trong lượt chốt chỉ sửa hợp đồng/tích hợp và dọn instrumentation:

1. `repositories/riders.py` lưu cả `countEvidence` và `countReason` vào JSON hiện có; API thêm `riderEvidence` tùy chọn. Không cần cột DB mới cho phần bổ sung này.
2. Bộ lọc danh sách màu gồm cả giá trị cụ thể và unknown khớp cả giá trị lẫn NULL; giữ ràng buộc cùng người/khác người.
3. Giao diện giữ thông tin thuộc tính của track khi video không có URL phát; không buộc khả năng xem metadata phụ thuộc phát video.
4. `retain_diagnostics=False` mặc định, không giữ điểm thô/tham chiếu người của batch trước trong encoder. Script thực nghiệm bật riêng để giữ bằng chứng. Không đổi dự đoán, prompt, thuật toán hoặc ngưỡng.
5. Công cụ `attribute_eval/predict.py` và backfill chuyển tiếp JPEG gốc thay vì bỏ mất trường này khi gọi AI. Chỉ sửa payload; không chạy lại dự đoán hoặc cập nhật dữ liệu cũ trong lượt chốt.

## 7. Kiểm thử và giới hạn còn lại

Lượt rà soát cuối chỉ dùng unit/integration test với array, JSON, SQLite và AI/HTTP giả; không xử lý lại video hay chạy dự đoán trên dataset, không gọi YOLO/CLIP thật. Spark dùng image hiện có, local một worker, không mạng/Kafka/AI.

| Kiểm tra trong lượt chốt | Kết quả |
|---|---:|
| Backend thuộc tính, DB/API, unknown, màu hiếm, hợp đồng frame và scorer | 73 đạt; bỏ chọn một test đọc video |
| Tracking trên dữ liệu tổng hợp | 8 đạt |
| Điều kiện thuộc tính người trong truy vấn quan hệ | 1 đạt |
| Frontend chi tiết thuộc tính và hợp đồng dịch vụ | 10 đạt |
| Spark JSON cũ/mới và chuyển tiếp HTTP giả | 2 đạt |
| TypeScript | Đạt |

Các test backend bao gồm kiểm tra scorer từ chối nhãn chưa hoàn tất và phân biệt coverage/accuracy. Kiểm tra hash/AST xác nhận Tracking, tổng hợp rider-v3, ROI, HSV, phân loại, chọn ảnh và nhánh mũ giữ nguyên. Các CSV nhãn và tệp kết quả chính được kiểm tra không thay đổi. Không chạy migration lên DB thật hoặc smoke test Kafka toàn hệ thống trong lượt này; chưa đánh giá tải thực tế Streaming.

Giới hạn chính:

- Đoạn phát triển camera 1 ngắn, không phải tập kiểm thử độc lập. Kiểm tra Tracking bằng ảnh chỉ có 13 phương tiện/46 quan sát; vẫn có lỗi ở 1 FPS.
- ROI đầu còn ít pixel; cả trạng thái và màu mũ chưa có kết luận cuối trên đoạn 3 FPS. Không suy ra rằng các xe đều không đội mũ.
- Vùng áo có thể lẫn da/tay; áo sáng có thể bị gọi bạc/xám. Không khẳng định tám màu áo đều đúng.
- Hai frame nhất quán không chứng minh thấy đủ mọi hành khách. Tăng số kết luận đếm chưa chứng minh tăng độ chính xác.
- Một người có thể có thuộc tính nhưng chưa có vai trò/vị trí. Không suy đoán danh tính cá nhân hoặc ghép màu giữa các người.
- Chưa có đủ nhãn chuẩn để tính accuracy, precision/recall/F1 hoặc chất lượng tìm kiếm chính thức. Hiệu năng bản chốt và chi phí truyền ảnh gốc chưa được đo lại.

## 8. Phân biệt số dự đoán, độ phủ và độ chính xác

Các bảng camera 1 báo số track/bản ghi/quan sát có dự đoán trên đầu ra mô hình. Mẫu số này khác số mẫu ground truth hợp lệ. Không gọi 16/63 là độ chính xác đếm hoặc 8/22 là độ chính xác áo. `countEvidence.coverage` chỉ là tỷ lệ frame đủ bằng chứng trong lịch sử; confidence là điểm nội bộ, chưa hiệu chuẩn thành xác suất đúng.

Khi có nhãn chuẩn, scorer dùng từng thuộc tính riêng:

- `valid`: số nhãn chuẩn khác rỗng/unknown, gồm cả lớp ít mẫu.
- `coverage = số có dự đoán / valid`.
- `accuracy = số đúng / valid`; bỏ sót và unknown chưa được tính đúng.
- `accuracyCovered = số đúng / số có dự đoán`; phải đọc cùng coverage.
- Có thêm số bỏ sót, tỷ lệ unknown, ma trận nhầm lẫn, support/precision/recall/F1 từng lớp, macro và trung bình có trọng số.
- Không có nhãn hợp lệ thì metric là null, không phải 0% hay 100%.

Ở bản xuất `current-329samples` đã kiểm tra: A có 325 done và 4 rejected; B có 329 pending; `final_annotations.csv` có 0 dòng dữ liệu. Vì vậy chưa có điểm chính thức.

## 9. Đánh giá chính thức khi có final_annotations.csv

Các bước dưới đây dành cho lần đánh giá được cho phép sau này, **chưa chạy trong lượt chốt**.

1. Hoàn thành A/B và phân xử mọi bất đồng trên đúng lô hiện có; xuất cùng bộ `annotations_A.csv`, `annotations_B.csv`, `adjudication.csv`, `final_annotations.csv`. Không sửa nhãn dựa vào dự đoán để tăng điểm.
2. Khóa phiên bản mã, model, FPS và cấu hình. Chuẩn bị thư mục prediction tương thích gồm `run.json`, `tracks.json`; có `texts.json` nếu chấm tìm kiếm. Tập video trong `run.json` phải khớp toàn bộ `batch.json`. Các kết quả hiện có của hai camera/20 giây không thay cho dự đoán đủ lô 329 mẫu. Nếu thiếu dự đoán thì cần một lượt sinh dự đoán được cho phép riêng; xem `scripts/attribute_eval/README.md`.
3. Kiểm tra truy vấn trong `queries.yaml` có đáp án `expected` hoặc danh sách `relevant_ids` đầy đủ. Các ID này là `sample_id` của nhãn chuẩn; không suy diễn liên quan từ màu/ID dự đoán.
4. Từ thư mục gốc, thay `$riderPredictionDir` bằng thư mục prediction tương thích đã chuẩn bị và dùng đường dẫn output mới:

```powershell
$riderLabelsDir = 'tools/annotation/exports/current-329samples'
$riderPredictionDir = 'performance_logs/official-predictions'
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/evaluate.py --batch tools/annotation/data/batch.json --export $riderLabelsDir --predictions $riderPredictionDir --queries backend/scripts/attribute_eval/queries.yaml --output performance_logs/official-rider-report.json
```

`official-predictions` là tên thư mục minh họa, không khẳng định đã có dự đoán đủ lô. Bỏ `--queries` nếu chỉ chấm thuộc tính. Scorer không gọi model, từ chối nhãn thiếu/trùng/chưa phân xử, sai nguồn hoặc corpus video không đầy đủ; không ghi đè output đã tồn tại.

Scorer ghép một-một theo video, thời gian và IoU tối thiểu 0,5; không dùng lớp/màu/ID dự đoán làm đáp án ghép. Kiểm tra `mapping`, `matched`, `valid` trước khi diễn giải điểm. Đánh giá người theo `riderIndex` tương ứng vị trí quy ước trên nhãn; người chưa xác định vị trí không tự được gán bằng cách so màu với ground truth. Đây là giới hạn cần nêu khi đọc các cột theo vị trí.

Kết quả thuộc tính gồm loại/màu xe, hướng, chuyển động, số người, áo, trạng thái và màu mũ, cả tổng hợp lẫn vị trí 1–6. Nếu chấm riêng HSV/CLIP/kết hợp cho áo, dùng các artifact dự đoán riêng trên cùng quan sát và cùng cách ghép; không chọn phương án bằng đáp án của tập kiểm thử. Không nhầm phép thử màu xe trên khung tham chiếu với accuracy màu áo.

Chấm tìm kiếm riêng bằng P@5/10, R@5/10, MRR, mAP trên truy vấn có ground truth hợp lệ, đọc cùng số truy vấn và trạng thái chưa được phán định. `--regions` chỉ là phép thử màu trên khung tham chiếu, báo riêng `referenceBoxColors`; không dùng để thay dự đoán toàn luồng.

## 10. Tệp thay đổi và nguồn bằng chứng

| Nhóm | Tệp chính |
|---|---|
| Tracking | `trafficlens/ai/tracking_guard.py`, `scripts/aifix/aifix_overlay/patches.py` |
| Nhận diện/tổng hợp người | `trafficlens/ai/riders.py`, `trafficlens/pipeline/riders.py`, `trafficlens/ai/engine.py`, `trafficlens/pipeline/aggregation.py` |
| Ảnh gốc Offline/Streaming | `trafficlens/pipeline/images.py`, `trafficlens/pipeline/messages.py`, `trafficlens/pipeline/processor.py`, `trafficlens/services/offline.py`, `trafficlens/simulator/player.py`, `spark/stream_job.py`, `trafficlens/ai/main.py` |
| DB/API/tìm kiếm | `trafficlens/db/models.py`, `trafficlens/repositories/riders.py`, `trafficlens/repositories/tracks.py`, `trafficlens/schemas/state.py`, `trafficlens/services/results.py`, `trafficlens/services/search_service.py`, `trafficlens/nlq/riders.py`, parser và tích hợp dualbranch |
| Giao diện | `src/components/search/AttributeBuilder.tsx`, `src/components/search/RiderDetails.tsx`, `src/components/search/QueryInsight.tsx`, `src/pages/ResultPage.tsx`, kiểu dữ liệu/nhãn tương ứng |
| Đánh giá | `scripts/tracking_eval/`, `scripts/attribute_eval/`, các test rider/integration/Spark và frontend liên quan |

Đường dẫn backend trong bảng tính từ `backend/`; đường dẫn frontend tính từ gốc dự án. Không đụng đến notebook gán nhãn đang có. Giữ script thực nghiệm, snapshot, log, ảnh và dữ liệu nhãn; chưa commit.

Nguồn số liệu và ảnh có sẵn:

- [Hiệu năng trước](../../performance_logs/attr-before/run.json), [vòng thuộc tính đầu](../../performance_logs/attr-final/run.json).
- [Tracking và chi phí](../../performance_logs/tracking-camera1-20s/RESULTS.md), [đối chiếu ảnh](../../performance_logs/tracking-camera1-20s/before-after.png), [kiểm tra phân mảnh](../../performance_logs/tracking-camera1-20s/fragmentation-controls.png).
- [Chẩn đoán sau Tracking 1/3 FPS](../../performance_logs/rider-after-tracking/summary.json).
- [Crop gốc/thuộc tính độc lập](../../performance_logs/rider-v2-camera1-3fps/RESULTS.md), [ảnh tám quan sát](../../performance_logs/rider-v2-camera1-3fps/before-after.png).
- [Đếm mới và thử HSV](../../performance_logs/rider-v3-camera1-3fps/RESULTS.md), [từng track](../../performance_logs/rider-v3-camera1-3fps/count-by-track.csv), [từng người](../../performance_logs/rider-v3-camera1-3fps/method-by-person.csv), [chi phí đo thật](../../performance_logs/rider-v3-camera1-3fps/measured-comparison.json), [mặc định đã xác minh bằng cache](../../performance_logs/rider-v3-camera1-3fps/deployed-replay.json).
- [Kiểm tra bất biến và nhãn không đổi](../../performance_logs/rider-final-review/invariants.json), [test backend](../../performance_logs/rider-final-review/backend-tests-native-final.txt), [test frontend](../../performance_logs/rider-final-review/frontend-tests.txt), [test Spark](../../performance_logs/rider-final-review/spark-final-stderr.txt).

Số liệu ở từng nguồn giữ nguyên ranh giới đo và phiên bản của lần thực nghiệm đó. Việc dọn debug trong lượt chốt không tạo ra một kết quả benchmark mới.
