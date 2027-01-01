# Tổng kết công việc và đề xuất bàn giao — 01/01/2027

Tài liệu tổng hợp từ lịch sử Git, thay đổi trong working tree, báo cáo và kết quả thử nghiệm đang có trên máy. Các con số đánh giá bên dưới được đọc từ bằng chứng đã lưu; lượt tổng kết này không chạy lại video hoặc huấn luyện mô hình. Các mốc cũ là lịch sử của nhánh, không dùng lịch sử Git để quy toàn bộ đóng góp cho một người.

## 1. Trạng thái Git tại lúc bắt đầu rà soát

- Nhánh: `feat/dataset-labeling`.
- HEAD ban đầu: `5a433f82`. Khi chuẩn bị push đã fetch và phát hiện remote có thêm `23eefce0` (bỏ giới hạn dung lượng tải video); bản bàn giao giữ lại thay đổi này.
- Khi bắt đầu rà soát: **59 file đã sửa và 148 file mới chưa được theo dõi**, tổng 207 file. `git diff --stat` chỉ tính 59 file đã sửa: 1.187 dòng thêm, 165 dòng xóa. File tổng kết này được tạo sau mốc đếm đó.
- Lượt tổng kết đầu tiên chưa stage/commit/push. Sau khi người dùng yêu cầu đưa lên GitHub, tiến hành commit theo bốn nhóm ở mục 5 trên cùng nhánh.
- Các cải tiến trình bày từ mục 3 trở đi chưa có trong commit gốc `5a433f82`; người nhận cần pull bản bàn giao và tải hai gói dữ liệu LFS.

## 2. Các mốc đã nằm trong lịch sử nhánh

| Commit | Kết quả đã có |
|---|---|
| `f233204a` | Tích hợp ghi hiệu năng vào pipeline bền vững. |
| `492e88c6` | Công cụ đánh giá UA-DETRAC và chẩn đoán Re-ID. |
| `19a4fa42` | Overlay ViCLIP-OT và aifix. |
| `fc954c30` | Tìm kiếm cặp đối tượng và sửa Offline bị kẹt. |
| `fa328dde` | Tách xử lý Offline khỏi Spark streaming, bổ sung giao diện định dạng đối tượng video. |
| `eb2077f0`, `f22e9836` | Lọc màu, phân biệt xe máy/người lái, sửa việc theo dõi từ đầu video và một đối tượng. |
| `dda8d74f` | Công cụ và quy trình tạo/gán nhãn dataset. |
| `5a433f82` | Gói gán nhãn **329 mẫu / 12 video**, chia sẻ qua Git LFS. |

Nhánh remote đang lưu đã chứa gói `tools/annotation/exports/TrafficLens-B-329samples.zip` khoảng 975 MiB. Đây là bộ dữ liệu để người B gán nhãn, không phải bản sao nhãn phân xử mới nhất hoặc tập huấn luyện 467 mẫu.

## 3. Phần đã làm thêm nhưng chưa commit

### 3.1. Quy trình dữ liệu và gán nhãn

- Có giao diện A/B, đối chiếu bất đồng, sửa nhãn/khung cuối và ghi lý do phân xử.
- Bổ sung xem chuyển động quanh mốc ±2 giây, bước frame, tua theo thời gian, trở về khung gốc trước khi sửa box và mở lại quyết định đã lưu.
- Bổ sung xuất riêng nhãn đã xác nhận, điều chỉnh trạng thái duyệt và kiểm thử nhập/xuất/giao diện.
- Lô đánh giá cũ có **329 mẫu**, đã phân xử **241 mẫu bất đồng**, giữ **326 mẫu hợp lệ**. Đây là số liệu của lô đánh giá, không phải số mẫu học màu mới.
- Có lô học mới **283 mẫu từ 3 video** và thí nghiệm bổ sung **184 ô tô UA-DETRAC**, tạo tổng **467 mẫu học từ 11 video**.
- Tập kiểm thử màu mới giữ riêng **109 mẫu từ 4 video**; ghép được 100 quỹ đạo, có 107 nhãn màu xe hợp lệ.

Mã chính: `tools/annotation/`, `tools/annotation/scan_training_clips.py`.

### 3.2. Đánh giá detector có nhãn và bằng chứng

- Có công cụ chuẩn bị ảnh/video/XML, duyệt box, đánh giá detector, tính lại điểm từ cache và kiểm tra nhãn.
- Đã so YOLOv8n ở đầu vào 640 và 960 trên cùng đoạn đợt 3.
- Theo **nhãn v2 đã sửa**, mAP50 bốn lớp tăng **75,07% → 86,29%** trên 20 ảnh phát triển. Không dùng bảng nhãn cũ 74,02% → 85,72% làm điểm hiện hành.
- Thời gian predict gốc: **153,18 → 292,76 ms/ảnh**, khoảng 1,91 lần; không phải tốc độ toàn hệ thống. Truck có giảm điểm, nên không kết luận mọi lớp cùng cải thiện.
- Có đánh giá car/bus trên hai chuỗi UA-DETRAC cục bộ và điều tra vấn đề bus/độ đầy đủ của XML.

Mã: `backend/scripts/detector_eval/`. Báo cáo hiện hành cho đợt 3: [cập nhật nhãn v2](cap-nhat-nhan-dot3-car002.md).

### 3.3. Tracking vòng 4 và chế độ chạy accuracy

- `IdentityGuard` giảm việc nhiều xe dùng chung danh tính, kiểm tra chuyển động/ngoại hình/nhóm phương tiện cả khi ByteTrack giữ nguyên ID nội bộ.
- Lọc box xe bốn bánh trùng khác lớp trước tracking.
- Detection yếu từ 0,10 đến dưới 0,25 chỉ được phục hồi xe hai bánh đã có lịch sử phù hợp; không dùng để sinh track mới.
- Giữ ID khi detector đổi box toàn xe sang box phần đầu xe trong điều kiện chuyển động/ngoại hình phù hợp.
- Có profile chạy `npm run dev:offline:accuracy`: **5 FPS, YOLOv8n 960, confidence 0,10**, kèm đồng bộ FPS khi tạo lượt Offline trong chế độ tương ứng.

| Đoạn phát triển | IDF1 vòng 3 → vòng 4 | HOTA vòng 3 → vòng 4 | Đổi ID |
|---|---:|---:|---:|
| Đợt 3, 1:00–1:20 | 69,64% → **72,58%** | 53,19% → **54,84%** | 11 → **9** |
| Đợt 3, 1:20–1:40 | 67,58% → **71,11%** | 53,60% → **55,45%** | 7 → **4** |

Hai đoạn đã được dùng phát triển; không gọi chúng là holdout độc lập và không lấy trung bình hai dòng làm điểm toàn video. Trên hai chuỗi UA-DETRAC bổ sung, vòng 3/vòng 4 bằng nhau ở scope car/bus: **IDF1 85,25%, HOTA 67,37%, 3 đổi ID**. Bus riêng vẫn yếu, IDF1 34,78% với chỉ một xe GT.

Mã: `tracking_guard.py`, `tracking_inputs.py`, overlay aifix và `backend/scripts/tracking_eval/`. Chi tiết: [vòng 4](cai-tien-bytetrack-dot3-vong4.md), [đối chiếu UA](doi-chieu-bytetrack-ua-v3-v4.md).

### 3.4. Thuộc tính người đi xe xuyên suốt pipeline

- Ghép người với xe, tổng hợp số người, vai trò, màu áo, tình trạng mũ và màu mũ theo nhiều quan sát.
- Chuyển crop sang ảnh nguồn gốc khi có; trường `source_jpeg_b64` được truyền qua Offline/simulator/Spark/worker.
- Cho phép lưu màu áo khi số người hoặc vai trò còn chưa xác định; không coi frame thiếu người là phiếu 0 người.
- Mở rộng PostgreSQL với cột thuộc tính, bảng `track_riders`, checkpoint/payload và bộ lọc tìm kiếm theo từng người.
- Có công cụ backfill thuộc tính cho lượt Offline cũ và cơ chế sửa phần đồng bộ ghi dở.
- Frontend có chi tiết người đi xe, hiển thị rõ chưa xử lý/không áp dụng/không xác định và bộ dựng câu tìm kiếm theo thuộc tính.

Đã có luồng chức năng và kiểm thử; độ chính xác đếm người, áo/mũ còn hạn chế. Màu mũ dự đoán ngoại tuyến không đồng nghĩa dịch vụ đã nhận được tình trạng đội mũ: runtime chỉ gán màu mũ khi có bằng chứng `helmet` độc lập.

Mã: `ai/riders.py`, `pipeline/riders.py`, `repositories/riders.py`, `nlq/riders.py`, schema/model/search và các thành phần `RiderDetails`, `AttributeBuilder`. Báo cáo [tracking và người trên xe](bao-cao-tracking-thuoc-tinh-nguoi.md) là mốc lịch sử trước các thử nghiệm màu mới.

### 3.5. Mô hình màu đã đóng gói để chạy trong dịch vụ

- Bộ màu đang được chọn trong source: **`segmented-467-shirt-fusion-v1`**.
- Có head ô tô, xe máy, màu áo, màu mũ và vùng thân; kết hợp vùng phân đoạn và vùng áo theo tư thế.
- Source và trọng số nằm trọn trong `backend/trafficlens/ai/track_colors/`; chạy suy luận không phụ thuộc thư mục báo cáo hoặc SQLite gán nhãn.
- Bộ assets gồm 5 file `.npz`, `seg.pt`, `pose.pt`, `manifest.json`, tổng khoảng **16,4 MiB**. Các file này hiện chưa được Git theo dõi, cần bàn giao cùng code.
- Có manifest/hash, thông tin phiên bản và lỗi tại health check, cờ tắt `TL_TRAINED_COLORS=false`, đường dự phòng CLIP/HSV.

| Kết quả ngoại tuyến trên tập test mới | Đúng / hợp lệ | Tỷ lệ |
|---|---:|---:|
| Màu xe chấm riêng từng màu | 71/107 | **66,36%** |
| Màu xe chấp nhận trắng/bạc thay nhau | 77/107 | **71,96%** |
| Màu ô tô | 37/55 | 67,27% |
| Màu xe máy | 33/49 | 67,35% |
| Màu áo sau kết hợp vùng thân | 31/54 | **57,41%** |
| Màu mũ, khi có nhãn màu xác định | 31/50 | **62,00%** |

Thiếu dự đoán vẫn tính trong mẫu số. Trắng/bạc thay nhau là cách chấm bổ sung, không phải sửa dự đoán hoặc nhập hai nhãn làm một. Xe bạc chỉ đúng 2/7, xe xám 0/3. Test video tách khỏi train nhưng đã được dùng đánh giá nhiều lần; bản cải tiến áo được giữ sau khi đã xem điểm test.

Đã có kiểm tra tích hợp: 205 dự đoán trùng khi dùng cùng đặc trưng; 3 đoạn API/16 frame có 16 quỹ đạo dùng màu sơn mới và 3 quỹ đạo dùng màu áo mới. **Chưa có điểm chính xác toàn luồng sau tích hợp**; không gán trực tiếp bảng ngoại tuyến trên cho dữ liệu đã lập chỉ mục trong app. Chi phí CPU tăng vì thêm segmentation/pose.

Nguồn số liệu: `performance_logs/segmented-colors-467-test109/bao-cao.md`, `performance_logs/neutral-shirt-467-test109/bao-cao.md` và [hướng dẫn tích hợp](tich-hop-mau-467.md).

### 3.6. Tra cứu, phát video và khả năng kiểm tra lỗi

- Người dùng chọn loại đối tượng khi tìm bằng ảnh nếu AI nhận nhầm; lựa chọn đi qua API và lịch sử tìm kiếm.
- Bộ dựng truy vấn giúp chọn loại xe, màu, hướng, số người và thuộc tính từng người.
- Có mục **Vùng đo màu xe**, xem ảnh/vùng đã dùng, phiếu màu và bấm mốc để tua video; API tải ảnh theo yêu cầu.
- Bổ sung xử lý khung phát lại cho xe máy đứng yên bị xe khác che, tránh ảnh đại diện neo vào xe che khuất.
- Có logic nối các detection đã quan sát trước/sau một khoảng optical flow thất bại ngắn ở xe hai bánh; cần kiểm tra tiếp trên cảnh mới.
- Hai trang `performance_logs/diagnose-c03/xem-vung-mau.html` và `qua-bien-bao.html` hỗ trợ xem bằng chứng màu/ID quanh biển báo. Đây là artifact chẩn đoán cục bộ, chưa nằm trên Git và không phải một tính năng trang mới của ứng dụng.

## 4. Các kết quả cũ không được trộn với bản mới

- `reviewed-attributes-283/bao-cao.md`: 283 train, **326 test**, thí nghiệm lịch sử. Màu xe 30,94% không phải điểm hiện tại của bộ 467.
- `reviewed-attributes-283-test109/bao-cao.md`: 283 train, **109 test**; là một mốc so sánh khác, màu xe 37,38%.
- `reviewed-attributes-500-test109/`: có `KHONG-SU-DUNG.md`, không dùng trong báo cáo hiện tại.
- `attributes-final-20270101/official-report/`: baseline toàn luồng cũ, 12 video/2.185 frame, loại xe 303/326, màu 100/320, hướng 207/325. Không so trực tiếp các phần trăm này với 109 test mới để tuyên bố tăng điểm.
- Kết quả tìm kiếm đã lưu của baseline cũ: Precision@5 22,22%, Recall@5 20,22%, MRR 0,5000. Chưa có phép đo tìm kiếm mới sau tích hợp bộ màu 467.
- README một số thư mục có các đoạn lịch sử nối tiếp nhau. Khi chọn cấu hình hiện hành, ưu tiên manifest runtime, profile accuracy và các báo cáo cuối đã chỉ ra ở tài liệu này.

## 5. Nên commit/push những gì?

Tổ chức thành ba commit mã nguồn và **một commit dữ liệu train/test cùng bằng chứng**. Người nhận cần nhìn được ảnh, nhãn, cách chia tập và dự đoán để truy được nguồn của các con số. Các nhóm này được dùng khi thực hiện yêu cầu commit/push; các lệnh bên dưới được giữ làm hướng dẫn tham khảo.

| Nhóm | Đường dẫn nên đưa vào | Commit gợi ý |
|---|---|---|
| 1. Công cụ nhãn | `tools/annotation/` gồm code/static/tests và `scan_training_clips.py`; Git tiếp tục bỏ qua data/work/SQLite | `feat(annotation): improve adjudication and reviewed-label export` |
| 2. Ứng dụng và AI | `backend/trafficlens/`, `backend/tests/`, `backend/spark/stream_job.py`, `backend/scripts/aifix/`, `backend/scripts/dualbranch/`, toàn bộ thay đổi `src/`, `scripts/dev-all.mjs`, `package.json`, ba file Compose thay đổi/mới | `feat: integrate tracking v4 rider attributes and trained colors` |
| 3. Đánh giá và bàn giao | `backend/scripts/detector_eval/`, `tracking_eval/`, `attribute_eval/`, toàn bộ thay đổi `backend/docs/` | `feat(eval): add detection tracking and attribute evaluation reports` |
| 4. Dữ liệu và nguồn số liệu | `datasets/attributes-467-109/`: JSON/CSV/manifest trong Git thường; `images.zip`, `support.zip` qua Git LFS | `data: publish frozen 467-train 109-test dataset and evidence` |

Nhóm 2 có nhiều thay đổi phụ thuộc nhau giữa schema, worker, API, tests và frontend. Nên giữ cùng một commit để người nhận có một trạng thái chạy đủ luồng. Muốn chia nhỏ hơn cần tách hunk và kiểm tra từng commit, không chỉ chia theo frontend/backend. Đặc biệt không quên các module mới và thư mục **`track_colors/assets/`**.

```powershell
# Nhóm 1
git add -- tools/annotation
git diff --cached --stat
# git commit -m "feat(annotation): improve adjudication and reviewed-label export"

# Nhóm 2, sau khi commit xong nhóm 1
git add -- backend/trafficlens backend/tests backend/spark/stream_job.py backend/scripts/aifix backend/scripts/dualbranch src scripts/dev-all.mjs package.json docker-compose.yml docker-compose.offline.yml docker-compose.tracking-accuracy.yml
git diff --cached --stat
# git commit -m "feat: integrate tracking v4 rider attributes and trained colors"

# Nhóm 3, sau khi commit xong nhóm 2
git add -- backend/scripts/detector_eval backend/scripts/tracking_eval backend/scripts/attribute_eval backend/docs
git diff --cached --stat
# git commit -m "feat(eval): add detection tracking and attribute evaluation reports"

# Nhóm 4: .gitattributes trong thư mục đã chỉ định hai ZIP dùng LFS
git add -- datasets/attributes-467-109
git diff --cached --stat
git lfs status
# git commit -m "data: publish frozen 467-train 109-test dataset and evidence"

# Sau khi kiểm tra và chốt các commit cần chia sẻ
# git push origin feat/dataset-labeling
```

`dataset-labeling-v-more.ipynb` là notebook mới chưa theo dõi: kiểm tra nội dung/output và mục đích sử dụng trước khi đưa vào commit dữ liệu/công cụ riêng. `đợt 3.mp4` khoảng 21,3 MiB: ưu tiên chia sẻ như dữ liệu qua LFS hoặc kho riêng kèm checksum nếu người nhận cần tái hiện. Không dùng `git add .` vì hai file này cũng sẽ được thêm.

## 6. Dữ liệu train/test và bằng chứng phải đi cùng bản bàn giao

Đã bổ sung [gói dữ liệu 467/109](../../datasets/attributes-467-109/README.md) tại `datasets/attributes-467-109/`, nằm ngoài các thư mục đang bị ignore. Bộ này cho phép đối chiếu trực tiếp số liệu màu hiện hành với đầu vào đã dùng.

- `train.json`, `test.json`, `split.json`: giữ nguyên nhãn và split của lượt được chọn, **467 train / 109 test**, tách video giữa train và test.
- `samples.csv`, `videos.json`, `provenance.json`: bảng 576 mẫu, nguồn batch/video, quy mô từng video và giới hạn phép đo.
- `observations.csv`, `image-index.json`: nối sample → frame → box → ảnh → SHA-256; phân biệt ảnh dùng cho mô hình và ảnh tham chiếu nhãn.
- `images.zip`: **3.548 ảnh, khoảng 706,5 MiB**, gồm 3.435 ảnh frame đã dùng trích đặc trưng cộng các ảnh tham chiếu nhãn còn thiếu. Giữ cả chín mẫu test không ghép được track để không làm đẹp mẫu số.
- `support.zip`: **270 tệp, khoảng 36,8 MiB**, gồm batch, nhãn A/B/phân xử, geometry, đặc trưng đã trích, trọng số/config/kiểm tra chéo, dự đoán và snapshot mã đánh giá có chọn lọc. Hai ZIP có tổng dung lượng chốt khoảng **743,3 MiB**.
- `evidence/segmented/` và `evidence/shirt-only/`: bảng điểm, dự đoán từng mẫu và báo cáo cho hai bước tạo bản cuối.
- `manifest.json`, `support-index.json`, `runtime-manifest.json`: kiểm tra tính toàn vẹn và liên hệ với phiên bản màu đã đóng gói vào ứng dụng.

Hai ZIP dùng **Git LFS** qua `.gitattributes` ngay trong thư mục bộ dữ liệu. JSON/CSV/Markdown nằm trong Git thường để bạn khác xem nguồn số liệu và review diff trên GitHub. Gói không đóng toàn bộ thư mục thí nghiệm hoặc dữ liệu máy đang chạy.

Lệnh tải và xác minh sau khi pull:

```powershell
git lfs pull --include="datasets/attributes-467-109/images.zip,datasets/attributes-467-109/support.zip"
python backend/scripts/attribute_eval/package_dataset.py verify --archives
```

Lệnh xác minh chỉ cần Python standard library: kiểm tra hash, split, đủ mẫu và tính lại bảng thuộc tính từ nhãn + dự đoán đã lưu. Để khôi phục các đầu vào đã đóng gói vào đúng đường dẫn repo, dùng `python backend/scripts/attribute_eval/package_dataset.py restore`; lệnh từ chối ghi đè file có nội dung khác.

Phạm vi bộ ảnh là **467/109**, không phải mọi ảnh/video của mọi benchmark cũ. Các export 326 mẫu trong ZIP dùng truy nguồn nhãn, còn video gốc và phần dữ liệu riêng cho detector/tracking bên dưới vẫn cần gói bổ sung nếu muốn chạy lại toàn bộ số liệu lịch sử.

`.gitignore` bỏ qua `performance_logs/*`, `backend/data/`, `tools/annotation/data/`, `tools/annotation/work/`, SQLite và hầu hết exports. Push code không tự gửi nhãn cuối, ảnh nguồn, dự đoán hoặc dữ liệu Docker.

| Người nhận muốn làm gì? | Cần thêm những gì? |
|---|---|
| Chạy app, phân tích video mới | Code + assets runtime + cài dependency/image; lần đầu có thể cần tải/cache YOLO/CLIP theo README. Không cần cả kho thí nghiệm màu để suy luận. |
| Chấm lại baseline 326 mẫu | `tools/annotation/data/` đúng batch/ảnh, `performance_logs/current-eval-20261231/final-export/`, XML/ảnh UA liên quan, dự đoán và protocol của lượt được chọn. |
| Tiếp tục học màu 467 | Hai lô nhãn/ảnh `performance_logs/new-training-clips/`, `new-video-e891d3ba/`, nhãn phân xử UA; giữ `train.json`, `test.json`, `split.json`, model/training/validation và đặc trưng của các lượt phụ thuộc. |
| Kiểm tra lại kết quả màu cuối | `segmented-colors-467-test109/` và `neutral-shirt-467-test109/shirt-only/`, các CSV/JSON xác minh, ảnh/đặc trưng và code phiên bản tương ứng. |
| Chấm lại tracking đợt 3/UA | Nhãn cuối, cache detection, protocol, source snapshot, metrics/audit trong `backend/data/detection-labeling/` và `backend/data/bytetrack-ua-v3-v4-20261231/`; video/JPG/XML nguồn. |
| Xem lại lỗi CAM-03 | Các trang HTML/JSON/ảnh/video phụ thuộc trong `performance_logs/diagnose-c03/`; kiểm tra link trước khi gửi một file HTML riêng. |

Gói 467/109 ở trên là phần dữ liệu đề xuất đưa lên cùng code. Khi cần bổ sung benchmark detector/tracking hoặc video gốc, tiếp tục dùng gói riêng có README và manifest/checksum. Không force-add toàn bộ `performance_logs` hoặc `backend/data`.

Giữ `.env.local`, môi trường `.venv`, `node_modules`, `dist`, cache trình duyệt, file tạm và log chạy thử ở máy. DB/Object Storage/Qdrant/volume Docker không nằm trong commit; chỉ cần chuyển chúng nếu muốn bạn của bạn tiếp tục đúng trạng thái dữ liệu trong app thay vì xử lý video mới.

## 7. Kiểm tra thực hiện trong lượt tổng kết

| Kiểm tra | Kết quả |
|---|---|
| `npm run build` | Qua: TypeScript + Vite production build. |
| `npm test` | **47/47 test qua**, 6 file. |
| `python -m unittest test_tool -q` tại `tools/annotation` | **18/18 test qua** bằng Python của backend. |
| Test evaluator: tracking manual/holdout, detector metrics/label frames, attribute evaluate/current search | **34/34 test qua**. |
| Backend trước commit (`backend/tests`) | **275 qua, 5 bỏ qua, 2 lỗi**: cả hai lỗi thuộc fixture dùng `cv2.imwrite` với đường dẫn có dấu trên Windows. |
| Kiểm tra sau sửa fixture/mock | **31/31 test qua** khi chạy lại `test_rider_integration.py` và `test_attribute_improvements.py`. Đã sửa mock nhận keyword `bike`; fixture ảnh dùng `imencode` + NumPy `tofile` để hỗ trợ đường dẫn tiếng Việt. Không thay đổi thuật toán sản phẩm. |
| Overlay aifix trước commit | **125/125 test qua**, chạy riêng để tránh trùng tên module test với dualbranch. |
| Overlay dualbranch trước commit | **57/57 test qua**, chạy riêng sau aifix. |
| Gói dữ liệu 467/109 | **Qua**: hash tất cả tệp và từng thành viên ZIP, đủ 576 mẫu/567 quỹ đạo có quan sát, video train/test tách biệt và toàn bộ bảng điểm thuộc tính của hai bản được tính lại khớp. |
| Nguồn nhãn trong gói | **Qua**: 283 mẫu train khớp các trường thuộc tính trong CSV B; 184 ô tô train và 109 mẫu test khớp nguyên dòng nhãn phân xử gốc. |
| Cấu hình LFS và checksum đa hệ điều hành | **Qua**: Git nhận hai ZIP là LFS; dữ liệu bằng chứng tắt chuyển đổi xuống dòng để giữ hash khi checkout trên Windows/Linux. |

Chạy aifix và dualbranch trong hai lệnh riêng: gom hai thư mục test vào một lệnh mặc định gây trùng tên module `test_entry_points.py` khi collection. Lượt tổng kết ban đầu từng gặp lỗi thư mục test tạm và thiếu RAM khi chạy các bộ đồng thời; số liệu backend trước commit ở trên đến từ lượt chạy tuần tự hoàn tất. Chưa chạy lại browser UI test, benchmark video/model hoặc full stack trong lượt này.

Mock và fixture test đã được sửa trước khi bàn giao, các test liên quan đã qua. Smoke-test video mới trên profile đã chọn vẫn là bước kiểm tra vận hành tiếp theo. Phần bổ sung bàn giao gồm tài liệu, script đóng gói/xác minh, dữ liệu 467/109 và hai sửa đổi tương thích trong test; không đổi thuật toán hoặc khởi động lại dịch vụ.

## 8. Việc người tiếp nhận nên làm trước

1. Pull ba nhóm code và commit dữ liệu 467/109; tải hai ZIP bằng LFS và chạy xác minh. Đọc tài liệu này cùng `README.md`, [tích hợp màu](tich-hop-mau-467.md), [kiểm tra vùng màu](kiem-tra-vung-mau.md).
2. Xác nhận dependency Python/image và toàn bộ assets runtime đã có; chạy kiểm thử trên môi trường người nhận nếu thay phiên bản thư viện hoặc hệ điều hành.
3. Chạy `npm install`, mở Docker Desktop, dùng `npm run dev:offline:accuracy` khi muốn cấu hình 5 FPS/960. Kiểm tra `GET /health` của AI có `trained_colors` đúng phiên bản và không có `color_error`.
4. Tải một video mới, chờ xử lý xong, kiểm tra loại xe/màu, thuộc tính người, bộ lọc văn bản, lựa chọn loại trong tìm ảnh, vùng đo màu và playback quanh che khuất.
5. Dành một video/camera chưa dùng sửa code để đo toàn luồng và tìm kiếm sau tích hợp. Ưu tiên bạc/xám/trắng, người ngồi sau, tình trạng mũ và ID khi bị che. Chỉ số ngoại tuyến hiện tại chưa đủ chốt các phần này đã tốt.

Kết quả cũ đã lập chỉ mục không tự nhận thuật toán mới. Xử lý lại video sẽ thay thế kết quả phân tích cũ của lượt đó; lưu bằng chứng cần giữ trước khi chủ động thực hiện. Không đổi model/profile giữa một lượt phân tích đang chạy.
