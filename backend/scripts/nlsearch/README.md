# Overlay tìm kiếm bằng ngôn ngữ tự nhiên cho stack mặc định (`nlsearch`)

Stack mặc định (`docker-compose.yml`) dùng vector Re-ID, DeepSORT và bộ nhận diện hai lớp `xe_may` / `o_to`. Vì vậy câu "xe tải" không ra kết quả nào, và phần mô tả tự do ("xe tải thùng kín màu bạc") bị bỏ qua. Overlay này bù hai chỗ đó mà không sửa file gốc nào; bỏ ra thì hệ thống trở về như cũ.

**Tình trạng (30/12/2026):** test qua hết. Đã chạy trong Docker ở chế độ xử lý video có sẵn (Offline), trên một project tách riêng với một video 90 giây. **Chưa thử với Kafka, Spark và Airflow** (chế độ Streaming), chưa thử trên stack chính.

**Đã train thêm (31/12/2026):** một lớp nhỏ cho mô tả tự do (bật mặc định) và một lớp cho loại xe (tắt mặc định). Cách train, kết quả và lệnh chạy lại: [training/README.md](training/README.md). Hai lớp này chưa chạy trong Docker.

Không dùng chung với `npm run dev:offline`, `docker-compose.aifix.yml` hay `docker-compose.viclip.yml`: các stack đó có điểm vào riêng. Riêng phần nhận loại xe đã có bản cho `dev:offline`, xem mục ngay dưới.

## Loại xe cho `dev:offline`

`docker-compose.offline-types.yml` thêm bước CLIP kiểm tra ô tô / xe tải / xe buýt vào stack của `npm run dev:offline`. Chỉ dịch vụ `ai` đổi; vector, cơ sở dữ liệu và API giữ nguyên.

```bash
TL_SAMPLE_FPS=4 npm run dev:offline        # Git Bash
$env:TL_SAMPLE_FPS=4; npm run dev:offline  # PowerShell
```

- `scripts/dev-all.mjs` nạp file này ở cuối danh sách file Compose của chế độ offline (thêm ngày 30/12/2026).
- Video cũ giữ loại xe cũ cho đến khi bấm "Xử lý lại".
- Tắt: thêm `TL_NLSEARCH_CLIP_TYPES=false` khi chạy lệnh trên. Gỡ hẳn: bỏ file này khỏi danh sách trong `scripts/dev-all.mjs`.

**Luật** (`sure_types.py`): ở stack này YOLOv8n thường đúng với ô tô, còn để CLIP tự quyết thì hỏng: trong 274 track ô tô của các video chính, CLIP đổi 39 track và chỉ 4 track đổi đúng. Vì vậy CLIP chỉ được sửa YOLO khi hai bộ câu mẫu độc lập (của overlay này và của aifix) cùng chọn một loại và điểm trung bình từ 0,6 trở lên. Các trường hợp khác giữ kết quả cũ, kể cả loại "Phương tiện khác" của aifix.

**Khung trùng:** YOLOv8n hay trả một xe tải thành hai khung chồng nhau, một "xe tải" một "xe buýt", và mỗi khung thành một track. Hai khung ô tô / xe tải / xe buýt trùng nhau từ 85 % chỉ giữ khung chắc hơn.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TL_NLSEARCH_CLIP_TYPES` | `true` | Bật cả hai phần trên |
| `TL_NLSEARCH_TYPE_MIN_SCORE` | 0.6 | Điểm tối thiểu để CLIP được sửa YOLO |
| `TL_NLSEARCH_SAME_BOX_IOU` | 0.85 | Mức trùng của hai khung; 1 là tắt |
| `TL_NLSEARCH_AI_BASE` | `dualbranch_overlay.ai` | Ứng dụng bên dưới; `aifix_overlay.ai` nếu không dùng dualbranch |

**Số đo** (YOLOv8n, đầu vào 960, ngưỡng 0,25; script và kết quả trong `backend/data/eval/offline_types/`, git bỏ qua):

| Dữ liệu | Xe tải tìm được | Gọi là xe tải, đúng | Xe buýt tìm được | Ô tô giữ đúng |
|---|---|---|---|---|
| Cả đường xử lý trong Docker, camera 1, 90 giây, 4 khung hình/giây (`cfg/tracks.py`) | 6/23 → **16/23** | 14/14 → 23/23 | 6/6 → 6/6 | 18/18 → 18/18 |
| 3 camera, định danh theo nhãn thật (`agree.py`) | 119/230 → **186/230** | 119/119 → 186/187 | 32/36 → 32/36 | 194/195 → 194/195 |
| Ga An Phú và Thảo Điền, 364 track (`agree.py`) | 35/77 → **56/77** | 35/35 → 56/67 | 34/61 → 43/61 | 105/116 → 106/116 |
| Video chính (`agree.py`) | 0/2 → 1/2 | – → 1/5 | 39/42 → 39/42 | 267/268 → 263/268 |
| UA-DETRAC, nhãn của người gán A (`label_A.py`) | 1/3 → 2/3 | 1/1 → 2/2 | 18/22 → 18/22 | 211/238 → 211/238 |

- Cũng trong lượt Docker, số cặp track trùng trên cùng một xe giảm từ 19 xuống 0.
- Ngưỡng 0,6 được chọn khi đã xem ba bộ ở giữa bảng, nên các số đó hơi lạc quan. Bộ của người gán A là độc lập nhưng chỉ có 3 xe tải.
- Loại xe của ba bộ ở giữa bảng do Claude gán bằng mắt, cần người duyệt (`truck3cam_types.csv`, `vn/labels.csv`). Ở An Phú và Thảo Điền tôi xem mọi track mà CLIP có thể đổi và 60 trong 561 track còn lại (trong đó sót 1 xe buýt, 0 xe tải).
- Cột "đúng" không tính xe van. Xe van 16 chỗ vẫn hay bị gọi là xe tải: 26/62 (trước là 20/62).
- 4 track "Phương tiện khác" trong lượt Docker thật ra đều là xe tải (trước là 11 track cùng loại này): bước kiểm tra của aifix thấy chúng giống xe van hơn.

## Chạy (Git Bash, thư mục gốc repo)

Chỉ xử lý video có sẵn (đã thử, nhẹ máy hơn):

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.offline.yml -f docker-compose.nlsearch.yml up -d --build --wait
npm run dev        # với VITE_SERVICE_MODE=api
```

Cả Streaming (chưa thử): bỏ `-f docker-compose.offline.yml`.

Sau đó bấm **"Xử lý lại"** cho các video cũ: track cũ không có loại xe tải, không có vector OSNet và không có vector mô tả.

**Khi đổi qua lại với `npm run dev:offline`.** Hai stack dùng chung cơ sở dữ liệu nhưng khác loại vector: `dev:offline` ghi CLIP vào `tracks`, overlay này ghi OSNet vào `tracks_reid`. Tách ra vì cả hai đều 512 chiều, trộn lẫn sẽ cho kết quả sai mà không báo lỗi. Video xử lý ở bên này phải "Xử lý lại" khi sang bên kia.

Gỡ: chạy lại stack cũ, không có `-f docker-compose.nlsearch.yml`. Hai bộ sưu tập `tracks_reid` và `tracks_text` nằm yên, không ai đọc.

## Thêm những gì

| Phần | Làm gì | File |
|---|---|---|
| Tìm đủ xe | Chạy thêm YOLOv8n (COCO) để lấy ô tô, xe tải, xe buýt mà bộ hai lớp bỏ sót. Khung của bộ hai lớp luôn được giữ | `detector.py` |
| Loại xe | CLIP quyết định ô tô / xe tải / xe buýt, cộng điểm qua cả track. Dùng lại vector CLIP đã tính cho màu nên không chạy thêm mô hình nào | `vehicle_type.py` |
| Từ vựng | Hiểu thêm: xe đầu kéo, xe bồn, xe cẩu, xe trộn bê tông, xe thùng, rơ moóc, bán tải, pickup… Sửa lỗi "xe bên trái đường" bị hiểu là xe ben | `words.py` |
| Mô tả tự do | Lưu thêm vector CLIP của mỗi track vào `tracks_text`; câu hỏi được xếp hạng theo đó. Hỏng phần này thì vẫn lọc theo thuộc tính như cũ | `textindex.py`, `ranking.py` |
| Phần đã train | Chỉnh vector câu hỏi trước khi so với ảnh; tuỳ chọn thay câu mẫu loại xe | `trained.py`, `trained/`, `training/` |
| Tốc độ | OSNet / MobileNetV2 chạy trên CPU nhanh khoảng 3 lần trong Docker, vector không đổi | `speed.py` |
| Lỗi DeepSORT | Tránh lỗi làm hỏng lượt xử lý khi xe rời khung hình, kể cả với image build trước khi sửa file gốc (mục dưới) | `deepsort_fix.py` |

Chi phí: thêm một lần nhận diện cho mỗi khung hình (71 ms trong Docker, 4 CPU).

## Lỗi DeepSORT của code gốc (đã sửa)

`backend/trafficlens/ai/deep_sort/tracker.py` dòng 149 từng đọc `t.track_id` trên các khoá kiểu chuỗi. Khung hình đầu tiên có track bị xoá thì không sao; khung hình thứ hai có track bị xoá thì báo `AttributeError: … has no attribute 'track_id'`. Worker phát lại đúng lô đó từ checkpoint nên lỗi lại ở cùng chỗ.

Ngày 30/12/2026 dòng này được sửa ở file gốc: `dead_targets = list(self.metric4deltrack.samples)`. Image build trước đó vẫn còn lỗi khi chạy stack mặc định không có overlay. `dev:offline` dùng ByteTrack nên không bị.

## Cài đặt

Đặt trong `.env` hoặc trước lệnh `docker compose`.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TL_SAMPLE_FPS` | 2 | Số khung hình mỗi giây của camera **tạo mới**. Camera có sẵn giữ giá trị trong cơ sở dữ liệu |
| `TL_QDRANT_COLLECTION` | `tracks_reid` | Nơi lưu vector OSNet |
| `TL_NLSEARCH_SECOND_DETECTOR` | `true` | Bật YOLOv8n chạy kèm |
| `TL_NLSEARCH_SECOND_WEIGHTS` | `/models/yolov8n.pt` | Trọng số của nó |
| `TL_NLSEARCH_SECOND_CONFIDENCE` | 0.25 | Ngưỡng tin cậy |
| `TL_NLSEARCH_SAME_IOU` | 0.5 | Từ mức này hai khung là cùng một xe |
| `TL_NLSEARCH_CLIP_TYPES` | `true` | CLIP quyết định loại xe |
| `TL_NLSEARCH_TEXT_INDEX` | `true` | Lưu và tìm theo vector mô tả |
| `TL_NLSEARCH_TEXT_COLLECTION` | `tracks_text` | Tên bộ sưu tập |
| `TL_NLSEARCH_TRUCK_WORDS` | `true` | Từ vựng xe tải |
| `TL_NLSEARCH_TRAINED_TEXT` | `true` | Dùng lớp đã train cho mô tả tự do |
| `TL_NLSEARCH_TRAINED_TYPES` | `false` | Dùng lớp đã train cho loại xe: thêm xe tải, mất bớt xe buýt |
| `TL_NLSEARCH_FAST_REID` | `true` | Tăng tốc Re-ID trên CPU |
| `TL_SEMANTIC_MIN_SCORE` | 0.18 | Độ giống tối thiểu với phần mô tả |

## Số đo

Commit `15b10dc1` cộng overlay này (chưa commit), CPU i5-12450H. Kết quả nằm trong `backend/data/eval/` (git bỏ qua).

### Nhận diện xe tải

Dữ liệu: 3 video 5 phút của bộ [vehicle-reid-mtmc-output](https://www.kaggle.com/datasets/thurdayafternoon/vehicle-reid-mtmc-output), 176 xe có mặt ở cả ba camera. Bộ này không ghi loại xe: **loại xe trong `tools/truck3cam_types.csv` do Claude gán bằng cách xem ảnh, cần người kiểm tra lại.** 17 xe van và 3 xe bán tải không tính điểm vì không thuộc hẳn lớp nào.

**Đo nhận diện, định danh xe theo nhãn thật** (cứ 2 giây một khung hình; mỗi xe tính một lần ở mỗi camera; `measure_trucks.py score`, `truck3cam/truck_results.json`):

| | Xe tải tìm được | Trong số được gọi là xe tải, đúng |
|---|---|---|
| Stack mặc định | 0/230 (0 %) | – |
| Chỉ YOLOv8n, ngưỡng 0,4 | 110/230 (47,8 %) | 98,2 % |
| Chỉ YOLOv8n, ngưỡng 0,25 (đầu vào 640; `dev:offline` dùng 960, xem mục riêng ở trên) | 137/230 (59,6 %) | 98,6 % |
| **Overlay** | **202/230 (87,8 %)** | **97,6 %** |

Theo camera, overlay đạt 69/77, 63/76 và 70/77. Lỗi còn lại: 15 lượt bị gọi là xe buýt, 11 lượt không có khung, 2 lượt bị gọi là ô tô.

Ngưỡng và câu mẫu CLIP được chọn sau khi đã xem chính bộ này, nên số hơi lạc quan. Trên bộ độc lập của Khoa (64 ảnh cắt sẵn), riêng bước CLIP đúng 26/26 xe tải, 32/32 ô tô, 6/6 xe buýt.

**Đo cả đường xử lý** (hai YOLO, DeepSORT, OSNet, CLIP; đoạn 90 giây; chỉ tính xe có mặt ít nhất 3 giây). DeepSORT đôi khi gộp nhiều xe vào một track; mỗi track chỉ được tính cho một xe, là xe nó bám lâu nhất.

| Khung hình/giây | Camera 1, giây 0–90 | Camera 3, giây 120–210 | Gộp | Track gọi là xe tải, đúng |
|---|---|---|---|---|
| 1 | 6/23 | 5/25 | 11/48 (22,9 %) | 11/12 |
| **2** | 20/23 | 20/25 | **40/48 (83,3 %)** | 45/48 |
| 5 | 22/23 | chưa đo | – | 26/31 |
| 2, trong Docker | 19/23 | chưa đo | – | 24/27 |

Ba dòng đầu: `measure_trucks.py engine`, `truck3cam/engine_c<camera>_<giây bắt đầu>s_<fps>fps.json`. Dòng cuối: track do stack thật lưu, `nlstest_20261230/cfg/score_docker.py`, `nlstest_20261230/score.json`.

- Ở 1 khung hình/giây (giá trị trong `docker-compose.override.yml`) DeepSORT mất dấu hoặc gộp phần lớn xe, cả ô tô lẫn xe tải. Vì vậy overlay đặt 2 cho camera mới, đổi lại thời gian tính toán tăng gấp đôi.
- Ở mức 2, lỗi hay gặp nhất là xe buýt bị gọi là xe tải; trong Docker có thêm một ô tô (nhìn ảnh). Xe van không tính điểm, nhưng cũng hay bị gọi là xe tải hoặc xe buýt.

### Re-ID: có cần train lại OSNet không?

Rank-1 giữa các camera khác nhau, `python -X utf8 backend/scripts/eval/eval_reid_vn.py score`, `reid_vn/results.json` (có khoảng tin cậy 95 %, rank-5/10 và mAP):

| Mô hình | Bộ Khoa (60 xe, 2 camera) | Xe tải, cùng thấy đầu xe (camera 1→3) | Xe tải, đầu xe → đuôi xe (camera 1→2) |
|---|---|---|---|
| **ResNet50 train trên MoRe** | **86,7 %** | **75,8 %** | 3,2 % |
| CLIP ViT-B/32 | 54,2 % | 40,2 % | 4,7 % |
| OSNet (đang dùng) | 32,5 % | 43,9 % | 1,4 % |
| MobileNetV2 | 32,5 % | 33,1 % | 2,0 % |
| Histogram màu | 18,3 % | 23,0 % | 1,6 % |

- ResNet50 học trên xe máy ở Brazil, không học trên hai bộ này, mà vẫn đứng đầu rõ rệt ở hai cột đầu.
- Không mô hình nào khớp được đầu xe với đuôi xe. Camera 2 nhìn đuôi xe và ảnh gần như mất màu.
- Đổi đầu vào của OSNet sang 256×256 làm kết quả kém đi (25,8 % và 33,9 %).

### Xếp hạng theo mô tả: thử dịch câu hỏi sang tiếng Anh

Ý tưởng lấy từ [TextBase_Vehicle_ReID](https://github.com/hoangphat25092005/TextBase_Vehicle_ReID) (commit `25f89cd`): đổi câu tiếng Việt thành cụm tiếng Anh ngắn rồi mới so với ảnh. Điểm là mAP; `offline_types/text_rank.py`, `text_rank.json`. "Xếp bừa" là tỷ lệ ảnh đúng trong bộ.

| Cách mã hoá câu | Kiểu thùng xe tải (7 câu, 140 ảnh) | Loại và màu (24 câu, 275 ảnh, nhãn của người gán A) |
|---|---|---|
| Đang dùng: câu tiếng Việt, mô hình đa ngữ | 0,230 | 0,241 |
| Cụm tiếng Anh, vẫn mô hình đa ngữ | 0,262 | **0,368** |
| Cụm tiếng Anh, bộ mã hoá chữ của CLIP, 1 câu mẫu | **0,288** | 0,289 |
| Như trên, 3 câu mẫu như repo đó | 0,276 | 0,270 |
| Xếp bừa | khoảng 0,20 | khoảng 0,04 |

- **Chưa đưa vào overlay.** Loại và màu vốn đã được lọc bằng thuộc tính, nên chỗ cần cải thiện là kiểu thùng xe, và ở đó dịch câu hỏi chỉ nhích hơn xếp bừa một chút. CLIP gốc không phân biệt tốt kiểu thùng khi nhìn từ trên cao.
- Repo đó cải thiện bằng cách huấn luyện: OSNet căn theo mô tả do Qwen viết, mAP 0,674 so với 0,536 của CLIP gốc trên 60 xe thử (số của họ, tôi chưa chạy lại). Trọng số `best_osnet_text_model.pth` và file mô tả `text_labels_q38.json` không có trong git của họ; repo cũng không ghi giấy phép.
- Nhãn kiểu thùng (`truck_styles.json`) do Claude gán, cần người duyệt.

### Vì sao Re-ID chậm trên CPU

Hai file trọng số chứa 38.566 (OSNet) và 321.453 (MobileNetV2) số cực nhỏ mà CPU xử lý rất chậm. `speed.py` cho PyTorch làm tròn chúng về 0; vector ra trùng hoàn toàn.

| | Trước | Sau |
|---|---|---|
| Docker, 4 CPU, OSNet, một ảnh cắt (`cfg/bench_flush.py`) | 205 ms | 66 ms |
| Docker, xử lý xong video 90 giây ở 2 khung hình/giây | 343 giây | 162 giây |

Trên Linux, cờ này phải bật trước khi các luồng tính toán được tạo ra; bật sau thì không có tác dụng (205 ms, như không bật).

## Chạy lại phép đo

Dữ liệu đặt trong `backend/data/eval/`:

- `khoa_reid/src/`: clone của [Vehicle-Re-ID-Dataset](https://github.com/Khoa-Nguyen-Truong/Vehicle-Re-ID-Dataset) (Apache-2.0).
- `truck3cam/`: `src/` là thư mục Re-ID đã giải nén, `videos/cam01.mp4` … `cam03.mp4`, và ba file nhãn `cam1_new.txt`, `cam2_new.txt`, `cam3.txt`. Trang Kaggle ghi giấy phép "Unknown", nên hỏi tác giả trước khi công bố hay phân phối lại.

```bash
cd backend/data/eval/truck3cam && mkdir -p frames
for c in 1 2 3; do ffmpeg -i videos/cam0$c.mp4 -vf "select='not(mod(n,20))',scale=960:-2" -fps_mode vfr -q:v 2 frames/c${c}_%04d.jpg; done
cd -

M="python -X utf8 backend/scripts/nlsearch/tools/measure_trucks.py"   # Python có ultralytics, transformers, pydantic-settings
for c in 1 2 3; do $M detect --camera $c; $M types --camera $c; done
$M score
$M engine --camera 1 --seconds 90 --fps 2
bash backend/data/eval/nlstest_20261230/cfg/dc.sh up -d --wait    # stack thử tách riêng, API ở cổng 8011; các script còn lại trong cfg/

for m in hist clip osnet osnet_sq mobilenetv2 resnet50; do python -X utf8 backend/scripts/eval/eval_reid_vn.py extract --method $m; done
python -X utf8 backend/scripts/eval/eval_reid_vn.py score
```

Test: `cd backend && .venv/Scripts/pytest.exe scripts/nlsearch/tests scripts/eval/tests/test_eval_reid_vn.py`

Phần `dev:offline`: `bash backend/data/eval/offline_types/cfg/dc.sh up -d --wait` mở stack thử riêng (API ở cổng 8012; thêm `OFF=1` ở trước để chạy không có phần mới).

## Chưa đo và giới hạn

- Chưa thử chế độ Streaming.
- Xử lý vẫn chậm hơn thời gian thực: 162 giây cho 90 giây video với 4 CPU. Mặc định của stack là 2 CPU.
- **Xếp hạng theo mô tả tự do còn yếu:** với kiểu thùng xe tải, mAP sau khi train là 0,269 (trước 0,230, xếp bừa khoảng 0,20). Ví dụ trên video thử, trước khi train: "xe tải thùng kín màu trắng" cho 5 kết quả với điểm sát nhau (0,287–0,297), có cả xe không phải thùng kín; "xe container màu vàng" trả về một xe buýt nhỏ màu vàng, vì xe đó bị nhận nhầm là xe tải.
- Tuỳ chọn "Gộp các khung hình gần nhau" (có sẵn, đang bật) chỉ giữ một kết quả cho các xe cùng loại, cùng màu trong 24 giây: video thử có 34 track xe tải nhưng câu "tìm xe tải" trả về 19. Tắt nó để thấy đủ.
- Chưa có số cho xe máy: overlay không đổi cách nhận diện xe máy.
- Xe van và xe bán tải không có lớp riêng. "Xe bán tải" được tìm trong nhóm xe tải, nhưng 7/9 lượt xe bán tải trong video bị gọi là ô tô.

[luanntd/Vehicle-Re-ID](https://github.com/luanntd/Vehicle-Re-ID) (commit `6a377ad`) chỉ dùng để tham khảo: repo đó khớp xe giữa hai camera, không có phần tìm bằng ngôn ngữ và không kèm file trọng số.
