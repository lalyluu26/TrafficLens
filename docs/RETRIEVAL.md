# Tích hợp tìm kiếm video TrafficLens

## Quyết định trước khi triển khai

Nguồn nằm tại `video retrieval/video-retrieval/retrievalBaseline` (main chưa có commit, nhiều file ngoài Git), `vr_dres_bridge_20261117` và `video-retrieval-work/clip-query-ab6dfcc8`. Không tìm thấy LICENSE cấp dự án trong baseline. Cần kiểm tra quyền phân phối trước khi phát hành lại. Đích ban đầu là f233204, 14 tệp có diff cùng các tệp retrieval chưa theo dõi. Bản sao toàn bộ tệp Git và tệp mới không bị ignore trước khi sửa nằm trong backend/data/retrieval/before-integration-f233204.zip, SHA-256 06ba68dec173c30d30bc5f04db94db165cff4151edd3f04a88da13098275cfa2. Đã kiểm tra CRC. Giải nén sang thư mục riêng để đối chiếu hoặc phục hồi có chọn lọc. Không phục hồi đè cả cây.

Chọn A. Giữ FastAPI, React, TypeScript, Vite, simulator, outbox, SQL, API video Range, schema keyframe và adapter tìm kiếm đang làm dở. Sửa ghi chỉ mục, scoring, cấu hình, tiến độ, UI và kiểm thử. Giữ nguyên overlay Milvus lịch sử ngoài luồng chính. B quay lại f233204 sẽ mất các adapter hữu ích và vẫn cần thay toàn bộ bước xử lý track. Không sửa bản nguồn, không chạm dữ liệu cũ. Dùng project Compose mới, phát lại video để tạo index mới. Không đọc checkpoint tracker hay trộn vector 512 chiều.

Trước đây Kafka và Spark chuyển JPEG cho YOLO, tracking, CLIP crop và ReID. Phần chưa commit còn cho API đọc lại file theo tiến độ track để ghi thêm vector. Thiết kế mới chuyển WebP và PTS qua Kafka, Spark parse và phân vùng theo lượt phát, sắp thứ tự, điều phối worker DFN5B, chờ xác nhận PostgreSQL, Qdrant và ảnh trước khi commit. FastAPI và React tìm trực tiếp trên frame đã xuất bản. Một encoder dùng chung cho truy vấn và dữ liệu mới.

## Đối chiếu chức năng nguồn và đích

| ID | Mã nguồn / phụ thuộc | Đích | Điều chỉnh và ca kiểm chứng |
|---|---|---|---|
| F01 | tools/full_video_worker, keyframe_worker, FFmpeg | simulator/player, retrieval/media | PTS, số frame gốc, 2 s, 320px WebP 80, chunk 60s, phát theo thời gian thay vì shard offline. Đối chiếu ảnh và PTS |
| F02 | embedding_worker, encoder_service, OpenCLIP 3.3.0 | retrieval/encoder_service | ViT-H-14-378-quickgelu, dfn5b, L2 1024, xác minh SHA, CPU FP32 thay CUDA FP16 trên máy này. Kiểm tra vector thật |
| F03 | ingest_shards, retrieval_core | retrieval/indexing, infra/vectors | Qdrant thay Milvus, cosine HNSW 16/200, ef ≥128. Khóa theo lượt và frame, replay không trùng, kiểm đếm SQL/vector |
| F04 | retrieval_core, dres_bridge.translate_vi_query | retrieval/search, API và SearchPage | Văn bản, camera/video/ngày giờ, bản dịch Việt sang Anh chỉ khi yêu cầu. Đo rank theo nhãn độc lập |
| F05 | search_modules.temporal_join | retrieval/ranking | Hai cảnh có thứ tự, khoảng cách và điểm lân cận. Kiểm cặp đúng và cửa sổ rỗng |
| F06 | visual_search.prepare_media, fuse_clip_hits | retrieval/media, ranking | Ảnh, clip tối đa 30 s, 6 khung, top 100 mỗi khung, một phiếu mỗi video. Kiểm video đúng và tìm lại từ frame |
| F07 | find_clip, verify_match, NumPy | retrieval/alignment | Dò RGB 24×14 bước 4 rồi 1, 5 frame/15 video, xác minh 10 fps 48×28 trong vùng đã phát. Kiểm độ lệch đầu clip |
| F08 | metadata_catalog, catalog_filter | retrieval/catalog | Metadata v1 SQLite tùy chọn, OCR/ASR/đếm đối tượng trên ứng viên, đối chiếu nhãn và trường hợp thiếu coverage. Nguồn không tự chạy OCR/ASR |
| F09 | QueryExpander, normalized_fusion | retrieval/search, ranking | Mở rộng có cho phép, fallback câu gốc, gộp điểm cosine có trọng số. Kiểm fallback và báo riêng nếu thiếu provider |
| F10 | collection_routing, secondary_retrieval | retrieval/search, encoders | Định tuyến collection cùng không gian, adapter nguồn phụ có chứng từ, không bật index phụ mặc định. Kiểm định tuyến và từ chối nguồn chưa có |
| F11 | retrieval_api, bridge | API, React | REST, tương thích TextQuery và WS, ảnh, phát Range, lịch sử, lưu kết quả, thứ tự xếp hạng. Kiểm bằng trình duyệt |
| F12 | batch_pipeline, ingest receipts | Kafka, Spark Structured Streaming, worker | Định danh, kiểm tra thứ tự, retry, checkpoint, hai camera, tìm trong khi phát, đo throughput, độ trễ và lag |
| F13 | DRES, script thi, legacy_main và database/get_keyframes | Ngoài đường chính | Không gửi đáp án, tải đề hay triển khai UI cuộc thi. Bộ chọn adaptive 0,93 và temporal đời cũ là phiên bản lịch sử, dùng pipeline full_video_worker và IntegratedRetrieval đang hoạt động |

G1–G8 ban đầu PLANNED. Xem đánh giá cuối tài liệu. Tối đa ba lượt thật, ghi sổ trước khi khởi chạy, tính cả lượt lỗi/hủy/timeout. Dừng khi đạt, sau lượt thứ ba hoặc khi không thể tiến triển. Mỗi lượt chạy toàn ma trận trên cùng bộ video có nhãn cố định. Báo riêng các dependency tùy chọn không có thật. Không dùng kết quả mô phỏng làm bằng chứng.

## Chạy tại máy phát triển

Trong thư mục gốc TrafficLens trên Windows, cần Docker Desktop Linux, Python 3.12, Node/npm. Dùng môi trường đã chuẩn bị tại backend/data/retrieval/runtime. Các tệp dữ liệu, trình thông dịch cục bộ, ảnh Docker, cache và trọng số không được đưa vào Git. Trên máy mới tạo venv bằng lệnh `python -m venv backend/data/retrieval/runtime` và cài bằng `backend/data/retrieval/runtime/Scripts/python.exe -m pip install -r backend/requirements/retrieval.txt`. Tải [trọng số gốc của Apple](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378/resolve/main/open_clip_pytorch_model.bin) thành `backend/data/retrieval/dfn5b.bin`. Tệp 3.947.081.637 byte, SHA-256 `c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033`. Encoder từ chối checkpoint khác. Bản tệp trong thư mục nguồn thiếu dữ liệu, bản phục hồi riêng dùng đúng hash biên nhận gốc.

Mở PowerShell thứ nhất, giữ tiến trình này chạy. Máy thử CPU dùng bộ nhớ ánh xạ tệp để tránh cấp phát thêm một bản sao tham số.

```powershell
$env:PYTHONPATH=(Resolve-Path backend).Path
$env:ENCODER_CHECKPOINT_PATH=(Resolve-Path backend/data/retrieval/dfn5b.bin).Path
$env:TL_RETRIEVAL_DEVICE="cpu"
$env:OMP_NUM_THREADS="4"
backend/data/retrieval/runtime/Scripts/python.exe -m uvicorn trafficlens.retrieval.encoder_service:app --host 127.0.0.1 --port 18080
```

PowerShell thứ hai, dùng project demo riêng, tránh các project nghiệm thu hoặc volume của hệ thống cũ. Hai tùy chọn đầu tái hiện nhịp demo trên máy nhỏ và catalog đã chuẩn bị. Khi dùng dữ liệu khác bỏ biến catalog và chọn chu kỳ trước lúc phát. Mặc định 2000 ms. Không đổi cấu hình khi đang chạy dở.

```powershell
$env:TL_RETRIEVAL_INTERVAL_MS="6000"
$env:TL_RETRIEVAL_CATALOG="/catalog/evaluation-v1.sqlite"
docker compose -p tl-dfn-demo -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.retrieval-cached.yml up -d --build
Invoke-RestMethod http://127.0.0.1:8000/api/pipeline/health
$env:VITE_SERVICE_MODE="api"
$env:VITE_API_BASE_URL="http://127.0.0.1:8000/api"
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Overlay cached chỉ dành cho máy này với hai image nền và bốn JAR sẵn có trong volume trafficlens_ivy-cache. Máy mới chạy `npm ci`, bỏ `-f docker-compose.retrieval-cached.yml` ở cả lệnh bật và dừng. Máy có đủ RAM Docker có thể chọn `-f docker-compose.retrieval.yml` thay cached và bỏ tiến trình encoder ngoài Docker. Chỉ chạy một encoder. Dừng Vite và encoder bằng Ctrl+C, dừng stack bằng `docker compose -p tl-dfn-demo -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.retrieval-cached.yml stop`. Dữ liệu lưu trong volume. Các cổng và mật khẩu mặc định chỉ dành cho môi trường phát triển riêng.

1. Đợi pipeline báo ready, mở http://127.0.0.1:5173, tải festival.mp4 và news.mp4 trong backend/data/retrieval/evaluation, đưa mỗi video vào một camera, bắt đầu phát đồng thời ở chế độ Streaming. Camera chạy tối đa 1× và giảm nhịp khi có nhiều khung hình chờ xử lý.
2. Quan sát camera và Kafka lag, tìm `a yellow Chinese lion dance` khi đã có frame. Thử `a man playing a drum` rồi cảnh múa lân, khoảng 1–7 giây. Mở thẻ kết quả để xem video ở thời điểm tương ứng và lưu kết quả.
3. Thử kitchen.png, clip.mp4 và dò pixel kèm xác minh. Thử lọc OCR `the thao` cùng đối tượng `lion costume`, ASR `xuc`. Catalog SQLite ở đây là nhãn thủ công theo video và frame, ASR chỉ có một âm tiết nghe được. Không đánh giá độ chính xác nhận dạng chữ hay lời nói.
4. Xem `/api/search/capabilities` và `/docs` trên cổng 8000. Ngoài REST có `/api/TextQuery` và `/api/ws`. Dịch qua Google cần `TL_RETRIEVAL_TRANSLATION=true`. Mở rộng cần `TL_RETRIEVAL_EXPAND=true` và TL_LLM_BASE_URL, TL_LLM_MODEL, TL_LLM_API_KEY. Chỉ bật khi được phép gửi mô tả ra ngoài. Nguồn bổ sung qua TL_RETRIEVAL_SOURCES là đường dẫn JSON trong container API, xem retrieval/routes.py. Cần sẵn index, chứng từ, khóa frame tương ứng trong SQL và encoder tương thích. Không tự tạo index thứ hai.

## Điều kiện nghiệm thu cố định

Plan tại backend/data/retrieval/evaluation/plan.json chứa hash dữ liệu, nhãn và tiêu chí. Video thật cắt từ năm tệp có sẵn, hai luồng H.264 10 fps dài 72 giây, mỗi luồng ba cảnh lặp bốn lần. Nhãn được gán trước suy luận. Khung tại 0, 6, 12 giây mỗi chu kỳ 18 giây. 24 frame, 2 marker, hai camera còn phát khi tìm được frame, lag cuối bằng 0. Yêu cầu ít nhất 5/6 truy vấn văn bản có kết quả đúng trong 5 vị trí đầu, cặp đúng trong top 5, ảnh và clip đứng đầu đúng video, lệch đầu clip tối đa 0,3 giây. Kiểm tra HTML bằng Chrome, Range, WebSocket, metadata, nguồn bị thiếu, gọi dịch với câu mẫu công khai và đường dự phòng khi chưa có LLM. Hạn mỗi lượt 2400 giây. Truy vấn HTTP tính cả mã hóa và xếp hạng. Độ trễ lập chỉ mục đo từ lúc phát tới lúc tạo hàng SQL sau khi ghi ảnh và vector, chưa tính thời gian commit sau đó. Thông lượng tính trên thời gian thực kể cả nhịp phát nguồn.

Mỗi lượt chỉ dùng một lệnh retrieval_live.py với số thứ tự, project tl-dfn-eval-N có volume độc lập. Tệp đăng ký chứa hash mã và cấu hình trong backend/data/retrieval/trials/run-N trước khi chạy. Harness lưu log, JSON, ảnh chụp khi tới bước tương ứng, rồi dừng dịch vụ. Không dùng lệnh này để demo. Tập nhỏ và các cảnh lặp không chứng minh khả năng tổng quát, tải lớn hoặc tương đương số học với Milvus và CUDA.

## Vận hành và giới hạn

- Spark local[2] đọc topic bằng readStream, chia và sắp thứ tự theo run, gọi worker theo lô và chờ xử lý trước khi ghi offset. Tăng partition Kafka, TL_SPARK_RUN_PARTITIONS và TL_AI_WORKER_URLS cùng tài nguyên encoder khi mở rộng. Profile cluster cấp master và worker, cần đổi --master của spark-submit thành spark://spark-master:7077 và bảo đảm các executor truy cập được checkpoint dùng chung khi triển khai phân tán. Chưa kiểm thử cluster.
- Phát lại theo checkpoint và khóa định danh, kiểm tra số thứ tự tăng liên tục, tránh lặp SQL. Lỗi sau ghi Qdrant có thể để lại vector tạm đến lúc replay. SQL quyết định kết quả nào được hiển thị. Không có giao dịch nguyên tử xuyên Kafka, Qdrant và PostgreSQL. Không xóa volume hoặc dùng chung checkpoint với tracker cũ.
- PyAV dùng thư viện FFmpeg, bước tạo ảnh truy vấn dùng Pillow, có thể khác byte JPEG của CLI gốc. Chỉ dò pixel trong phần có dữ liệu được công bố. CPU và GPU dùng cùng OpenCLIP với biến đổi từ đường dẫn checkpoint cục bộ. Không đánh đồng hiệu năng CPU FP32 và GPU FP16. Mã track cũ và các test liên quan được giữ để đối chiếu, không nằm trên đường suy luận mặc định.

## Nhật ký ba lượt nghiệm thu

Máy Windows 8 GB RAM, CPU, Docker Desktop Linux, Spark 3.5.3 local[2], PostgreSQL 16, Qdrant 1.15.4, Kafka 3.8, Python 3.12 trên host, Torch CPU 2.8.0, torchvision CPU 0.23.0, OpenCLIP 3.3.0. Lệnh kiểm thử từ gốc dự án là `backend/.venv/Scripts/python.exe backend/scripts/retrieval_live.py N`. Đã dùng project tách riêng cho từng lượt và khởi chạy bằng image đã build. Xem backend/data/retrieval/trials/run-N/registered.json, result.json, logs.log và các bản ghi theo từng truy vấn trên máy làm việc. Thư mục này không được commit. Không chạy lại để xem kết quả.

| Lượt | Kết quả | Bằng chứng và xử lý |
| --- | --- | --- |
| 1 | FAIL sau 663,0 s | Cả hai camera bắt đầu, mã băm encoder đúng. Trong batch rỗng đầu tiên, measure trả dict rỗng khi tắt log. Spark dừng vì thiếu input_count, không tạo được frame trước hạn, các ca phụ thuộc chưa chạy. Đã dừng container Spark lặp lỗi. Sửa hàm đo trả các trường đã khởi tạo. Thêm bốn ca hồi quy ngoại tuyến. |
| 2 | FAIL sau 1.788,8 s, đạt 25/26 mục | Đủ 24 ảnh, 26 bản ghi kể cả marker trên partition 2, 7 batch có dữ liệu, lag 0. Lần tìm đầu có kết quả nhưng cả hai camera đã phát hết. Đoạn chậm nhất nằm ở chuyển batch và suy luận ảnh trên CPU khi bộ nhớ hạn chế. Giao diện đọc video 72 s, không có JS error nhưng banner báo sai chế độ. |
| 3 | PASS sau 1.769,83 s, đạt 26/26 mục | Dùng cùng video, nhãn và ngưỡng. Kiểm tra thêm nút phát, khung video giải mã và việc ẩn banner minh họa trong giao dịch Chrome. |

Lượt 2 có 6/6 câu đúng vị trí 1, Hit@5 100%, Recall@5 87,5%, MRR 1. Thứ tự hai cảnh, khoảng trống không có cặp, định tuyến baseline, dịch VI, lọc catalog, ảnh, clip và truy vấn tham chiếu đạt. Vị trí clip 0 s, sai số 0 s, 50 mẫu xác minh. Từ lúc phát đến frame đầu có thể thấy trên state mất 130,85 s. Truy vấn trong khi xử lý mất 49,61 s. Từ khi điều khiển đến khi xong hai nguồn mất 1.115,02 s. Thông lượng 0,022 ảnh/s. 24 độ trễ lập chỉ mục trung bình 589,15 s và p95 988,27 s. 15 truy vấn HTTP trong queries.json có trung vị 6,52 s, p95 230,76 s. Không tính WS, Chrome và lệnh tham chiếu vào phân bố này.

Thay đổi trước lượt 3 dùng backpressure tại simulator dựa vào last_frame của pipeline_states đã commit theo run. Khi đủ số ảnh đang chờ, camera đợi có chỗ trống và tiếp tục đúng PTS, không giữ transaction lúc đợi, không gửi bù dồn dập. Đây là nguồn video tệp có thể điều tiết. Thời lượng nội dung 72 s không đảm bảo phát xong trong 72 s khi máy quá tải. TL_RETRIEVAL_MAX_INFLIGHT mặc định 32, cấu hình máy nhỏ 4 mỗi nguồn theo kích thước trigger, 0 tắt giới hạn. Chỉ số lập chỉ mục bắt đầu khi gửi ảnh nên không bao gồm thời gian điều tiết ở nguồn. Phải đọc kèm thời gian hoàn tất toàn bộ và throughput. Không dùng kết quả này làm bằng chứng xử lý kịp tốc độ camera vật lý.

Các ca model phụ và mở rộng chỉ xác nhận từ chối cấu hình thiếu và dùng câu gốc khi thiếu LLM. Chưa đo hiệu quả kết hợp nhiều encoder, LLM thực hoặc độ bền sau khi gây sự cố có kiểm soát trên hệ thống thật. Kết quả tham chiếu thống nhất dùng 5 tệp cục bộ, không có baseline Milvus cùng dữ liệu, phần cứng và truy vấn để kết luận ngang chất lượng.

## Kết quả ngày 15/12/2026

Đã dùng 3/3 lượt thật và dừng. Lượt cuối qua toàn bộ 26 mục của kịch bản đã đăng ký. Không có lượt chạy rời hoặc bổ sung. 31 kiểm thử ngoại tuyến liên quan ở backend và 31 kiểm thử ở frontend đạt trước lượt cuối. Đây là kiểm tra hợp đồng và hồi quy, không cộng vào kết quả đo AI. Build Vite và bốn image ứng dụng thành công. Không kiểm tra lại các luồng AI xe cũ đã rời đường chạy chính.

### Số liệu lượt 3

| Đại lượng | Giá trị | Cách đọc |
|---|---|---|
| Nguồn | CAM-01, CAM-02 | Run play_mxnm1c9q_kyy2s và play_mxnm1ci1_mupmi. Mỗi video có 12 ảnh và 1 marker |
| Kafka và Spark | 26/26, lag 0 | Cả hai khóa vào partition 2. Các partition 0 và 1 rỗng. Đã xác nhận 7 micro-batch có dữ liệu và lưu offset 26. Không ghi nhận mất dữ liệu theo watermark |
| Số lượng | 24 ảnh, 24 vector | WebP, vị trí theo PTS, số thứ tự gốc, SQL, Cosine 1024 chiều chuẩn hóa L2. Đối chiếu SHA checkpoint trong payload |
| Lần thấy ảnh đầu và lần tìm khi còn phát | 100,62 s và 147,24 s | Từ lúc điều khiển phát. Truy vấn mất 46,06 s và trả 1 kết quả. Cả hai camera tăng từ 4 lên 5 ảnh đã vào Kafka trong khoảng hai snapshot, chưa hoàn tất |
| Thời gian chờ vì đầy hàng đợi | 626,49 s và 666,23 s | Cộng 8 khoảng chờ trên từng nguồn từ log simulator. Hai nguồn chạy đồng thời, không cộng hai tổng để suy ra thời gian hệ thống |
| Tốc độ toàn tuyến | 0,02034 ảnh/s | 24 ảnh trong 1.179,99 s từ lần phát đầu tới hàng cuối. Mất 1.190,77 s từ điều khiển đến hoàn tất cả hai nguồn và hết lag |
| Độ trễ lập chỉ mục | TB 315,06 s, trung vị 335,29 s, p95 404,78 s | 24 mẫu, tính từ lúc gửi ảnh. So với lượt 2, thời gian chờ dịch về phía nguồn, thông lượng không tăng |
| Truy vấn HTTP | TB 25,40 s, trung vị 3,62 s, p95 206,08 s | 15 yêu cầu hỗn hợp, p95 theo thứ hạng gần nhất là giá trị lớn nhất trên tập này |
| Từng loại truy vấn | Ảnh 64,35 s, clip 206,08 s, dò pixel và xác minh 13,66 s | Hai cảnh 6,03 s. Tham chiếu 1,61 s đo riêng qua lệnh và đọc state |
| Chất lượng văn bản | Hit@1 và Hit@5 6/6, MRR 1, Recall@5 21/24 | Mỗi câu có bốn lần xuất hiện liên quan, sáu câu mô tả sáu cảnh. Không suy rộng sang tập camera khác |
| Hai cảnh | Đúng top 1 | Cảnh đánh trống giây 36 và múa lân giây 42 trên festival.mp4. WS cửa sổ 1 s không trả cặp sai |
| Ảnh, clip và vị trí | Đúng top 1 ở cả ba ca | Ảnh đến news.mp4, clip và dò pixel đến festival.mp4. Cửa sổ 0–5 s, sai số đầu clip 0 s, MSE 0,112 trên 50 mẫu |
| Ứng dụng | PASS | Chrome gửi truy vấn từ giao diện, giải mã WebP, mở video gốc ở frame 420, phát được nội dung và không báo lỗi JS. API Range trả 206, lưu, lịch sử, tham chiếu và loại frame gốc đạt |

### Đánh giá SE363

| Cổng | Kết quả | Bằng chứng |
|---|---|---|
| G1 | PASS | Dữ liệu mới còn phát và tìm được trong khi hai nguồn tiếp tục tiến lên. Không đạt tốc độ 1× trên máy thử |
| G2 | PASS | Producer gửi ảnh thật và marker, Spark đọc dữ liệu Kafka, đối chiếu offset 0–25 |
| G3 | PASS | Spark Structured Streaming phân vùng, sắp thứ tự, gọi sink và chỉ xác nhận sau checkpoint |
| G4 | PASS | DFN5B thật cho ảnh và văn bản, xếp hạng vector, tìm clip và cặp theo thời gian |
| G5 | PASS | PostgreSQL, Qdrant, ảnh, API và trình duyệt cùng khai thác được kết quả |
| G6 | UNVERIFIED | Hai nguồn được điều tiết độc lập, có cấu hình chia tải. Chưa đo mở rộng ngang, hai nguồn cùng partition, một encoder CPU, Spark local[2] và volume cục bộ |
| G7 | PASS | Có nhãn gán trước, đo thứ hạng, độ lệch thời gian, độ trễ và thông lượng ở tải nhỏ |
| G8 | PASS | Có bằng chứng xuyên suốt từ tải video mới đến thao tác phát video bằng Chrome |

**CONDITIONAL** cho khả năng triển khai theo SE363. Luồng chính chạy được trên hai nguồn mô phỏng. Hạn chế lớn nhất là tốc độ và khả năng mở rộng chưa được chứng minh. Mức 1× cho hai nguồn mỗi 6 s cần trung bình khoảng 0,333 ảnh/s, cao hơn khoảng 16 lần số đo lượt cuối. Tránh dùng thông số nhịp lấy mẫu danh nghĩa làm tốc độ xử lý thực tế.

### Chứng cứ cục bộ

- [Kế hoạch cố định](../backend/data/retrieval/evaluation/plan.json), [lượt 1](../backend/data/retrieval/trials/run-1/result.json), [lượt 2](../backend/data/retrieval/trials/run-2/result.json), [lượt 3](../backend/data/retrieval/trials/run-3/result.json).
- [Bản đăng ký và hash mã](../backend/data/retrieval/trials/run-3/registered.json), [log các dịch vụ](../backend/data/retrieval/trials/run-3/logs.log), [trạng thái đầu](../backend/data/retrieval/trials/run-3/first.json), [trong khi phát](../backend/data/retrieval/trials/run-3/during.json), [sau khi hoàn tất](../backend/data/retrieval/trials/run-3/drained.json).
- [PostgreSQL](../backend/data/retrieval/trials/run-3/postgres.json), [Qdrant](../backend/data/retrieval/trials/run-3/qdrant.json), [độ trễ truy vấn](../backend/data/retrieval/trials/run-3/queries.json), [trang tìm kiếm](../backend/data/retrieval/trials/run-3/search.png), [phát video](../backend/data/retrieval/trials/run-3/playback.png).
