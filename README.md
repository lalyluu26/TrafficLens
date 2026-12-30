# TrafficLens Frontend

Bản source frontend độc lập để nhóm SE363 chạy local và tiếp tục phát triển. Website đang triển khai không bị thay đổi bởi bản xuất này.

## Cách chạy đồ án

Có ba cách chạy, chọn theo mục đích:

| Cách                     | Dùng khi                                                                                       | Cần cài                                                                                    |
| ------------------------ | ---------------------------------------------------------------------------------------------- | 
------------------------------------------------------------------------------------------ |
| A. Chỉ giao diện (mock)  | Xem giao diện, thử các luồng thao tác; không có AI thật                                         | Node.js ≥ 20.19 (khuyến nghị 22 hoặc 24) và npm                                             |
| B. Hệ thống đầy đủ       | Demo đồ án: tải video, camera ảo, Kafka → Spark → AI → PostgreSQL/Qdrant, tra cứu bằng AI thật | A + Docker Desktop (Compose v2), khoảng 10–12 GB RAM trống, Internet ở lần chạy đầu        |
| C. Dữ liệu UA-DETRAC     | Chạy 3 video UA-DETRAC và API sự kiện GeoJSON (PostGIS)                                        | B + Python 3.11, ffmpeg/ffprobe, Git Bash (Windows)                                        |

### A. Chỉ giao diện (mock)

```bash
npm install
npm run dev            # mở http://localhost:5173
```

Dữ liệu mẫu nằm trong `src/data/seed.ts`. Nếu thư mục gốc có file `.env.local` chứa `VITE_SERVICE_MODE=api`, giao diện sẽ gọi backend thay vì mock: đổi tên hoặc xóa file đó rồi chạy lại `npm run dev`.

### Phân tích video Offline trên máy cá nhân

```bash
npm install
npm run dev:offline
```

Chế độ này đọc video đã lưu rồi gọi AI trực tiếp, lưu track, vector và ảnh minh chứng vào PostgreSQL/Qdrant/Object Storage. Chỉ chạy bốn dịch vụ `postgres`, `qdrant`, `ai`, `api`; không chạy Kafka, Spark, Simulator hay Airflow. Lệnh dừng các dịch vụ Streaming/Airflow của project `trafficlens` nếu đang mở, giữ nguyên volume và dữ liệu. Để các lượt Streaming đang chạy hoàn tất trước khi chuyển chế độ.

Vào Kho video nguồn → tải video → **Xử lý Offline** → chọn camera. Tác vụ xử lý lần lượt từng video, không phát giả lập theo thời gian thực. Giao diện hiển thị số khung đã đọc, số khung AI đã xử lý và số track đã lưu. Kết quả chỉ tra được sau khi kiểm tra hoàn tất cả vector, metadata và ảnh minh chứng. `aifix` và `dualbranch` được bật trong lệnh này.

API khởi động lại sẽ tiếp tục từ checkpoint AI đã lưu; chỉ giữ một lô ảnh trong bộ nhớ. Lỗi được hiển thị tại video, không báo thành công; dùng **Xử lý lại** khi cần chạy mới từ đầu. Các lượt cũ đã xử lý bằng Spark giữ nguyên; để chuyển một lượt cũ sang cách trực tiếp, chọn **Xử lý lại** (xóa kết quả phân tích cũ của chính lượt đó).

Lệnh Offline dùng các image đã cài và mount code hiện tại vào API/AI, không tải lại PyTorch mỗi lần mở app. Nếu máy chưa có image, Compose sẽ build ở lần đầu. Khi chủ động thay đổi thư viện Python, dùng `npm run dev:offline -- --build` để build lại. Giao diện chỉ mở sau khi backend đã healthy.

AI ưu tiên nạp CLIP từ cache trong volume `model-cache`; chỉ truy cập Hugging Face khi cache chưa đủ. Lần đầu cần Internet để tải mô hình. Nếu gặp `dependency ai failed to start`, lệnh sẽ in trạng thái container và log AI/API gần nhất để thấy lỗi gốc.

Mặc định chế độ này dùng `backend/config/dataset.no-offline.yaml`, giữ cấu hình camera và tuyến đường nhưng không tự nhập ba video mẫu chưa có trong repository. Bạn có thể tải video qua giao diện ngay cả khi `backend/dataset` trống. Để tự nhập bộ mẫu, đặt đủ các file được khai báo trong `backend/config/dataset.yaml` vào `backend/dataset` (hoặc thư mục `TL_DATASET_DIR`), rồi đặt `TL_DATASET_CONFIG=/app/config/dataset.yaml` trước khi chạy lệnh. Trong PowerShell: `$env:TL_DATASET_CONFIG='/app/config/dataset.yaml'; npm run dev:offline`.

Chạy backend riêng, không mở giao diện:

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.aifix.yml -f docker-compose.dualbranch.yml -f docker-compose.offline.yml up -d --wait --wait-timeout 600
```

Khi chuyển từ stack đầy đủ bằng lệnh tay, chạy `docker compose stop simulator spark-stream spark-worker spark-master kafka kafka-init airflow-scheduler airflow-webserver airflow-init airflow-db` trước, vì Compose không tự dừng các container đã tồn tại khi đổi profile. `npm run dev:offline` làm bước này tự động.

Các yêu cầu Offline mới mặc định dùng `TL_OFFLINE_BACKEND=direct` cả trong stack đầy đủ. Luồng Offline cũ qua Spark/Airflow chỉ được dùng khi đặt `TL_OFFLINE_BACKEND=spark` trước lúc tạo lượt. `TL_STREAMING_ENABLED=false` tắt các thao tác Streaming và loại các dependency Streaming khỏi health check; file `docker-compose.offline.yml` đã cấu hình sẵn.

### B. Hệ thống đầy đủ (backend + AI)

Sau khi cài thư viện bằng `npm install`, mở Docker Desktop rồi chạy một lệnh từ thư mục gốc:

```bash
npm run dev:all
```

Lệnh này build/khởi động toàn bộ backend bằng Docker Compose, bật giao diện ở chế độ API thật và tự mở trình duyệt tại `http://localhost:5173`. Không cần tạo `.env.local` khi dùng lệnh này. Lần đầu có thể lâu do build image và tải mô hình. Cổng 5173 cần trống để khớp cấu hình CORS của backend. Nhấn `Ctrl+C` để dừng giao diện; chạy `docker compose stop` để dừng backend và giữ dữ liệu.

Các bước tương đương khi muốn chạy riêng từng phần:

1. Khởi động backend, từ thư mục gốc của repo:

   ```bash
   docker compose up -d --build     # lần đầu rất lâu: build PyTorch CPU, Spark; tải YOLOv8n, CLIP
   docker compose ps                # chờ ai = healthy, api = healthy, spark-stream và simulator = running
   ```

2. Trỏ giao diện vào backend: tạo `.env.local` **ở thư mục gốc** (cạnh `package.json`, không phải trong `backend/`), rồi khởi động lại Vite nếu đang chạy:

   ```dotenv
   VITE_SERVICE_MODE=api
   VITE_API_BASE_URL=http://localhost:8000/api
   ```

3. Chạy giao diện: `npm install` rồi `npm run dev`, mở `http://localhost:5173`.
4. Demo: Kho nguồn → **Tải video lên** (MP4 H.264) → Camera → **Xử lý Offline** hoặc **Thêm Streaming** rồi Bắt đầu → chờ chặng "DB" chạy hết → Tra cứu (ví dụ ở mục [Kịch bản demo đồ án](#kịch-bản-demo-đồ-án) và [Tra cứu đối tượng đang chuyển động](#tra-cứu-đối-tượng-đang-chuyển-động)).
5. Theo dõi: `docker compose logs -f api simulator spark-stream ai`, trang Giám sát trong giao diện, Spark UI `http://localhost:8080`, tài liệu API `http://localhost:8000/docs`.
6. Dừng: `docker compose down` (giữ dữ liệu) hoặc `docker compose down -v` (xóa cả CSDL, video đã tải và chỉ mục).

Lượt **Offline mới** mặc định đọc video và gọi AI trực tiếp như mục trên. Khi chạy đồng thời với các dịch vụ Streaming, hàng đợi Offline chờ Streaming kết thúc hoặc được gỡ. Phần Airflow bên dưới mô tả chế độ Offline cũ (`TL_OFFLINE_BACKEND=spark`): Airflow điều phối `simulator` → Kafka `tl.frames` → Spark executor → AI Worker → PostgreSQL/Qdrant/Object Storage và xác minh checkpoint cuối trước khi đánh dấu hoàn tất. Cả hai cách đều giữ checkpoint tracker và ghi tiếp kết quả đang chờ khi worker khởi động lại.

**Xử lý lại** cũng dùng để AI chạy lại một video đã xử lý Offline xong, chẳng hạn sau khi cập nhật mô hình hay thêm nhận dạng người và chuyển động. Lệnh xóa chỉ mục cũ của lượt (PostgreSQL, Qdrant, ảnh, liên kết vết) rồi tạo một lượt mới ở đúng vị trí trong lịch sử. AI xử lý lại từ giây 0, và kết quả chỉ tìm được khi lượt mới hoàn tất. Nút bị khóa khi Kho cá nhân hoặc Bộ sưu tập đang giữ kết quả của lượt đó, hoặc khi thiếu file nguồn. Lượt Streaming thì dùng Reset rồi phát lại.

### Airflow, dataset Offline và phục hồi

Compose bổ sung Airflow **2.10.5**, `LocalExecutor`, scheduler, webserver, metadata PostgreSQL riêng, bước migration/admin idempotent và volume `airflow-db-data`, `airflow-logs`. Cấp ít nhất 10–12 GiB cho Docker trước khi chạy cả stack; mỗi AI replica cần thêm RAM cho bộ model riêng. File `docker-compose.override.yml` hiện có vẫn giữ cấu hình FPS/tài nguyên local của dự án.

```bash
docker compose config --quiet
docker compose up -d --build
docker compose logs -f airflow-init airflow-scheduler
docker compose exec airflow-scheduler airflow dags list-import-errors
docker compose exec airflow-scheduler airflow dags trigger trafficlens_offline
```

Airflow UI: **http://localhost:8082**, tài khoản local mặc định `admin` / `trafficlens-local`. Cấu hình `AIRFLOW_ADMIN_USER`, `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_SECRET_KEY` trong `.env` trước khi tạo metadata lần đầu. Đổi mật khẩu tài khoản đã tồn tại bằng `airflow users reset-password`; `airflow-init` không ghi đè mật khẩu cũ. Port 8080 tiếp tục dành cho Spark.

DAG `trafficlens_offline` tự bật và kiểm tra hàng đợi mỗi phút, chỉ một DAG run hoạt động. Chuỗi task: `check_dataset → wait_dependencies → analyze_ai → index_results → verify_results`. Sensor dùng `reschedule`, chờ tối đa 12 giờ; task retry 3 lần với exponential backoff, giới hạn DAG run 24 giờ. Khi dependency hồi phục, retry/clear **task lỗi** trong UI để tiếp tục bằng checkpoint. Không cần xóa checkpoint hoặc chạy lại toàn bộ dataset. DAG không quản lý từng frame và không khởi tạo Spark streaming job mới.

Để tự chuẩn bị dữ liệu lần đầu, đặt MP4 vào `backend/dataset/` (hoặc đặt `TL_DATASET_DIR`), khai báo thêm trong `backend/config/dataset.yaml`:

```yaml
offline:
  - {file: camera-a.mp4, camera_id: CAM-01}
  - {file: camera-b.mp4, camera_id: CAM-02}
videos:
  - {file: camera-a.mp4, recorded_at: "2026-11-29T08:00:00+07:00"}
  - {file: camera-b.mp4, recorded_at: "2026-11-29T08:00:40+07:00"}
```

Giữ nguyên các mục `cameras`, `edges` hiện có. Bản manifest mặc định không có video: DAG hoàn tất một dataset rỗng và chờ yêu cầu từ ứng dụng. Source dataset có ID ổn định theo SHA-256 và marker import trong PostgreSQL; restart không upload/phân tích lại video đã hoàn tất. Gỡ video chủ động không làm bootstrap tự gán lại video đó. Khi cần phân tích mới, tải video và chọn **Xử lý Offline** trong ứng dụng; lệnh tạo hàng đợi, Airflow nhận ở lượt kiểm tra tiếp theo. Để xử lý lại cùng source đã gán, dùng **Xử lý lại** hoặc gỡ video trước.

Mỗi source chỉ có một hàng `runs`, được unique index `uq_runs_source_assignment` bảo vệ cả khi có request đồng thời. Source hoàn tất vẫn bị giữ chỗ. **Gỡ video** dừng producer, xóa track/saved references/checkpoint, dọn Qdrant và ảnh; video MP4 gốc được giữ. Nếu storage/worker tạm mất kết nối, `pipeline_cleanup` lưu tác vụ dọn dẹp và lỗi; API retry mỗi 10 giây, source chỉ được gán lại sau khi dọn xong. Khóa PostgreSQL chặn ghi cũ trong lúc xóa; frame đến sau khi run bị xóa được bỏ theo danh tính run đã hủy.

Cleanup hoàn tất giữ tombstone tối thiểu (`completed_at`) và tiếp tục đối soát trong cửa sổ timeout để dọn write bên ngoài đến muộn khi mất connection giữ khóa. FK bảo vệ track/checkpoint mới; worker kiểm tra connection giữ lease trước khi ghi. Tính nhất quán giữa ba kho dựa trên output intent, ghi idempotent và đối soát; các kho không dùng chung một transaction. Lịch sử hoàn tất trước nâng cấp được giữ nguyên nhưng không được chứng nhận lại độ phủ frame nếu thiếu checkpoint.

Streaming đang pause vẫn giữ quyền xử lý cho đến khi hoàn tất hoặc gỡ. Khi Offline đang xử lý, FE và BE chặn bắt đầu Streaming. Các camera trong cùng một chế độ vẫn xử lý đồng thời.

### Worker, Spark và checkpoint

Spark `repartitionAndSortWithinPartitions` và stable hashing theo `run_id` phân phối các chunk có thứ tự đến `/v1/pipeline` trên AI Worker; frame Base64 và FPS mẫu giữ nguyên. Driver chỉ nhận offset tổng hợp theo partition sau khi **mọi** executor thành công. PostgreSQL giữ checkpoint tracker/aggregator theo run và output intent trước khi worker ghi Qdrant/ảnh/metadata. Retry drain output intent cũ bằng cùng track ID trước khi nhận frame mới; không chạy ByteTrack lần hai cho frame đã checkpoint. YOLO, ByteTrack, CLIP, OCR, quality score và thuật toán embedding giữ nguyên.

```bash
# Nhiều replica, cổng host được Docker cấp động để không xung đột:
docker compose up -d --scale ai=2
docker compose port --index 1 ai 8100
docker compose port --index 2 ai 8100
docker compose up -d --scale spark-worker=2
```

`TL_AI_WORKER_URLS` là JSON array URL worker, mặc định `["http://ai:8100"]`; Docker DNS phân phối replica phía sau service `ai`. Nếu triển khai các worker có địa chỉ riêng, khai báo tất cả URL, ví dụ `["http://worker-a:8100","http://worker-b:8100"]`. Spark hash `run_id` để chọn URL; khóa hàng run và checkpoint trong PostgreSQL giữ đúng thứ tự cả khi request đến replica khác. Mỗi process AI nạp một bộ model và xử lý một chunk tại một thời điểm. Dùng `TL_AI_CPUS` (mặc định 2), `TL_AI_MEMORY` (3g), `TL_AI_BATCH_SIZE`, `TL_AI_TIMEOUT_SECONDS`, `TL_AI_RETRIES` để giới hạn tài nguyên. Replica tự restart khi process lỗi; health check `/health` hiển thị worker ID, run hiện tại và lỗi gần nhất.

Object Store phải dùng chung giữa API/AI Worker; Spark executor chỉ gửi HTTP và không ghi ảnh. PostgreSQL/Qdrant/Kafka phải truy cập được từ các executor và worker. Cấu hình checkpoint Spark tiếp tục dùng volume `spark-checkpoints`. Không xóa volume này để sửa lỗi xử lý; nếu Kafka mất offset do retention hoặc checkpoint tracker mất/không tương thích phiên bản, pipeline dừng với lỗi rõ ràng. Phục hồi bằng **Xử lý lại** Offline hoặc **gỡ/gán lại** source để tạo run ID mới và replay riêng video đó từ đầu. Không tiếp tục một tracker rỗng với nửa sau video.

Checkpoint Python chỉ được đọc từ PostgreSQL tin cậy, không nhận từ HTTP. Giữ nguyên phiên bản `trackers`, `supervision`, NumPy và cấu hình model/FPS khi phục hồi; fingerprint khác yêu cầu xử lý lại run. Khi nâng cấp từ bản cũ, hoàn tất/dừng các lượt đang chạy trước. Run cũ không có checkpoint cần xử lý lại riêng khi muốn tiếp tục. Kiểm tra gán trùng trước khi nâng cấp:

```sql
SELECT source_id, count(*) FROM runs GROUP BY source_id HAVING count(*) > 1;
SELECT run_id, source_id, error FROM pipeline_cleanup WHERE completed_at IS NULL;
```

Migration sẽ dừng nếu tồn tại gán trùng, giữ nguyên dữ liệu để người vận hành chọn lượt cần gỡ. Kafka ở bản cũ chưa có volume: cần drain các lượt đang chạy trước lần recreate Kafka đầu tiên; volume mới không chứa log cũ trong container.

### Timestamp và giám sát

| Trường | Ý nghĩa |
| --- | --- |
| `offset_ms` | Vị trí trong video, dùng thứ tự và replay; không phải thời gian xử lý |
| `event_time` | `recorded_at` (hoặc thời điểm bắt đầu run) + offset; không đổi khi pause/resume |
| `produced_at` | UTC epoch khi simulator thực sự tạo message |
| `indexed_at` | UTC khi track được ghi vào PostgreSQL sau khi storage/Qdrant xác nhận |

Latency được đo từ `produced_at` đến lúc worker ghi xong các kho, áp dụng cả Offline và Streaming; không lấy `event_time` lịch sử để tính latency. Các máy chạy service cần đồng bộ đồng hồ UTC. `recorded_at` trong manifest giữ quan hệ thời gian giữa camera; nếu không khai báo thì run dùng thời điểm phát, không thể suy ra thời gian ghi hình gốc.

Kafka có volume `kafka-data`, mặc định 3 partition cho frame, retention 48 giờ **hoặc** 2 GiB/partition (ngưỡng đến trước), segment 256 MiB. Điều chỉnh `TL_KAFKA_PARTITIONS`, `TL_KAFKA_RETENTION_BYTES` theo tải và thời gian outage cần chịu được. Một broker dùng replication factor/min ISR = 1; không có khả năng chịu mất broker/disk. Muốn HA cần nhiều broker và tăng replication/min ISR cùng tài nguyên tương ứng. Giữ số partition ổn định khi có run đang hoạt động; `--if-not-exists` không thay partition của topic đã tồn tại.

Trang Giám sát hiển thị lag từng partition = Kafka end offset − offset Spark đã xử lý thành công trong `pipeline_offsets`, throughput, latency và trạng thái endpoint worker. Lag có thể vượt 0 trong lúc micro-batch còn chờ; không lấy committed offset của consumer group làm offset Spark. Cờ `dataLoss` báo offset cần đọc đã nằm trước retention low watermark.

```bash
curl http://localhost:8000/api/pipeline/health
docker compose logs --tail=100 spark-stream ai airflow-scheduler
docker compose exec airflow-scheduler airflow dags list-runs -d trafficlens_offline
docker compose restart ai
docker compose restart spark-stream simulator
```

`/api/pipeline/health` kiểm tra Kafka thực, PostgreSQL, Qdrant, Object Store, worker HTTP và heartbeat Spark/simulator. Airflow chờ các dependency này trước khi bắt đầu Offline. Metadata task timeout/lỗi nằm trong UI Airflow; lỗi worker đi vào log pipeline. Với replica dùng chung một Docker DNS URL, health probe phản ánh endpoint được DNS chọn; muốn quan sát từng replica riêng cần khai báo URL riêng cho từng worker.

Thiết kế tham khảo [Airflow Docker 2.10.5](https://airflow.apache.org/docs/apache-airflow/2.10.5/howto/docker-compose/index.html) và ngữ nghĩa retry của [Spark Structured Streaming foreachBatch](https://spark.apache.org/docs/3.5.8/structured-streaming-programming-guide.html#using-foreach-and-foreachbatch).

### Kiểm thử chấp nhận bằng service thật

Các script `backend/tests/live_stack.py`, `live_workers.py`, `live_cluster.py`, `live_kafka.py` là **opt-in**, không được pytest chạy tự động. Chúng dùng cổng API 18000, database `trafficlens_validation_20261206`, collection `validation_20261206`, topic `validation.*` và object volume riêng. Script gây lỗi worker chỉ chấp nhận container có tiền tố `trafficlens-validation-`. Dùng MP4 thử nghiệm có xe/người thực sự được model nhận diện. Không dùng database triển khai cho các script này.

Với Kafka/PostgreSQL/Qdrant của stack gốc đang chạy, tạo database kiểm thử một lần rồi khởi động validation:

```bash
docker exec trafficlens-postgres-1 psql -U trafficlens -d postgres -c "CREATE DATABASE trafficlens_validation_20261206"
docker exec trafficlens-postgres-1 psql -U trafficlens -d postgres -c "CREATE DATABASE airflow_validation_20261206"
docker volume create trafficlens-validation-objects
docker compose -f docker-compose.validation.yml --profile airflow up -d
# Tạo topic validation.frames (3 partition), validation.control/progress/events (1 partition), RF=1:
docker exec trafficlens-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --create --if-not-exists --topic validation.frames --partitions 3 --replication-factor 1 --config max.message.bytes=8388608
docker exec trafficlens-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --create --if-not-exists --topic validation.control --partitions 1 --replication-factor 1
docker exec trafficlens-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --create --if-not-exists --topic validation.progress --partitions 1 --replication-factor 1
docker exec trafficlens-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --create --if-not-exists --topic validation.events --partitions 1 --replication-factor 1
# Chờ /api/pipeline/health báo ready.
python backend/tests/live_stack.py --video path/to/traffic.mp4 --fault-worker trafficlens-validation-ai
```

Script kiểm tra request gán nguồn đồng thời, chặn hai chế độ, kill/start worker giữa run, hai camera qua DAG thật, replay Kafka, idempotency của track, xóa saved references và chặn frame cũ ghi lại kết quả. `--resume` tiếp tục phần xác minh khi database validation đang có đúng hai run Offline của lần thử bị gián đoạn. Báo cáo JSON được ghi vào `backend/data/live-validation.json` (đã ignore bởi Git).

Để thử hai worker, dừng scheduler validation trong lúc chọn hai run có bucket routing khác nhau, cấu hình `TL_VALIDATION_AI_WORKER_URLS` thành `["http://trafficlens-validation-ai:8100","http://trafficlens-validation-ai2:8100"]`, rồi recreate API/Spark và bật profile `multiworker`. Worker thứ hai dùng model cache đã được worker thứ nhất chuẩn bị:

```bash
docker stop trafficlens-validation-validation-airflow-1
docker compose -f docker-compose.validation.yml --profile multiworker up -d validation-ai2 validation-api validation-spark
python backend/tests/live_workers.py --video path/to/traffic.mp4
```

`live_workers.py` bật lại scheduler sau khi tạo run và yêu cầu quan sát **hai worker ID đang xử lý đồng thời**, rồi chờ DAG xác minh cả hai. Với máy ít RAM, chạy các giai đoạn lần lượt. Dừng scheduler/worker thứ hai sau giai đoạn này, sau đó thử executor container riêng:

```bash
docker compose -f docker-compose.validation.yml -f docker-compose.validation-cluster.yml --profile cluster up -d validation-spark
python backend/tests/live_cluster.py
python backend/tests/live_kafka.py
```

`live_cluster.py` replay một record của run đã hoàn tất, kiểm tra offset thành công và Spark REST xác nhận executor ngoài Driver có task đã chạy. `live_kafka.py` tự tạo broker/volume riêng tại cổng 19093, ghi message, **recreate container**, xác nhận message vẫn còn rồi dừng broker, giữ volume. Các báo cáo nằm trong `backend/data/live-*.json`. Xem [báo cáo triển khai và kiểm thử](backend/VALIDATION.md) để biết các lần chạy thực tế và giới hạn chưa được kiểm chứng.

### C. Dữ liệu UA-DETRAC

Chi tiết ở mục [Dùng UA-DETRAC thay video tự quay](#dùng-ua-detrac-thay-video-tự-quay). Tóm tắt: `backend/scripts/run_detrac_pipeline.sh` (chạy bằng Git Bash) chuẩn bị dữ liệu rồi chạy stack `trafficlens-detrac` gồm postgres + qdrant + kafka + api, **không có AI**: sự kiện lấy từ nhãn XML, nên lượt Offline tạo trong stack này sẽ không bao giờ xong. Muốn AI xử lý video thì bật thêm pipeline:

```bash
docker compose -f docker-compose.yml -f docker-compose.detrac.yml --profile ai-pipeline up -d --build
```

Spark UI của stack này ở `http://localhost:18080`. Hai stack dùng chung cổng 5432, 6333, 9092, 8000: dừng stack đang chạy trước khi bật stack kia.

### Kiểm thử

```bash
npm test                     # 24 kiểm thử nghiệp vụ frontend
npm run build                # TypeScript strict + build production

cd backend
python -m venv .venv         # Windows: py -3.11 -m venv .venv
. .venv/bin/activate         # Windows Git Bash: . .venv/Scripts/activate
pip install -r requirements/dev.txt
pytest -q                    # 68 kiểm thử; test job Spark bỏ qua nếu chưa cài pyspark==3.5.3
```

### Sự cố thường gặp

| Hiện tượng                                                       | Cách xử lý                                                                                                                                  |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Lượt Offline "Đang xử lý" mãi, `indexed: 0`                      | `simulator`, `spark-stream` hoặc `ai` chưa chạy: bật đủ (bước B.1, hoặc `--profile ai-pipeline` với stack DETRAC). Vẫn đứng yên thì bấm **Xử lý lại** |
| Giao diện vẫn hiện dữ liệu mẫu                                   | `.env.local` phải ở thư mục gốc, không phải `backend/`; khởi động lại `npm run dev`                                                         |
| `Bind for 0.0.0.0:5432 failed` hoặc cổng bận                     | Stack khác, PostgreSQL cài sẵn hoặc XAMPP đang giữ cổng 5432/6333/9092/8000/8080                                                            |
| `ai` mãi chưa healthy                                            | Lần đầu phải tải mô hình (cần Internet): xem `docker compose logs ai`                                                                       |
| Gõ tiếng Việt (Unikey/EVKey, Telex/VNI) mất dấu hoặc lặp chữ     | Đã sửa: ô tìm kiếm và ô lọc Kho cá nhân giữ bản nháp ngay trên trình duyệt, chỉ gửi lên server khi ngừng gõ. Tải lại trang để lấy bản mới |
| Kết quả cũ không có trạng thái chuyển động                       | Track lập chỉ mục trước bản cập nhật chưa có dữ liệu này: lượt Offline bấm **Xử lý lại**, lượt Streaming thì Reset rồi phát lại           |
| Tìm "người" ra toàn xe, hoặc câu hỏi bị hiểu thành "Mô tả ngữ nghĩa: người" | Container đang chạy code cũ (image build trước khi cập nhật). Build lại: `docker compose up -d --build`; với stack DETRAC thêm `-f docker-compose.detrac.yml --profile ai-pipeline`. Sau đó bấm **Xử lý lại** cho lượt Offline, hoặc Reset rồi phát lại lượt Streaming, để AI xử lý lại video |

## Stack đã kiểm tra và chuyển đổi

Mã nguồn website gốc là HTML + CSS + JavaScript thuần, không có React/TypeScript/Vite. Bản xuất chuyển giao diện và các luồng tương tác sang React + TypeScript + Vite, React Router (HashRouter), Lucide React và Tailwind CSS 4. CSS gốc được giữ để bảo toàn màu sắc, font, khoảng cách, bố cục và responsive. Tailwind dùng theme/utilities, không bật Preflight để tránh ghi đè thiết kế hiện tại. Các nút/hộp thoại dùng components có sẵn trong `src/components/ui`; không cài thêm shadcn/ui vì không cần thay giao diện.

## Cài đặt và chạy local

Yêu cầu Node.js >= 20.19; khuyến nghị Node.js 22 hoặc 24 và npm. Giải nén ZIP, mở terminal tại thư mục có `package.json`:

```bash
npm install
npm run dev
```

Mở URL Vite in trong terminal (thường là `http://localhost:5173`). Nếu cổng bận, Vite sẽ chọn cổng khác. Windows PowerShell chạy được cùng các lệnh trên; nếu chính sách chặn `npm.ps1`, dùng `npm.cmd install` và `npm.cmd run dev`.

Không cần backend, API key hoặc `.env` để chạy demo. Dữ liệu mẫu có sẵn trong `src/data/seed.ts`.

```bash
npm run build
npm run preview
npm test
npm run format
```

`build` kiểm tra TypeScript strict rồi xuất bản build vào `dist/`. `preview` chỉ phục vụ kiểm tra build trên máy local. `test` chạy các kiểm thử quy tắc Offline/Streaming/Reset. `package-lock.json` đi kèm để dùng `npm ci` khi cần cài đúng phiên bản.

## Cấu trúc mã nguồn

| Thư mục/file                    | Nội dung                                                                                                       |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `src/app/`                      | Router, layout/sidebar, hộp thoại, ngăn lịch sử, toast và quản lý focus                                        |
| `src/pages/`                    | Tổng quan, nguồn video, danh sách/chi tiết camera, tra cứu, chi tiết kết quả, Kho cá nhân, Giám sát, Hướng dẫn |
| `src/components/camera/`        | Bảng lịch sử, hàng chờ, Streaming, pipeline, trình phát và form camera/video                                   |
| `src/components/search/`        | Thẻ kết quả, lịch sử, ghi chú, lưu và bộ sưu tập                                                               |
| `src/components/ui/`            | Button, Icon (Lucide), Field, Tag, Panel, Progress, Empty                                                      |
| `src/data/`                     | Fixture demo, bảng hướng dẫn, nhật ký và dữ liệu Giám sát mẫu                                                  |
| `src/types/index.ts`            | Types cho video, camera, lượt phát, kết quả, lịch sử, dấu trang, bộ sưu tập và command                         |
| `src/services/contracts.ts`     | Giao diện dịch vụ thay thế được                                                                                |
| `src/services/mock/service.ts`  | Các thao tác nghiệp vụ và persistence của prototype                                                            |
| `src/services/mock/pipeline.ts` | Mô phỏng pipeline mỗi giây, độc lập với JSX                                                                    |
| `src/services/selectors.ts`     | Lọc dữ liệu, điều kiện Reset, thống kê và sinh kết quả mẫu                                                     |
| `src/services/fastapi.ts`       | Adapter HTTP cho backend FastAPI theo hợp đồng bên dưới                                                        |
| `src/services/http.ts`          | HTTP client và lỗi API                                                                                         |
| `src/hooks/useTrafficLens.ts`   | Đồng bộ React với service bằng useSyncExternalStore                                                            |
| `src/styles/`                   | CSS gốc + Tailwind theme/utilities + phần tương thích React                                                    |
| `src/utils/`                    | Định dạng, cảnh SVG thủ tục, tải ảnh minh họa                                                                  |

## Chức năng được giữ

- Tổng quan: chỉ số dùng chung với camera, điều hướng, tra cứu nhanh, tìm kiếm gần đây.
- Kho nguồn: chọn nhiều MP4, đọc thời lượng/dung lượng, tìm theo tên, xem trước, xóa nguồn chưa tham chiếu và chọn lại file sau reload.
- Hai lựa chọn từ nguồn: xử lý Offline toàn bộ hoặc thêm tham chiếu vào cuối hàng chờ Streaming, không sao chép file nguồn.
- Camera: tạo/sửa, thẻ thống kê, lịch sử Offline/Streaming, bắt đầu/tạm dừng/tiếp tục, phóng to, tiến độ phát/AI/khung hình, thứ tự hàng chờ và bỏ nguồn khỏi hàng chờ.
- Kafka → Spark → AI → chỉ mục được mô phỏng theo từng giây. Mỗi camera phát một video; nhiều camera chạy đồng thời. Chờ cả phát và AI hoàn tất mới chuyển vào lịch sử và phát nguồn kế tiếp. Hết hàng chờ hiển thị Đã phát hết.
- Tra cứu: văn bản/ảnh tham chiếu, camera/ngày/giờ, gộp khung hình, sắp xếp, phân trang, snapshot kết quả và cập nhật khi có dữ liệu mới. Chỉ dùng phần đã lập chỉ mục; Offline chỉ tìm được sau hoàn tất toàn bộ.
- Chi tiết kết quả: cảnh minh họa, phát/tạm dừng, tua và khung hình lân cận, tìm tương tự, tải PNG minh họa, lưu và mở camera nguồn.
- Kho cá nhân: Tất cả đã lưu, tìm ghi chú, tạo/sửa/xóa bộ sưu tập, gán một kết quả vào nhiều nhóm, bỏ khỏi nhóm, ghi chú và xác nhận bỏ lưu.
- Lịch sử tìm kiếm: dùng lại, xóa từng lượt hoặc xác nhận xóa lịch sử.
- Reset: chỉ cho lượt Streaming đã hoàn tất, có hộp thoại giải thích. Khóa khi có dấu trang/bộ sưu tập tham chiếu; kiểm tra lại ngay lúc xác nhận. Giữ Offline/file nguồn/video khác, chỉ xóa chỉ mục lượt chọn và đưa về cuối hàng chờ; DB mô phỏng giảm và tăng lại theo tiến độ. Không có phát lại giữ dữ liệu cũ, xóa dữ liệu xử lý riêng hoặc Reset toàn bộ DB.
- Xử lý lại (Offline): mỗi dòng Offline trong lịch sử camera có nút này, kèm hộp thoại giải thích. Dùng được cả với lượt đã xong lẫn lượt đang kẹt ở "Đang xử lý". Lệnh xóa chỉ mục cũ và thay bằng một lượt mới, mã mới, ở cùng vị trí rồi cho AI chạy lại từ đầu. Khóa khi có dấu trang hoặc bộ sưu tập tham chiếu, hoặc khi thiếu file nguồn; điều kiện này được kiểm tra lại ngay lúc xác nhận.
- Giám sát: chỉ số camera/khung hình chờ dùng chung với service; biểu đồ, độ trễ và nhật ký còn là ví dụ giao diện, có lọc mức độ.
- Hướng dẫn màn hình và quy tắc, menu responsive, Escape và focus trap cho hộp thoại.

## Phân biệt demo với dữ liệu thực tế

Đây là frontend prototype. Không có Kafka, Spark, mô hình AI, embedding hay database thật trong ZIP. Các cảnh SVG, điểm tương đồng, kết quả tìm kiếm và số khung hình là mô phỏng. Video tải lên được phát từ file thật đã chọn nhưng không được AI phân tích; kết quả sinh cho file này được ghi rõ là “Khung hình mô phỏng”. Tìm bằng ảnh không chạy mô hình so khớp thật.

Dữ liệu mẫu không kèm MP4 thật; minh họa SVG nằm trong source, không phụ thuộc CDN. Có thể tải MP4 của nhóm vào Kho nguồn để thử trình phát thật. File được tham chiếu bằng object URL, không upload lên server trong chế độ mock. Metadata và trạng thái được lưu trong localStorage (`trafficlens_ui_v3`); reload cần chọn lại đúng file theo tên và dung lượng để phát. Camera chuyển về tạm dừng sau reload. Tiến độ chạy trong tab khi ứng dụng mở, có thể bị trình duyệt tiết lưu ở nền; đóng tab không tiếp tục xử lý.

## Chuẩn bị tích hợp FastAPI

Mặc định dùng `MockTrafficLensService`. Pages/components không gọi `fetch` trực tiếp. Tầng thay thế là `TrafficLensService` trong `contracts.ts`, chọn implementation tại `services/index.ts`.

`FastApiTrafficLensService` là adapter chuẩn bị sẵn, **chưa có backend thực đi kèm và chưa kiểm thử kết nối backend**. Để dùng, triển khai hợp đồng API sau rồi tạo `.env.local` từ `.env.example`:

```dotenv
VITE_SERVICE_MODE=api
VITE_API_BASE_URL=http://localhost:8000/api
```

Khởi động lại Vite sau khi đổi env. Các biến `VITE_*` là cấu hình công khai trong frontend; không đặt token, mật khẩu hoặc API key vào đây.

| Endpoint đề xuất     | Hợp đồng                                                                     |
| -------------------- | ---------------------------------------------------------------------------- |
| `GET /api/state`     | Trả JSON đúng type `AppState`; adapter cập nhật mỗi giây                     |
| `POST /api/commands` | Nhận một `DomainCommand` phân biệt theo `type`; trả 2xx/204 hoặc lỗi 4xx/5xx |
| `POST /api/videos`   | Nhận multipart field `files` (nhiều file); sau đó GET state                  |

Nếu nhóm đã có REST endpoints khác, chỉ sửa `fastapi.ts` để ánh xạ command thành endpoints đó, không cần viết lại pages. Các loại command và payload nằm trong `src/types/index.ts`. Ví dụ:

```json
{ "type": "queue.add", "cameraId": "CAM-01", "sourceIds": ["s1", "s2"] }
```

Backend cần trả URL video phục vụ HTTP thay cho browser object URL (`SourceVideo.objectUrl` ở prototype); nên đổi DTO thành `playbackUrl` khi chuẩn hóa API. Backend phải sở hữu tiến độ pipeline, hàng chờ, kiểm tra quyền và transaction Reset. Khi Reset cần kiểm tra tham chiếu đã lưu ngay trong transaction để tránh race condition. Service phía frontend chỉ minh họa những quy tắc này.

Cấu hình CORS của FastAPI cho origin Vite (ví dụ `http://localhost:5173`). Không bật cookie/credentials hoặc thêm xác thực giả khi chưa có thiết kế xác thực từ backend.

## Kết quả kiểm tra bản xuất

- `npm install`: thành công.
- Vite dev server (`npm run dev`): khởi động được, tải trang local thành công và bấm thử các màn hình bằng trình duyệt.
- `npm run build`: TypeScript strict và Vite production build thành công.
- `npm test`: 12 kiểm thử nghiệp vụ thành công (hàng chờ, Offline, tuần tự Streaming/AI, pause/resume, đa camera, chỉ mục, Reset, tham chiếu đã lưu, bộ sưu tập, lịch sử và bảo vệ nguồn).
- Kiểm tra giao diện local: Tổng quan, nguồn video/chọn camera Offline, tiến độ Offline, phóng to Streaming, tra cứu, lưu/xem kết quả, tạo bộ sưu tập và lọc nhật ký Giám sát.

Các lệnh được xác minh với Node.js 24 / npm 11 trên môi trường Linux. Chưa kiểm thử mọi trình duyệt hoặc mọi phiên bản Windows. Bộ ZIP không chứa node_modules, bản build dist, thông tin triển khai, API key, token, dữ liệu trình duyệt hay MP4 cá nhân. Chỉ chứa mã nguồn, cấu hình công khai, package-lock và tài liệu.

---

# Backend TrafficLens (Giai đoạn 2)

Phần này được **bổ sung** cho bản frontend ở trên; toàn bộ nội dung và chế độ mock cũ giữ nguyên. Khi chạy `npm run dev` không cấu hình gì, giao diện vẫn dùng `MockTrafficLensService` như trước. Khi đặt `VITE_SERVICE_MODE=api`, giao diện gọi backend thật trong thư mục `backend/`.

## Kiến trúc

```
Tải MP4 ─► FastAPI ─► Kho đối tượng (video gốc) + PostgreSQL (metadata)
              │ tl.control (start / pause / stop theo lượt phát)
              ▼
     Virtual Camera Simulator ── giải mã, phát 1× (Offline: nhanh hơn), lấy mẫu TL_SAMPLE_FPS ảnh/giây,
              │                   gắn nhãn thời gian sự kiện tại nguồn
              │ tl.frames (khóa = mã camera)
              ▼
     Spark Structured Streaming ── micro-batch, checkpoint offset Kafka (phát lại kiểu Kappa)
              │  └─► AI Service: YOLOv8n + ByteTrack + CLIP (màu zero-shot, vector ngoại hình) [+ PaddleOCR]
              ▼
     Gộp quỹ đạo (bỏ phiếu loại xe/màu/biển số, ảnh đại diện, hướng) → PostgreSQL + Qdrant + kho đối tượng
     Liên kết liên camera trực tuyến (topo + cửa sổ thời gian + Re-ID + biển số) → định danh toàn cục
              │ tl.progress / tl.events
              ▼
     FastAPI dựng AppState → GET /api/state (frontend đọc mỗi giây)
```

| Thư mục/file                     | Vai trò                                                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `backend/trafficlens/api/`       | FastAPI: `GET /api/state`, `POST /api/commands`, `POST /api/videos`, phát video có HTTP Range, ảnh minh chứng             |
| `backend/trafficlens/services/`  | Nghiệp vụ: lệnh (port từ `mock/service.ts`), điều phối camera ảo, tìm kiếm lai, truy vết, giám sát                        |
| `backend/trafficlens/nlq/`       | Hiểu câu hỏi tiếng Việt (có/không dấu) và tiếng Anh → biểu diễn trung gian JSON; LLM tùy chọn, luật là phương án dự phòng |
| `backend/trafficlens/pipeline/`  | Hợp đồng thông điệp Kafka, gộp quỹ đạo, liên kết liên camera, xử lý micro-batch                                           |
| `backend/trafficlens/simulator/` | Camera ảo phát video đã tải lên thành luồng khung hình                                                                    |
| `backend/trafficlens/ai/`        | Dịch vụ suy luận (phát hiện, theo dõi, vector, màu, OCR)                                                                  |
| `backend/spark/stream_job.py`    | Job Spark Structured Streaming                                                                                            |
| `backend/config/dataset.yaml`    | Danh mục camera, từ điển địa danh, đồ thị topo camera, thời điểm ghi hình gốc của từng video                              |
| `backend/tests/`                 | 68 kiểm thử pytest (quy tắc nghiệp vụ, API, parser, pipeline đầu–cuối, job Spark, độ bền khi AI chậm/lỗi, chuyển động, xử lý lại) |
| `docker-compose.yml`             | Toàn bộ hạ tầng: Kafka (KRaft), Spark master/worker/driver, PostgreSQL, Qdrant, kho đối tượng, AI, API, simulator         |

## Chạy bằng Docker

Yêu cầu: Docker Desktop/Engine có Compose v2, khoảng 10–12 GB RAM trống, Internet ở lần chạy đầu (tải image, YOLOv8n từ GitHub, mô hình CLIP từ Hugging Face, gói Kafka cho Spark từ Maven).

```bash
docker compose up -d --build          # lần đầu build lâu (PyTorch CPU, Spark)
docker compose ps                     # chờ ai = healthy, spark-stream = running
docker compose logs -f api spark-stream simulator
```

Sau đó chạy frontend ở chế độ backend:

```bash
cp .env.example .env.local            # rồi sửa VITE_SERVICE_MODE=api
npm install
npm run dev
```

Giao diện quản trị phụ: Spark UI `http://localhost:8080`, MinIO console `http://localhost:9001` (chỉ khi bật profile `s3`; trafficlens / trafficlens-secret), Qdrant `http://localhost:6333/dashboard`, tài liệu API `http://localhost:8000/docs`.

### Kho đối tượng: volume cục bộ hoặc MinIO

MinIO đã gỡ image `minio/minio` khỏi Docker Hub nên `docker pull minio/minio` báo `pull access denied`. Vì vậy mặc định video gốc và ảnh minh chứng được lưu trong volume Docker dùng chung `object-store` (`TL_STORAGE_BACKEND=local`), không cần thêm image nào.

Nếu muốn dùng kho tương thích S3 như mô tả ở mục 2.8.5, bật profile `s3` (dùng bản MinIO do Chainguard build):

```bash
TL_STORAGE_BACKEND=s3 docker compose --profile s3 up -d --build
```

Hai chế độ dùng chung toàn bộ code; chỉ khác lớp `LocalObjectStore` và `S3ObjectStore` trong `backend/trafficlens/infra/storage.py`. Đổi chế độ sau khi đã có dữ liệu thì cần tải lại video.

Tùy chọn (đặt trong `.env` cạnh `docker-compose.yml`):

| Biến                                                   | Mặc định                    | Ý nghĩa                                                                                                                                      |
| ------------------------------------------------------ | --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `TL_SAMPLE_FPS`                                        | `2`                         | Số ảnh/giây camera ảo gửi vào pipeline                                                                                                       |
| `TL_WITH_OCR`                                          | `false`                     | `true` để build kèm PaddleOCR và nhận dạng biển số                                                                                           |
| `TL_DEVICE`                                            | `cpu`                       | `cuda` nếu build AI image với PyTorch CUDA (`TORCH_INDEX`)                                                                                   |
| `TL_LLM_BASE_URL`, `TL_LLM_API_KEY`, `TL_LLM_MODEL`    | trống                       | Endpoint tương thích OpenAI để phân tích câu hỏi bằng LLM; trống thì dùng bộ phân tích theo luật                                             |
| `TL_LLM_LOCAL`, `TL_LLM_MODEL`                         | `false`, trống              | `TL_LLM_LOCAL=true` dùng LLM local qua Hugging Face (mặc định `Qwen/Qwen2.5-1.5B-Instruct`, hỗ trợ tiếng Việt) thay cho endpoint HTTP; notebook Kaggle đã bật sẵn |
| `TL_PUBLIC_API_URL`                                    | `http://localhost:8000/api` | Địa chỉ trình duyệt dùng để tải video/ảnh từ backend                                                                                         |
| `TL_AI_BATCH_SIZE`, `TL_SPARK_MAX_OFFSETS_PER_TRIGGER` | `16`, `32`                  | Số khung hình mỗi lần gọi AI và mỗi micro-batch Spark; giảm nếu máy yếu                                                                      |
| `TL_AI_TIMEOUT_SECONDS`, `TL_AI_RETRIES`               | `180`, `3`                  | Thời gian chờ và số lần thử lại khi AI chậm; quá số lần thử, đoạn khung hình được bỏ qua và ghi lỗi ở trang Giám sát, lượt phát vẫn hoàn tất |

## Kịch bản demo đồ án

1. Khai báo trong `backend/config/dataset.yaml` các camera, cạnh topo (camera nào đi tới camera nào, sau bao nhiêu giây) và `recorded_at` cho từng file video. **Truy vết liên camera chỉ có ý nghĩa khi các video thật sự quay cùng một dòng xe ở các điểm khác nhau** (ví dụ CityFlow/AI City Challenge) và có thời điểm ghi hình gốc; nếu không khai báo, thời điểm sự kiện là lúc bấm phát.
2. Kho nguồn → Tải video lên (MP4 H.264). Video được lưu ở kho đối tượng và phát lại bằng URL của backend.
3. Với mỗi camera: **Xử lý Offline** (nạp nhanh dữ liệu lịch sử) hoặc **Thêm Streaming** rồi bấm Bắt đầu để xem camera ảo phát 1× và 5 chặng Camera → Kafka → Spark → AI → DB tăng dần theo số đo thật.
4. Tra cứu thông minh bằng câu hỏi tự nhiên, ví dụ:
   - `xe tải màu trắng ở giao lộ A từ 7 giờ đến 8 giờ sáng nay`
   - `có bao nhiêu xe máy qua đại lộ B chiều hôm qua` (ý định thống kê)
   - `xe biển số 51C-123.45` / `biển số 51C*` (cần bật OCR)
   - `ô tô màu đỏ có thùng phủ bạt` (phần mô tả mở được xếp hạng bằng vector CLIP)
   - `xe tải màu xanh qua giao lộ A rồi đi đâu?` (ý định truy vết)
   - `xe buýt dừng trạm`, `người đứng chờ xe buýt`, `xe máy đang chuyển động`, `người đi bộ` (trạng thái chuyển động, xem mục dưới)
     Khung "Hệ thống hiểu câu hỏi của bạn là" hiển thị biểu diễn trung gian để người dùng kiểm tra.
5. Ở chi tiết kết quả: xem đoạn video gốc quanh thời điểm phát hiện, ảnh minh chứng, bấm **Truy vết phương tiện này** để mở trang Truy vết (lộ trình qua các camera kèm điểm tin cậy).
6. Giám sát hệ thống: trạng thái 5 thành phần, tốc độ tiếp nhận/xử lý, độ trễ lập chỉ mục và tìm kiếm đo thật, nhật ký pipeline.

## Tra cứu đối tượng đang chuyển động

Ngoài 5 loại xe, bộ phát hiện giữ thêm lớp `person` của COCO. Khi một quỹ đạo kết thúc, bộ gộp quỹ đạo gắn thêm:

- **Trạng thái chuyển động** (`motion`): `moving` (đang chuyển động), `stopped` (đứng yên ít nhất 80% thời gian xuất hiện), `stop_go` (có dừng rồi đi tiếp). Tốc độ đo bằng số lần kích thước đối tượng mỗi giây: độ dịch tâm khung chia cho căn diện tích khung, cộng thay đổi kích thước khi đối tượng đi về phía camera. Nhờ vậy cùng một ngưỡng dùng được cho người ở gần và xe buýt ở xa. Dưới `TL_MOTION_STILL_SPEED` (mặc định 0,25) là đứng yên; đứng yên tổng cộng từ `TL_MOTION_MIN_STOP_SECONDS` (mặc định 3 giây) trở lên mới tính là có dừng.
- **Hành vi** (`activity`): `bus_stop` (xe buýt có dừng), `walking` (người di chuyển với tốc độ đi bộ), `standing` (người đứng yên), `waiting_bus` (người đứng yên trong lúc có xe buýt dừng trong cùng video, lệch tối đa 2 giây).
- Người ngồi trên xe máy/xe đạp (≥ 25% khung người nằm trong khung xe) hoặc ngồi trong ô tô/xe buýt (≥ 60%) bị loại trước khi theo dõi, để người lái xe máy không bị tính là người đi bộ.

| Câu hỏi                                                    | Hệ thống hiểu là                                                                                       |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `xe buýt dừng trạm`, `xe buýt đón trả khách`               | Xe buýt + đang dừng (gồm cả `stopped` và `stop_go`)                                                    |
| `ô tô đang chuyển động`, `xe máy đang chạy`                | Ô tô / xe máy + đang chuyển động (gồm cả `moving` và `stop_go`)                                        |
| `xe đạp đang chuyển động`, `người đạp xe`                  | Xe đạp + đang chuyển động                                                                              |
| `người đi bộ`                                              | Người + đang chuyển động                                                                               |
| `người đứng chờ xe buýt`, `người đứng ở trạm xe buýt`      | Người + đứng yên + chờ xe buýt; nếu không có ai đứng đúng lúc xe buýt dừng thì hiện người đang đứng, kèm ghi chú |
| `có bao nhiêu xe tải đang dừng`                            | Thống kê xe tải có dừng                                                                                |

Khi viết không dấu, "dung" có thể là dừng, đứng hoặc đúng, nên chỉ được hiểu là dừng/đứng khi đi ngay sau một từ chỉ đối tượng (`xe buyt dung`, `nguoi dung cho`) hoặc nằm trong cụm có nghĩa rõ (`dung tram`, `dung lai`). Kết quả hiển thị trạng thái trong tiêu đề (ví dụ "Xe buýt màu vàng · dừng đón/trả khách") và ở trang chi tiết (thêm số giây đứng yên).

Nâng cấp từ CSDL cũ không cần xóa volume: lúc khởi động, API và Spark tự thêm các cột `motion`, `stop_seconds`, `activity` vào bảng `tracks`. Các track lập chỉ mục trước đó không có trạng thái chuyển động cho tới khi video được xử lý lại. Muốn đổi ngưỡng khi chạy bằng Docker, thêm `TL_MOTION_STILL_SPEED` hoặc `TL_MOTION_MIN_STOP_SECONDS` vào `x-backend-env` trong `docker-compose.yml`.

## Phát triển và kiểm thử backend không cần Docker

```bash
cd backend
python -m venv .venv && . .venv/bin/activate
pip install -r requirements/dev.txt
pytest -q                     # thêm `pip install pyspark==3.5.3` để chạy cả test job Spark
```

Các test thay YOLO/CLIP bằng mô hình giả xác định (phát hiện khối sáng, vector theo màu) nhưng chạy thật ByteTrack, simulator, bộ xử lý micro-batch, PostgreSQL/SQLite, Qdrant (chế độ in-memory), lưu trữ đối tượng và API.

## Thay đổi phía frontend (chỉ bổ sung)

- `src/types/index.ts`: thêm trường tùy chọn (`results`, `trace`, `monitor`, `search.parsed`, `search.stats`, `thumbnailUrl`, `vehicleType`, `color`, `plate`, `globalId`…) và lệnh `trace.start`, `trace.clear`.
- `getResults()` dùng `state.results` của backend khi có; chế độ mock vẫn sinh kết quả minh họa như cũ.
- `http.ts` hiển thị thông báo lỗi tiếng Việt từ `{"detail": ...}` của FastAPI.
- Thêm `QueryInsight`, `ResultMedia`, `EvidenceVideo`, `LiveRateChart`, trang `TracePage` (menu "Truy vết"); Tra cứu, Chi tiết kết quả và Giám sát hiển thị dữ liệu thật khi có backend, giữ nguyên hiển thị mô phỏng khi chạy mock.
- `src/hooks/useDraft.ts`: ô tìm kiếm và ô lọc Kho cá nhân sửa trên bản nháp cục bộ, gửi lên server sau 350 ms ngừng gõ (không gửi giữa lúc bộ gõ đang ghép chữ). Trước đây giá trị ô nhập chờ vòng POST/GET của từng phím nên bộ gõ tiếng Việt mất dấu hoặc lặp chữ.
- Hiển thị trạng thái chuyển động và hành vi (`motion`, `activity`, `stopSeconds`) trong khung phân tích câu hỏi và trang chi tiết kết quả; dữ liệu mẫu có thêm các cảnh xe buýt dừng trạm, người đi bộ, người đứng chờ xe buýt.

## Giới hạn đã biết

- Tìm bằng ảnh nhận diện và cắt đối tượng chính, lọc cùng loại/camera/thời gian trước khi lấy ứng viên, rồi xếp hạng lại bằng màu hỗ trợ và chi tiết ảnh có đối chiếu hình học. Màu chưa rõ không chặn tìm kiếm và không loại ứng viên. `dualbranch` bổ sung so khớp từng ảnh cắt và Re-ID khi có trọng số cùng phiên bản. Khi gộp kết quả ảnh, hai xe chỉ giống loại/màu không bị gộp chung. Màu được ước lượng trên vùng tiền cảnh, loại vùng người lái nếu biết và bầu theo chất lượng các khung; đây chưa phải mặt nạ vỏ xe chuyên biệt. Chi tiết, cấu hình và cách đánh giá: [tìm ảnh và màu xe](backend/docs/image-appearance.md).
- Bộ mặc định hiện đã tích hợp checkpoint/code fine-tune từ `another project/master` (copy vào `backend/models/`): detector YOLO 2 lớp `xe_may`/`o_to` (ánh xạ sang `motorcycle`/`car`), DeepSORT (`backend/trafficlens/ai/deep_sort/`) và Re-ID OSNet x1.0 / MobileNetV2 x1.0 / MobileNetV2-bottle (`backend/trafficlens/ai/reid.py`), chọn qua `TL_EMBEDDING_BACKEND=reid|clip`, `TL_REID_MODEL`, `TL_TRACKER_BACKEND=deepsort|bytetrack`. Khi dùng Re-ID, Qdrant lưu vector ngoại hình OSNet/MobileNetV2 (512/1280 chiều, tự đồng bộ `TL_VECTOR_DIM`), còn màu xe vẫn phân loại zero-shot bằng CLIP; phần mô tả mở không xếp hạng ngữ nghĩa trong chế độ Re-ID (đặt `TL_EMBEDDING_BACKEND=clip` để quay lại CLIP như cũ). Detector 2 lớp chỉ phát hiện ô tô và xe máy; đặt `TL_DETECTOR_WEIGHTS=yolov8n.pt` nếu cần bus/truck/người.
- Màu xe được CLIP phân loại trên vùng tiền cảnh (GrabCut loại nền/viền), chỉ nhận khi `colorConf >= TL_COLOR_MIN_CONF=0.4`, sau đó bỏ phiếu trên tối đa 5 khung hình chất lượng nhất; nếu các khung hình mâu thuẫn (<60% đồng thuận) thì màu để trống thay vì gán bừa. Có thể tắt tiền cảnh bằng `TL_FOREGROUND_COLOR=false`.
- Multi-shot Re-ID: mỗi track lưu riêng tối đa 8 embedding (`TL_MAX_SHOT_EMBEDDINGS=8`) của các crop chất lượng tốt nhất trong payload Qdrant (feature bank), thay vì chỉ so một vector trung bình. Engine giữ shot đầu tiên, các shot cải thiện chất lượng ≥15%, và các góc nhìn tốt (chất lượng ≥85% shot tốt nhất, cách nhau ≥500ms) để feature bank có nhiều góc/pose. Khi liên kết/truy vết, mỗi shot của seed được so với shot khớp nhất của ứng viên rồi lấy trung bình top-2 shot tốt nhất (bỏ phiếu); vector trung bình vẫn được lưu làm vector chính để tìm kiếm/tương thích ngược.
- Liên kết/truy vết Re-ID dùng ngưỡng cosine tối thiểu `TL_REID_MIN_SIMILARITY=0.7` (theo master), chỉ ghép cùng loại xe (`TL_LINK_SAME_TYPE_ONLY=true`), chỉ ghép màu tương thích khi cả hai màu đủ tin cậy (`TL_LINK_SAME_COLOR_ONLY=true`, `TL_LINK_COLOR_MIN_CONFIDENCE=0.2`; white/gray/silver và red/orange/brown được coi là gần nhau) và giới hạn mỗi định danh không bị dùng lại cho nhiều track trong cùng camera. Nếu vẫn ghép nhầm nhiều, tăng `TL_REID_MIN_SIMILARITY` lên 0.75–0.78; nếu bỏ sót nhiều, giảm về 0.65–0.68 hoặc tắt lọc màu. Báo cáo gốc cũng chỉ đạt Precision ~55.56% / Recall ~83.34% trên đoạn 20 giây nên một phần sai số là giới hạn của mô hình/thuật toán.
- Overlay `aifix`, `dualbranch` (`npm run dev:offline`) và `viclip` được viết cho CLIP + ByteTrack + YOLOv8n, nên `docker-compose.aifix.yml` và `docker-compose.viclip.yml` đặt sẵn `TL_EMBEDDING_BACKEND=clip`, `TL_TRACKER_BACKEND=bytetrack`, `TL_DETECTOR_WEIGHTS=/models/yolov8n.pt`. Vector CLIP và OSNet cùng 512 chiều nhưng không so sánh được với nhau: khi đổi `TL_EMBEDDING_BACKEND` trên một stack đã có dữ liệu, dùng `TL_QDRANT_COLLECTION` khác hoặc xử lý lại toàn bộ video.
- Màu xe phân loại zero-shot bằng CLIP; OCR biển số chạy trên ảnh cắt của xe (chưa có bộ phát hiện biển số riêng) nên độ chính xác phụ thuộc góc quay.
- Trạng thái giao diện (`ui`, `search`, lịch sử) là một người dùng, đúng như hợp đồng `AppState` của frontend. API chạy một worker để giữ thứ tự cập nhật tiến độ.
- Trên CPU, nên giữ `TL_SAMPLE_FPS` = 1–2 và 2–3 camera Streaming cùng lúc. Phát hiện thêm người làm tăng số ảnh cắt phải chạy CLIP ở cảnh đông người.
- Chưa có bản đồ vị trí trạm xe buýt: "xe buýt dừng trạm" là xe buýt đứng yên từ 3 giây ở bất kỳ đâu trong khung hình (dừng đèn đỏ cũng tính). "Chờ xe buýt" chỉ dựa vào thời gian (người đứng yên đúng lúc có xe buýt dừng trong cùng video), chưa xét khoảng cách giữa người và xe.
- YOLOv8n hay bỏ sót người ở xa hoặc bị che; màu của người là màu quần áo phân loại zero-shot bằng CLIP. Với video UA-DETRAC (người cao khoảng 25–40 px, lấy mẫu 2 ảnh/giây), quỹ đạo của người trong đám đông ở trạm hay bị đứt: một người có thể thành vài track ngắn, và nhiều người đứng không được giữ lại. Tăng `TL_SAMPLE_FPS` hoặc dùng mô hình lớn hơn (`TL_DETECTOR_WEIGHTS=yolov8s.pt`) sẽ tốt hơn nhưng chậm hơn trên CPU.

## Chuẩn bị dữ liệu thật (UA-DETRAC, OpenStreetMap)

Các bộ công cụ `DETRAC-MOT-toolkit`, `DETRAC-Test-Det`, `DETRAC-Test-Tra` chỉ gồm script MATLAB và file chạy Windows để chấm điểm, **không có ảnh và nhãn**. Cần tải thêm từ trang dự án UA-DETRAC (https://sites.google.com/view/daweidu/projects/ua-detrac): `DETRAC-Images` (ảnh từng khung hình) và `DETRAC-Annos` (nhãn XML). Giải nén vào `backend/data/raw/ua-detrac/` (thư mục `data/` không được commit).

```bash
cd backend
pip install -r requirements/dev.txt            # và cài ffmpeg trên máy

# 1. Ảnh từng khung hình → MP4 H.264 để tải lên TrafficLens (25 fps, 960x540)
python scripts/detrac_to_mp4.py --images data/raw/ua-detrac/Insight-MVT_Annotation_Test \
  --out data/raw/ua-detrac/mp4 --sequences MVI_39031 MVI_39051 MVI_39211 --max-seconds 60

# 2. Nhãn XML → ground truth MOTChallenge (để đo HOTA/MOTA/IDF1 bằng TrackEval)
python scripts/detrac_xml_to_mot.py --xml data/raw/ua-detrac/DETRAC-Test-Annotations-XML \
  --out data/ground_truth/mot --sequences MVI_39031 MVI_39051 MVI_39211

# 3. Ghi nguồn gốc từng video (sha256, nguồn, giấy phép)
python scripts/build_manifest.py --root data/raw/ua-detrac/mp4 --manifest data/raw/manifest.csv \
  --source ua-detrac --license "UA-DETRAC, research use; cite Wen et al., CVIU 2020" \
  --url "https://sites.google.com/view/daweidu/projects/ua-detrac"

# 4. Tên đường thật quanh vị trí camera từ OpenStreetMap (Overpass API)
#    data/cameras.csv:  camera_id,name,lat,lng   (lấy tọa độ trên openstreetmap.org)
python scripts/osm_lookup.py --cameras data/cameras.csv --out data/osm
#    → data/osm/dataset_cameras.yaml: dán vào phần cameras của config/dataset.yaml
#    → data/osm/cameras.geojson: mở bằng https://geojson.io để kiểm tra vị trí
```

UA-DETRAC quay ở 27 địa điểm khác nhau tại Bắc Kinh và Thiên Tân, mỗi sequence là **một camera độc lập**. Bộ này dùng để đo phát hiện, theo dõi trong một camera và tra cứu; **không dùng để đo truy vết nhiều camera**. Nếu gắn các sequence này vào tọa độ ở Việt Nam để demo bản đồ, phải ghi rõ trong báo cáo đó là "vị trí giả lập". Dữ liệu đường: © OpenStreetMap contributors (ODbL).

## Dùng UA-DETRAC thay video tự quay

Lớp tích hợp (overlay) chạy 3 sequence UA-DETRAC `MVI_20011`, `MVI_20012`, `MVI_20032` từ đầu đến cuối: dữ liệu → MP4 → manifest → OpenStreetMap → PostGIS → REST API GeoJSON. **Không sửa file nào của mã gốc**: mọi thứ nằm trong `backend/scripts/detrac/`, `backend/scripts/run_detrac_pipeline.sh`, `docker-compose.detrac.yml` (Compose override) và `backend/config/dataset.detrac.yaml` (sinh tự động); các công cụ gốc `build_manifest.py`, `osm_lookup.py`, `detrac_to_mp4.py` được gọi lại nguyên vẹn.

**Cần có:** Python ≥ 3.11, ffmpeg + ffprobe (Windows: `winget install Gyan.FFmpeg.Essentials`), Docker Desktop (Compose v2), curl. Trên Windows chạy bằng Git Bash.

**Tải dữ liệu (chỉ 2 file, không giải nén cả bộ ~15 GB):** từ trang dự án UA-DETRAC (https://sites.google.com/view/daweidu/projects/ua-detrac) tải `DETRAC-Images.zip` (hoặc `DETRAC-train-data.zip`) và `DETRAC-Train-Annotations-XML.zip`, để chung một thư mục (mặc định `~/Downloads`, hoặc đặt `DETRAC_ZIP_DIR`). Bước 1 chỉ đọc đúng 3 sequence trong file zip (~150 MB). Thiếu file thì script dừng và in hướng dẫn tải, không tự tải bộ dữ liệu lớn.

**Chạy một lệnh** (chạy lại nhiều lần không lỗi: bước nào đã xong và hợp lệ thì giữ nguyên):

```bash
backend/scripts/run_detrac_pipeline.sh            # bước 1 → 6
backend/scripts/run_detrac_pipeline.sh 1 2 3 4    # chỉ chuẩn bị dữ liệu, không cần Docker
DETRAC_ZIP_DIR=/d/datasets backend/scripts/run_detrac_pipeline.sh   # zip ở thư mục khác
```

Tùy chọn khác: chép `backend/scripts/detrac/detrac.env.example` thành `backend/.env.detrac` (đã bị git bỏ qua) rồi sửa.

| Bước | Script | Kết quả |
|---|---|---|
| 1 | `scripts/detrac/fetch_detrac.py` | `backend/data/raw/detrac/<SEQ>/imgXXXXX.jpg`, `<SEQ>.xml` |
| 2 | `scripts/detrac/detrac_to_mp4.py` (gọi `scripts/detrac_to_mp4.py`) | `backend/data/processed/videos/<SEQ>.mp4` (H.264, 25 fps, 960x540), kiểm tra bằng ffprobe |
| 3 | `scripts/detrac/detrac_manifest_adapter.py` (gọi `scripts/build_manifest.py`) | `backend/data/manifest.detrac.csv` (sha256, nguồn, giấy phép), `manifest.detrac.jsonl` (fps, frame_count, resolution, đường dẫn) |
| 4 | `scripts/detrac/run_detrac_osm.py` (gọi `scripts/osm_lookup.py`) | `backend/data/osm/<SEQ>.geojson`, `backend/config/dataset.detrac.yaml` |
| 5 | `scripts/detrac/alembic` (migration `0001_detrac_events`) | bảng PostGIS `events`: GiST(`geom`), B-tree(`type, start_time`), B-tree(`status, start_time`) |
| 6 | `docker-compose.detrac.yml` + `scripts/detrac/ingest_detrac_events.py` | 3 video vào kho nguồn qua `POST /api/videos`; sự kiện vào `events`; `GET /api/events` |

**Chạy tay bước 5–6** (từ thư mục gốc của repo):

```bash
docker compose -f docker-compose.yml -f docker-compose.detrac.yml up -d --build --wait
(cd backend && .venv/Scripts/python -m alembic -c scripts/detrac/alembic.ini upgrade head)   # Linux/macOS: .venv/bin/python
MSYS_NO_PATHCONV=1 docker compose -f docker-compose.yml -f docker-compose.detrac.yml exec -T api \
  python -I /opt/detrac/ingest_detrac_events.py            # MSYS_NO_PATHCONV: Git Bash không đổi đường dẫn /opt/...

curl "http://localhost:8000/api/events?bbox=116.30,39.85,116.50,39.95&time_range=2026-11-30T00:00:00Z/2026-11-30T23:59:59Z"
#   → 200, application/geo+json, FeatureCollection: 25 sự kiện của 3 sequence
#   bbox = minLng,minLat,maxLng,maxLat (WGS84); time_range = <đầu>/<cuối> ISO 8601 ('..' = không giới hạn);
#   lọc thêm: type, status, source, limit (≤ 5000). Giờ UTC viết "Z" (dấu "+" phải mã hóa thành %2B).
```

Dừng: `docker compose -f docker-compose.yml -f docker-compose.detrac.yml down` (thêm `-v` để xóa dữ liệu của stack DETRAC).

**Cần biết:**

- Stack DETRAC là project Compose riêng (`trafficlens-detrac`): container, volume và image riêng, dữ liệu của stack gốc không bị đụng tới. Hai stack dùng chung cổng 5432/6333/9092/8000 nên chỉ chạy một stack mỗi lúc.
- Mặc định chỉ chạy postgres (PostGIS) + qdrant + kafka + api, vì sự kiện lấy từ nhãn UA-DETRAC. Muốn cả pipeline AI (YOLO, Spark) xử lý 3 video: thêm `--profile ai-pipeline` vào lệnh `up` (build image AI/Spark lần đầu rất lâu).
- Sự kiện suy ra từ nhãn XML theo luật cố định (`ingest_detrac_events.py`): `traffic_density` (cửa sổ 5 giây, số xe trung bình mỗi khung: < 6 thấp, < 11 trung bình, còn lại cao), `stopped_vehicle` (thuộc tính speed < 0,5 px/khung trong ≥ 2 giây), `heavy_vehicle` (xe buýt, xe loại "others").
- **Vị trí và thời gian là giả lập.** UA-DETRAC không có GPS và thời điểm quay: mỗi sequence được đặt tại một giao lộ có thật ở Bắc Kinh (Đông Đơn, Tây Đơn, Đông Tứ; tọa độ WGS84 lấy từ các nút OSM chung của hai trục đường, xem `scripts/detrac/detrac_locations.json`) và một giờ quay giả định sáng 30/11/2026. `MVI_20011` và `MVI_20012` thật ra là cùng một camera; cả 3 sequence đều quay ban ngày, trời nắng (`sence_weather="sunny"`), chỉ khác mật độ xe (trung bình 11,5 / 9,2 / 3,8 xe mỗi khung).
- `scripts/osm_lookup.py` gốc gửi User-Agent có email mẫu `your-email@example.com`, bị overpass-api.de từ chối (HTTP 406). Bước 4 truyền vào script gốc một HTTP client riêng (User-Agent khác, cache trong `backend/data/osm/cache/`, thử lại tối đa 3 lần khi máy chủ báo 502/504). Đặt `DETRAC_OVERPASS_USER_AGENT` để thêm thông tin liên hệ thật.

## Dùng Milvus làm cơ sở dữ liệu vector

Overlay `backend/scripts/milvus/` + `docker-compose.milvus.yml` đặt chỉ mục vector của **sự kiện giao thông** trong Milvus thay cho Qdrant. Không file gốc nào bị sửa (`trafficlens/`, `spark/`, `docker-compose.yml`, các Dockerfile, `config/`): overlay đưa một `MilvusVectorIndex` (cùng các phương thức với `VectorIndex` của Qdrant) vào đúng hai chỗ mà code gốc đã cho phép tiêm phụ thuộc, là `Container.build(vectors=...)` của API và hàm `build_worker_vectors` mà dịch vụ AI gốc (`trafficlens/ai/main.py`) gọi để tạo chỉ mục cho worker.

**Milvus làm gì trong hệ thống tra cứu.** Mỗi entity là một sự kiện: một track, tức một phương tiện (hoặc người) xuất hiện trước một camera trong một lượt chạy, gồm embedding CLIP và các thuộc tính của sự kiện. Mọi lượt tra cứu là truy vấn lai, gồm tìm láng giềng gần (ANN) trên embedding và biểu thức lọc trên các trường vô hướng:

| Tra cứu | Code gốc gọi | Truy vấn Milvus |
| --- | --- | --- |
| Mô tả bằng lời, ví dụ "xe tải màu trắng ở ngã tư Hàng Xanh" | `SearchService`: lọc thuộc tính trong PostgreSQL, rồi xếp hạng ngữ nghĩa | vector CLIP của câu truy vấn + `track_id in [...]` (các sự kiện đã qua bộ lọc) |
| Tìm theo ảnh, "tìm xe giống khung hình này" | `SearchService._similar_candidates` | vector của track tham chiếu + `run_id in [...] and camera_id in [...] and track_id not in [...]` |
| Liên kết liên camera (worker AI, trực tuyến) và truy vết "... rồi đi đâu?" | `CrossCameraLinker` | Re-ID + `camera_id in [camera trước/sau] and last_ts / first_ts` nằm trong cửa sổ thời gian di chuyển của đồ thị camera |
| Reset, Xóa, Xử lý lại một lượt | `delete_run` | `delete run_id == ...` |

Điểm trả về là độ tương đồng cosine, giống Qdrant, nên các ngưỡng `TL_SEMANTIC_MIN_SCORE`, `TL_LINK_THRESHOLD`, `TL_TRACE_THRESHOLD` giữ nguyên.

**Collection `traffic_events`** (tạo ở lần khởi động đầu, schema kiểm tra lại ở mỗi lần kết nối):

| Trường | Kiểu | Chỉ mục / vai trò |
| --- | --- | --- |
| `track_id` | VARCHAR, khóa chính | id của `TrackRow` (`r_{run}_{giây}_{số}`) |
| `embedding` | FLOAT_VECTOR(`TL_VECTOR_DIM` = 512) | HNSW (M = 16, efConstruction = 128), COSINE |
| `camera_id` | VARCHAR | partition key: lọc theo camera chỉ quét phân vùng của camera đó |
| `run_id`, `vehicle_type`, `color`, `global_id` | VARCHAR (3 trường sau cho phép null) | INVERTED |
| `first_ts`, `last_ts` | DOUBLE (giây epoch) | STL_SORT, dùng cho cửa sổ thời gian |
| `motion`, `activity`, `plate`, `plate_conf`, `best_ts`... | trường động (JSON) | giữ nguyên payload của pipeline |

Mức nhất quán mặc định là `Strong`: sự kiện worker AI vừa ghi thấy được ngay ở lần đọc kế tiếp, như `upsert(wait=True)` của Qdrant. Điều này cần cho liên kết trực tuyến và cho Reset.

**Chạy** (từ thư mục gốc của repo; dừng stack gốc trước vì hai stack dùng chung cổng):

```bash
docker compose -f docker-compose.yml -f docker-compose.milvus.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.milvus.yml ps   # chờ milvus = healthy, api = healthy
curl http://localhost:8000/api/health   # "vector_db": "ok" là Milvus đã trả lời
```

Giao diện chạy như cách B (`VITE_SERVICE_MODE=api npm run dev`). Trên trang Giám sát, trạng thái nút "Vector Database" lúc này là kết quả ping Milvus. Dừng stack: `docker compose -f docker-compose.yml -f docker-compose.milvus.yml down` (thêm `-v` để xóa dữ liệu của stack Milvus).

| Biến môi trường | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `TL_MILVUS_URI` | `http://milvus:19530` (trong compose) | địa chỉ Milvus; có thể trỏ sang Zilliz Cloud |
| `TL_MILVUS_TOKEN` | rỗng | `user:password` khi bật xác thực, hoặc API key của Zilliz Cloud |
| `TL_MILVUS_COLLECTION` | `traffic_events` | tên collection |
| `TL_MILVUS_DB_NAME` | rỗng (`default`) | database, được tạo nếu chưa có |
| `TL_MILVUS_CONSISTENCY_LEVEL` | `Strong` | `Bounded` nhanh hơn, nhưng liên kết liên camera có thể bỏ sót track vừa ghi |
| `TL_MILVUS_SEARCH_EF` | `128` | ef của HNSW; tự nâng lên bằng `limit` khi `limit` lớn hơn (Milvus yêu cầu ef ≥ limit) |

**Kiểm thử** (từ `backend/`, cài `requirements/dev.txt` và `scripts/milvus/requirements-milvus.txt`):

```bash
docker compose -f ../docker-compose.yml -f ../docker-compose.milvus.yml up -d milvus
TL_MILVUS_TEST_URI=http://localhost:19530 pytest scripts/milvus/tests
```

- `test_milvus_parity.py`: cùng một tập sự kiện ghi vào cả Qdrant (bản gốc, `:memory:`) và Milvus. Mỗi kiểu lọc mà hệ thống dùng (camera, loại xe, màu, lượt, cửa sổ thời gian khi liên kết, tìm ảnh, ký tự đặc biệt, thử chèn biểu thức) phải trả về cùng sự kiện, cùng thứ tự, cùng điểm và cùng payload.
- `test_original_suite_on_milvus.py`: chạy lại nguyên văn các test gốc `tests/test_api.py`, `tests/test_pipeline_e2e.py` và `tests/test_resilience.py`, với `container` dùng Milvus: tải video → camera ảo → Spark → AI → index → tra cứu bằng lời → truy vết qua 3 camera → Reset xóa index.
- Không đặt `TL_MILVUS_TEST_URI` thì chỉ chạy phần không cần máy chủ (dịch bộ lọc, nối dây), các test còn lại được bỏ qua. Milvus Lite không chạy trên Windows, nên test cần một máy chủ Milvus thật.

**Cần biết:**

- Stack Milvus là project Compose riêng (`trafficlens-milvus`), với PostgreSQL, volume và image riêng. Video đã xử lý ở stack gốc (vector nằm trong Qdrant) không có ở đây: tải lên và xử lý lại.
- `scripts/milvus/Dockerfile.api` và `Dockerfile.ai` lặp lại các bước của `backend/Dockerfile` và `backend/Dockerfile.ai`, rồi thêm pymilvus và overlay. Khi sửa Dockerfile gốc thì sửa theo ở đây.
- `milvus_overlay/ai.py` chạy nguyên dịch vụ AI gốc (`trafficlens/ai/main.py`): nó chỉ gán lại hàm `build_worker_vectors` trong module đó (hàm mà `lifespan` gọi để tạo chỉ mục cho worker) để worker ghi sự kiện vào Milvus. Test `test_wiring.py` kiểm tra lời gọi gốc `build_worker_vectors(s)` vẫn còn đúng như vậy.
- Khác biệt có chủ đích duy nhất với Qdrant: `set_payload` trên một sự kiện không còn trong chỉ mục (ví dụ lượt vừa bị xóa) chỉ ghi cảnh báo, không làm hỏng lô khung hình mà worker AI đang xử lý.

## Tìm cặp đối tượng và hai nhánh ô tô / xe máy (overlay `dualbranch`)

Trả lời câu hỏi về hai đối tượng như "xe máy đỏ cạnh ô tô xanh" (quan hệ: cạnh, gần, trước, sau), kèm ảnh minh chứng khoanh cả hai vật. Overlay này nằm trong `backend/scripts/dualbranch`, chạy chồng lên stack chính có `aifix`, không sửa file gốc nào:

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.aifix.yml -f docker-compose.dualbranch.yml up -d --build
```

Sau khi bật, bấm "Xử lý lại" cho các lượt Offline. Cách hoạt động, cách huấn luyện hai bộ mã hoá trên Kaggle, số đo và phần chưa đo: xem [backend/scripts/dualbranch/README.md](backend/scripts/dualbranch/README.md).
