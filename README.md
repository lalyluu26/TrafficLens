# TrafficLens Frontend

Bản source frontend độc lập để nhóm SE363 chạy local và tiếp tục phát triển. Website đang triển khai không bị thay đổi bởi bản xuất này.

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
| `backend/tests/`                 | 42 kiểm thử pytest (quy tắc nghiệp vụ, API, parser, pipeline đầu–cuối, job Spark, độ bền khi AI chậm/lỗi)                 |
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
     Khung "Hệ thống hiểu câu hỏi của bạn là" hiển thị biểu diễn trung gian để người dùng kiểm tra.
5. Ở chi tiết kết quả: xem đoạn video gốc quanh thời điểm phát hiện, ảnh minh chứng, bấm **Truy vết phương tiện này** để mở trang Truy vết (lộ trình qua các camera kèm điểm tin cậy).
6. Giám sát hệ thống: trạng thái 5 thành phần, tốc độ tiếp nhận/xử lý, độ trễ lập chỉ mục và tìm kiếm đo thật, nhật ký pipeline.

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

## Giới hạn đã biết

- Tìm bằng ảnh chọn từ máy chưa được gửi lên backend; ở chế độ backend dùng nút "Tìm cảnh tương tự" trên một kết quả (dùng vector của kết quả đó).
- Vector ngoại hình dùng CLIP cho cả tìm kiếm ngữ nghĩa và tái nhận diện; có thể thay bằng mô hình Re-ID chuyên biệt (OSNet/FastReID) qua `ImageEmbedder` trong `backend/trafficlens/ai/models.py`.
- Màu xe phân loại zero-shot bằng CLIP; OCR biển số chạy trên ảnh cắt của xe (chưa có bộ phát hiện biển số riêng) nên độ chính xác phụ thuộc góc quay.
- Trạng thái giao diện (`ui`, `search`, lịch sử) là một người dùng, đúng như hợp đồng `AppState` của frontend. API chạy một worker để giữ thứ tự cập nhật tiến độ.
- Trên CPU, nên giữ `TL_SAMPLE_FPS` = 1–2 và 2–3 camera Streaming cùng lúc.
