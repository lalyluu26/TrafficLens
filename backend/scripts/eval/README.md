# Đánh giá hệ thống trên UA-DETRAC (overlay `backend/scripts/eval`)

Bộ script này đo chất lượng và hiệu năng của TrafficLens trên hai sequence UA-DETRAC: **MVI_20011** (đông xe, camera `DETRAC-20011`) và **MVI_20032** (thưa xe, camera `DETRAC-20032`). **Không sửa file gốc nào**: chỉ có file mới trong thư mục này và `docker-compose.eval.yml` ở gốc repo. Mọi tham số đổi qua biến môi trường `TL_*`.

Kết quả ghi vào `backend/data/eval/<experiment-id>/` (thư mục `backend/data/` không được commit). Mỗi script ghi thêm dòng lệnh đã chạy và commit (`git rev-parse HEAD`) vào `commands.log` của thí nghiệm.

## Đo những gì, đo thế nào

| Hạng mục | Script | Cách đo |
|---|---|---|
| Phát hiện: P/R/AP@0,5 theo lớp | `export_tracks_mot.py` → `eval_detection.py` | Lấy lại đúng các khung hình simulator đã gửi (cùng luật lấy mẫu của `Player._play`, kiểm tra với bảng `producer_deliveries`), gửi lại qua `/v1/detect` của AI worker đang chạy (một run id riêng, nhả ra sau khi xong) để lấy box. Đối chiếu tâm box với `tracks.path` trong PostgreSQL: cột `exact_track_matches` của `agreement.json` phải bằng số track. Hai mức: `tracker` (mọi box ByteTrack trả ID) và `persisted` (box của track được lưu). |
| Theo dõi: HOTA, MOTA, IDF1, IDSW | `eval_tracking.py` | TrackEval (commit `12c8791`) trong venv riêng `backend/data/eval/.venv-trackeval` (numpy 1.23.5, scipy 1.11.4). Chỉ chấm trên các khung đã lấy mẫu (đánh số lại 1..N). |
| Tra cứu: P@k, R@k (k = 5, 10, 20), mAP, MRR | `eval_search.py` | Gửi từng câu trong `queries.yaml` qua `/api/commands` như giao diện web (`search.update` rồi `search.execute`, không ghi lịch sử), đọc `search.snapshotIds` trong `/api/state`. Một kết quả là đúng khi track đó khớp (IoU ≥ 0,5, đa số) với một xe có nhãn thỏa yêu cầu. Track thứ hai của cùng một xe không được tính thêm. Chạy cả `group=false` (số chính) và `group=true` (mặc định của giao diện). |
| Hiểu câu hỏi: intent, slot | `eval_search.py` | So `search.parsed` với `expected` của từng nhu cầu trong `queries.yaml`. Khoảng thời gian so theo thời điểm (đổi về UTC). |
| Hiệu năng | `run_offline.py`, `sample_resources.py`, `backend/scripts/performance.py summarize`, `check_perf_logs.py` | Thời gian từ lúc gửi lệnh tới khi xử lý xong mỗi video; p50/p95 lấy từ log hiệu năng gốc; CPU/RAM lấy mẫu bằng `docker stats`. |
| Re-ID trong một camera: mAP, Rank-1/5/10 (CMC), ROC-AUC, PR-AP, bảng ngưỡng pass@ | `export_tracks_mot.py` → `eval_reid.py` | Theo giao thức của pipeline Re-ID streaming (Pham & Do, RIVF 2025): đặc trưng ảnh của chính hệ thống (CLIP). Mức `crop`: mọi crop được nhúng trong replay (`reid_crops.jsonl`); mức `track`: vector track đọc từ Qdrant (`reid_tracks.jsonl`, chỉ đọc). Truy vấn = mẫu có nhãn xe GT; gallery = mẫu của ID cục bộ **khác** trong cùng camera, trong cổng thời gian ±30 s. Ngưỡng 0,65/0,75/0,85 của bài báo cùng 0,62 (`TL_TRACE_THRESHOLD`) và 0,72 (`TL_LINK_THRESHOLD`). |
| Lớp × giai đoạn pipeline (Việc 2) | `diagnose_classes.py` (chạy trong image ai) | Xem mục "Việc 2". |
| Báo cáo | `make_report.py` | `summary.md` dựng từ các file kết quả. File nào thiếu thì ghi "chưa đo". |

`queries.yaml` có hai tập. `core` (N01–N10) gồm các câu lọc theo thuộc tính, trong đó chỉ 1 câu có phần ngữ nghĩa. `semantic` (N11–N15) mô tả loại xe mà không dùng từ khóa loại xe, để đo xếp hạng ngữ nghĩa CLIP + Qdrant. `search.json` báo cáo riêng từng tập (`by_set`).

GT motion (dừng / chạy / dừng-chạy) suy từ thuộc tính `speed` trong XML: đứng yên khi < 0,5 px/khung; `stopped` khi đứng yên ≥ 80 % thời gian; `stop_go` khi có một đoạn đứng yên ≥ 3 giây.

UA-DETRAC chỉ gán nhãn xe (car, bus, van → car, others → truck), **không có nhãn người, xe máy hay màu xe**. Vì vậy các câu hỏi về người hoặc màu chỉ được chấm phần hiểu câu hỏi (`relevant: null`). Bus và truck mỗi lớp chỉ có 1 xe, nên AP theo lớp của hai lớp này không đáng tin.

## Yêu cầu

- Đã chạy `backend/scripts/run_detrac_pipeline.sh 1 2 3 4` (không cần Docker). Đã có `backend/data/ground_truth/mot/MVI_200{11,32}/` (chạy `scripts/detrac_xml_to_mot.py` với `python -X utf8`).
- Venv `backend/.venv` có sẵn `opencv`, `httpx`, `pyyaml`, `sqlalchemy`, `psycopg`.
- Venv TrackEval (một lần):
  ```bash
  python -m venv backend/data/eval/.venv-trackeval
  backend/data/eval/.venv-trackeval/Scripts/pip install "numpy==1.23.5" "scipy==1.11.4" \
    "git+https://github.com/JonathonLuiten/TrackEval@12c8791b303e0a0b50f753af204249e622d0281a"
  ```
- Chỉ chạy **một** stack mỗi lúc (stack gốc và stack DETRAC dùng chung cổng 5432/6333/9092/8000).

## Quy trình một thí nghiệm (Git Bash, từ gốc repo)

Đánh giá chạy trên một project Compose riêng, `trafficlens-eval`: đúng các file của stack DETRAC, chỉ thêm `-p trafficlens-eval` và `-f docker-compose.eval.yml`. Lý do: dữ liệu cũ của `trafficlens-detrac` có source gán nhiều lượt nên API mới không khởi động được (unique index `uq_runs_source_assignment`, README gốc mục nâng cấp). Project riêng giữ nguyên dữ liệu đó. Hai project vẫn dùng chung cổng, nên chỉ chạy một project mỗi lúc.

```bash
C="docker compose -p trafficlens-eval -f docker-compose.yml -f docker-compose.detrac.yml -f docker-compose.eval.yml --profile ai-pipeline"

# 0. Một lần: chép cache mô hình (1,1 GB) của stack DETRAC, không phải tải lại; volume cũ chỉ được đọc
docker volume create --label com.docker.compose.project=trafficlens-eval --label com.docker.compose.volume=model-cache \
  --label com.docker.compose.version=$(docker compose version --short) trafficlens-eval_model-cache
docker run --rm -v trafficlens-detrac_model-cache:/from:ro -v trafficlens-eval_model-cache:/to alpine cp -a /from/. /to/

# 1. Tạo thí nghiệm (mỗi lần đổi cấu hình/mô hình là một ID mới)
EXP=$(basename "$(python backend/scripts/performance.py prepare --label baseline-yolov8n-fps1 \
      --vector-database qdrant --dataset backend/data/eval/manifest.eval.jsonl)")

# 2. Chạy stack; tham số qua biến TL_* (ở đây 1 ảnh/giây)
TL_SAMPLE_FPS=1 $C --env-file performance_logs/$EXP/compose.env up -d --build
# Lần đầu trên project mới: README gốc "Dùng UA-DETRAC", chạy tay bước 5–6
(cd backend && .venv/Scripts/python -X utf8 -m alembic -c scripts/detrac/alembic.ini upgrade head)
MSYS_NO_PATHCONV=1 $C exec -T api python -I /opt/detrac/ingest_detrac_events.py

# 3. Khung hình y hệt simulator (OpenCV của image simulator)
MSYS_NO_PATHCONV=1 $C run --rm --no-deps -v "$PWD/backend/scripts/eval:/opt/eval:ro" \
  -v "$PWD/backend/data/processed/videos:/videos:ro" -v "$PWD/backend/data/eval/$EXP:/out" \
  --entrypoint python simulator -I /opt/eval/dump_frames.py --sample-fps 1

# 4. Đo tài nguyên trong lúc xử lý (chạy nền), rồi xử lý 2 video
python backend/scripts/eval/sample_resources.py --experiment $EXP --project trafficlens-eval --name resources_offline --seconds 1500 &
backend/.venv/Scripts/python -X utf8 backend/scripts/eval/run_offline.py --experiment $EXP   # --reprocess khi đã có lượt
kill %1

# 5. Lấy box, chấm phát hiện và theo dõi
AI_URL=http://localhost:$($C port ai 8100 | cut -d: -f2)
backend/.venv/Scripts/python -X utf8 backend/scripts/eval/export_tracks_mot.py --experiment $EXP --sample-fps 1 --ai-url $AI_URL
backend/.venv/Scripts/python -X utf8 backend/scripts/eval/eval_detection.py --experiment $EXP
backend/data/eval/.venv-trackeval/Scripts/python -X utf8 backend/scripts/eval/eval_tracking.py --experiment $EXP

# 6. Tra cứu (ghi đè ô tìm kiếm của stack; câu cũ được đặt lại khi xong)
python backend/scripts/eval/sample_resources.py --experiment $EXP --project trafficlens-eval --name resources_search --seconds 900 &
backend/.venv/Scripts/python -X utf8 backend/scripts/eval/eval_search.py --experiment $EXP --repeat 3
kill %1

# 7. Dừng êm để mọi writer ghi health "final", tổng hợp, kiểm tra log, dựng báo cáo
$C stop
python backend/scripts/performance.py summarize performance_logs/$EXP
MSYS_NO_PATHCONV=1 python backend/scripts/eval/check_perf_logs.py performance_logs/$EXP --search \
  --expect sample_fps=1 --expect detector_weights=/models/yolov8n.pt --expect detector_confidence=0.35 --expect track_min_frames=2
python backend/scripts/eval/sample_resources.py --experiment $EXP --name resources_offline --summarize
python backend/scripts/eval/sample_resources.py --experiment $EXP --name resources_search --summarize
python backend/scripts/eval/make_report.py --experiment $EXP
```

Dừng stack (giữ dữ liệu): `$C stop` hoặc `$C down`. **Không** thêm `-v` nếu còn cần dữ liệu.

## Tổ chức theo pipeline Re-ID

Các phép đo đi theo thứ tự các tầng của một pipeline Re-ID streaming (Kafka + Spark → phát hiện → theo dõi → đặc trưng Re-ID → chỉ mục/tra cứu), mỗi tầng ứng với một thành phần gốc của TrafficLens:

| Tầng | Thành phần gốc | Đo bằng |
|---|---|---|
| S0 Thu nhận | simulator → Kafka → Spark `spark-stream` | `dump_frames.py`, `agreement.json` (số khung = `producer_deliveries`), log hiệu năng `produced_to_*` |
| S1–S3 Phát hiện | `YoloDetector` (COCO), `without_riders` | `eval_detection.py`; `diagnose_classes.py` S1 (YOLO thô, mọi lớp, conf 0,05), S2 (6 lớp, `TL_DETECTOR_CONFIDENCE`), S3 |
| S4 Theo dõi (ID cục bộ) | `TrackerFactory` → ByteTrack | `eval_tracking.py` (HOTA/MOTA/IDF1/IDSW); `diagnose_classes.py` S4 |
| S5 Đặc trưng Re-ID | CLIP `clip-ViT-B-32`, gom track (`aggregation.py`) | `eval_reid.py`; `diagnose_classes.py` S5 |
| S6 Chỉ mục | PostgreSQL `tracks` + Qdrant, `CrossCameraLinker` | `diagnose_classes.py` S6, `reid_tracks.jsonl`, `system_links` trong `reid.json` |
| Tra cứu | `/api/commands` → bộ phân tích câu → Qdrant | `eval_search.py` |

UA-DETRAC không có cùng một xe đi qua nhiều camera (README gốc: không dùng để đo truy vết nhiều camera), nên Re-ID chỉ chấm **trong một camera**: tìm lại cùng một xe sau khi ByteTrack mất dấu và cấp ID cục bộ mới. `system_links` chỉ để chẩn đoán.

## Việc 2: vì sao thiếu xe máy, người đi bộ, xe "khác"

**`diagnose_classes.py`** chạy trong image `ai` (đúng các lớp gốc và đúng phiên bản ultralytics/trackers), chỉ đọc. Bảng lớp × giai đoạn S1–S6 gồm: số box, box nằm trong vùng bỏ qua, số track (loại = bỏ phiếu theo độ tin cậy như `aggregation.py`), số box/xe GT được phủ (IoU ≥ 0,5, một-một, không xét lớp). Ngoài ra script còn ghi YOLO gán lớp COCO nào cho từng loại gốc `car/van/bus/others` (`diagnose_vanothers.csv`) và phân bố độ tin cậy/chiều cao box của xe máy, xe đạp, người ở S1 (`diagnose_conf_bins.csv`). Hai phép tự kiểm tra: S4 tính trong container phải trùng replay của worker đang chạy, và S5 phải trùng S6 (`diagnose.json` → `checks`).

```bash
MSYS_NO_PATHCONV=1 $C run --rm --no-deps -e TL_PERF_ENABLED=false -e TL_EVAL_GIT_HEAD=$(git rev-parse HEAD) \
  -v $PWD/backend/scripts/eval:/opt/backend/scripts/eval:ro -v $PWD/backend/data:/opt/backend/data:ro \
  -v $PWD/backend/data/eval:/opt/backend/data/eval --entrypoint python ai \
  /opt/backend/scripts/eval/diagnose_classes.py --experiment $EXP
```

Phải đặt cùng các biến `TL_*` của thí nghiệm, ví dụ `TL_SAMPLE_FPS=1`, trước lệnh này.

**Đếm tay (phần B)**: `label_sheet.py --experiment <id>` lấy 10 khung cách đều mỗi sequence, vẽ vùng bỏ qua của UA-DETRAC, và ghi `backend/data/eval/manual_labels/<SEQ>_f<frame>.jpg` cùng `manual_counts.csv`. File CSV chỉ được tạo nếu chưa có, không bao giờ bị ghi đè. Cột `*_all` đếm mọi đối tượng thấy được; cột `*_outside` đếm đối tượng nằm phần lớn ngoài vùng bỏ qua. Lượt đếm đầu do Claude làm, cột `labeller` ghi rõ "nhãn do Claude gán — cần người duyệt". `diagnose_classes.py` đặt số đếm tay cạnh số box của từng giai đoạn trên cùng các khung (`diagnose_manual.csv`). Đây là so số lượng, không phải recall theo box.

**Overlay `reid_overlay`** cho hai núm mà `core/config.py` không có:

| Biến | Tác dụng | Gốc |
|---|---|---|
| `TL_EVAL_DETECTOR_IMGSZ` | `imgsz` của `YoloDetector.model.predict` (E4) | 640 (mặc định ultralytics) |
| `TL_EVAL_TRACK_HIGH_CONF` | `high_conf_det_threshold` của ByteTrack do `TrackerFactory.create()` gốc tạo ra (E6) | 0,5 |

`reid_overlay.ai` gọi `build_engine()` gốc rồi mới áp hai núm này, theo cùng mẫu với `milvus_overlay.ai`. Khi không đặt biến nào, engine giống hệt bản gốc. Overlay được bật bằng cách thêm `-f docker-compose.eval-overlay.yml` sau các file của stack đánh giá. Giá trị đang dùng được ghi ra `performance_logs/<id>/ai-*.eval-overlay.json`, và `check_perf_logs.py --expect-overlay key=value` kiểm tra file này. Nếu overlay đang bật mà không khai báo `--expect-overlay` thì script báo lỗi.

**Chạy một thí nghiệm trọn gói**: `bash backend/scripts/eval/run_experiment.sh <nhãn> [TL_KEY=giá trị ...]`. Script tạo ID mới bằng `performance.py prepare`, `up -d --build`, dump khung, rồi "Xử lý lại" cả hai lượt Offline. Sau đó nó chạy export, phát hiện, theo dõi, Re-ID, diagnose, tra cứu, và cuối cùng là dừng, summarize, check và `summary.md`. Biến nào không đặt thì giữ giá trị baseline. Mỗi lần chạy ghi một dòng vào `backend/data/eval/experiments.tsv`.

| ID | Thay đổi | Lệnh |
|---|---|---|
| E1 | `TL_SAMPLE_FPS` 2 / 5 | `TL_EVAL_PROJECT=trafficlens-eval-fps2 TL_EVAL_FRESH=1 run_experiment.sh e1-fps2 TL_SAMPLE_FPS=2` (project mới, volume mới, camera tạo ở 2 fps; xem ghi chú dưới bảng). Nếu chỉ đặt `TL_SAMPLE_FPS=2` trên stack đánh giá cũ thì script dừng với mã 4 |
| E2 | `TL_DETECTOR_CONFIDENCE` 0,25 / 0,15 | `run_experiment.sh e2-conf025 TL_DETECTOR_CONFIDENCE=0.25` |
| E3 | yolov8s / yolov8m | `run_experiment.sh e3-yolov8s TL_DETECTOR_WEIGHTS=/models/yolov8s.pt` (lần đầu tự tải mô hình vào volume `model-cache`) |
| E4 | imgsz 960 / 1280 | `run_experiment.sh e4-imgsz960 TL_EVAL_DETECTOR_IMGSZ=960` |
| E5 | `TL_TRACK_MIN_FRAMES=1` | `run_experiment.sh e5-minframes1 TL_TRACK_MIN_FRAMES=1` |
| E6 | ByteTrack `high_conf_det_threshold` 0,35 | `run_experiment.sh e6-highconf035 TL_EVAL_TRACK_HIGH_CONF=0.35` |

**Vì sao E1 không chạy được chỉ bằng biến môi trường.** Simulator lấy mẫu theo `camera.fps`. Giá trị này được lưu vào hàng camera lúc tạo (`fps = settings.sample_fps`, `command_service.py`, `container.py`), và không có lệnh nào đổi được nó (`camera.update` chỉ đổi tên và vị trí). Vì vậy `TL_SAMPLE_FPS` mới chỉ đến được tracker của ai. `run_experiment.sh` kiểm tra `camera fps = TL_SAMPLE_FPS` trước khi xử lý, và cũng không chạy khi có stack `trafficlens*` khác đang chạy. Với `TL_EVAL_FRESH=1`, script làm các bước sau trên project mới:

- chép cache mô hình từ `trafficlens-eval_model-cache` (chỉ đọc);
- chạy bước 5–6 của README DETRAC (`alembic upgrade head`, `ingest_detrac_events.py`);
- gửi "Xử lý" lần đầu, thay cho "Xử lý lại".

Mọi project khác giữ nguyên.

"Xử lý lại" xóa chỉ mục của lượt trước, gồm track trong PostgreSQL và điểm trong Qdrant, rồi tạo lượt mới (`command_service._offline_reprocess`). Kết quả đã ghi của thí nghiệm trước trong `backend/data/eval/<id>/` vẫn giữ nguyên, nhưng không replay lại được thí nghiệm cũ.

**Kiểm tra tay trên stack đang chạy**: `backend/.venv/Scripts/python -X utf8 backend/scripts/eval/manual_check.py --label <tên>`, mặc định gọi `http://localhost:8000/api`.

Script chạy cùng API mà giao diện dùng, với 19 câu tra cứu và 2 lần "tìm xe giống". Các câu gồm:
- loại xe: xe đạp, xe máy, người, xe buýt, xe tải;
- màu, chuyển động, camera theo tên và theo mã;
- câu đếm;
- câu không dấu và câu tiếng Anh;
- câu mô tả tự do;
- một lớp không có trong mô hình.

Script ghi vào `backend/data/eval/manual_check_<UTC>_<tên>/`:
- `report.md`, `results.csv`, `results.json`;
- thumbnail các kết quả đầu (`--top`, mặc định 6);
- khung trích từ video gốc mỗi `--frame-every` giây (mặc định 3), để đối chiếu bằng mắt.

Script không cần ground truth: cột "đúng?" để người kiểm tra tự điền. Script chỉ đọc, trừ trạng thái tìm kiếm (một người dùng), được trả lại như cũ ở cuối. Lịch sử tìm kiếm không bị ghi.

**Bảng so sánh**: `python backend/scripts/eval/compare_experiments.py --baseline <id baseline>`. Script đọc `experiments.tsv`, lấy lần chạy hoàn tất cuối cùng của mỗi nhãn (tức là đã có `summary.md`), rồi ghi `backend/data/eval/viec2_compare.md` và `.csv`. Mỗi ô lấy từ file kết quả của đúng thí nghiệm đó, không tính lại. Ô nào thiếu file thì ghi "—". Khi đọc bảng, lưu ý:

- E1 đổi số khung lấy mẫu, nên tổng box GT và số khung khác baseline.
- Số đếm tay chỉ so được vì các khung đã gán (giây nguyên) có mặt ở mọi mức fps.

## Log hiệu năng: cần biết gì

Cơ chế log gốc nằm ở `backend/trafficlens/core/performance.py`. `check_perf_logs.py` kiểm tra những điểm sau:

- Mỗi tiến trình tạo writer ngay khi khởi động (`trafficlens/core/logging.py` gọi `recorder()`): có `runtime.json` và một JSONL có thể **rỗng**. Container khởi động lại bao nhiêu lần thì có bấy nhiêu writer. Có file chưa có nghĩa là đã đo được gì: checker đếm sự kiện theo từng cặp (component, operation).
- Nếu `TL_EXPERIMENT_ID` sai hoặc thiếu `config.json`, việc ghi log tự tắt và chỉ in một dòng ra stderr. Script coi việc thiếu cặp (component, operation) bắt buộc là lỗi.
- `*.health.json` được ghi lại mỗi giây. `final: true` chỉ có khi tiến trình dừng êm (chạy được atexit). Khi container còn chạy hoặc bị kill, khoảng ≤ 1 giây sự kiện cuối có thể chưa được ghi: script báo cảnh báo, không báo lỗi. Muốn có `final` thì chạy `docker compose stop` (không phải `down -v`) trước `summarize`.
- Trong Git Bash phải đặt `MSYS_NO_PATHCONV=1` khi truyền đường dẫn kiểu Linux (`--expect detector_weights=/models/yolov8n.pt`), nếu không Git Bash đổi nó thành `C:/Program Files/Git/models/...`.
- `*.runtime.json` là bằng chứng duy nhất về tham số thật mà service đang dùng (mô hình, ngưỡng, fps). Dùng `--expect key=value` để so. Sai ở `ai`, `spark-stream` hoặc `simulator` là lỗi.
- Log gốc không có CPU/RAM, nên dùng `sample_resources.py`.
- `docker-compose.yml` không chuyển `TL_DETECTOR_CONFIDENCE`, `TL_TRACK_MIN_FRAMES` vào container. `docker-compose.eval.yml` chuyển hai biến này vào `ai`, giá trị mặc định giữ đúng như `config.py` (0.35 và 2).

## Kiểm thử

```bash
cd backend && .venv/Scripts/python -m pytest -q scripts/eval/tests
```

Các test (`test_eval_metrics.py`, `test_reid_diagnose.py`) không cần Docker hay dữ liệu: chỉ số truy hồi, AP, IoU/vùng bỏ qua, GT motion, luật lấy mẫu (trên video MJPG tự sinh), lệnh `/api/commands` (API giả), file `queries.yaml`, và `check_perf_logs.py`.

## Giới hạn

- Số đếm tay trong `manual_labels/manual_counts.csv` do Claude gán trên ảnh phóng to 2×, là số ước lượng (người đứng chờ xe buýt bị che khuất nhiều, có nhiều đối tượng nằm ở mép vùng bỏ qua) và cần người duyệt.
- Re-ID mức track chỉ chấm được khi một xe GT có từ 2 track lưu trở lên. Ở baseline, 16 track ánh xạ được tới 16 xe khác nhau, nên mức track không có cặp dương.
- Nhãn trong `queries.yaml` do Claude gán theo nghĩa câu hỏi và **chưa có người duyệt**. Claude đã xem đầu ra của bộ phân tích cho một phần câu nháp trước khi viết nhãn.
- Ở 1 ảnh/giây, mỗi xe của MVI_20011 xuất hiện trong tối đa 14 khung được lấy mẫu, nên các chỉ số theo dõi dựa trên quỹ đạo ngắn.
- AP được tính trên đầu ra đã lọc theo `TL_DETECTOR_CONFIDENCE` (đường PR bị cắt), nên không so trực tiếp được với AP của bảng xếp hạng UA-DETRAC.
- Giờ quay là giả lập: `recorded_at` theo +08:00, hệ thống dùng giờ Việt Nam (MVI_20011 bắt đầu 07:00, MVI_20032 bắt đầu 07:20 ngày 30/11/2026).
