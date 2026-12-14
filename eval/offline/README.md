# Giai đoạn 2.3 — Bộ kiểm thử tra cứu Offline

Đã chuẩn bị **20 test độc lập: 10 Baseline (`offline_1`) và 10 mở rộng (`offline_2`)** từ 6 clip thực tế. Tất cả có trạng thái chạy `NOT_RUN`; mọi thư mục `results/` đang rỗng, chỉ số chất lượng/thời gian là `N/A`. Chưa gọi API tìm kiếm, chưa chạy Eval, chưa phân tích video hoặc chạy Streaming.

Danh sách đầy đủ, trạng thái và checklist: [report.md](report.md). Nguồn, SHA-256 và cách lưu video: [data/sources.md](data/sources.md). Manifest chứa FPS, số frame thực tế giải mã và mốc từng ảnh: [data/manifest.json](data/manifest.json).

## Danh sách test

| ID | Tập | Nhóm | Đầu vào / bộ lọc | Video |
|---|---|---|---|---|
| 01 | Baseline | Loại | Tìm ô tô | camera1_offline_1 |
| 02 | Baseline | Loại | Tìm xe máy | camera3_offline_1 |
| 03 | Baseline | Màu | Tìm xe màu trắng | camera1_offline_1 |
| 04 | Baseline | Màu | Tìm xe màu đỏ | camera2_offline_1 |
| 05 | Baseline | Loại + màu | Tìm ô tô màu đen | camera2_offline_1 |
| 06 | Baseline | Camera | Tìm xe máy; CAM-02 | camera2_offline_1 |
| 07 | Baseline | Thời gian | Tìm ô tô; ngày/phút chứa clip | camera3_offline_1 |
| 08 | Baseline | Không dấu | tim xe may | camera1_offline_1 |
| 09 | Baseline | Ảnh tải lên | Crop sedan trắng tại 1s | camera1_offline_1 |
| 10 | Baseline | Tương tự | Sedan đỏ tham chiếu; ứng viên hatchback đỏ | camera2_offline_1 |
| 11 | Mở rộng | Loại | Tìm xe buýt | camera2_offline_2 |
| 12 | Mở rộng | Màu | Tìm xe màu đen | camera3_offline_2 |
| 13 | Mở rộng | Loại + màu | Tìm ô tô màu trắng | camera1_offline_2 |
| 14 | Mở rộng | Loại + màu | Tìm xe buýt màu xanh dương | camera2_offline_2 |
| 15 | Mở rộng | Camera | Tìm ô tô; CAM-03 | camera3_offline_2 |
| 16 | Mở rộng | Thời gian | Tìm ô tô; ngày/phút chứa clip | camera1_offline_2 |
| 17 | Mở rộng | Tiếng Anh | Find white cars | camera2_offline_2 |
| 18 | Mở rộng | Ảnh tải lên | Crop MPV xanh ngọc tại 5s | camera3_offline_2 |
| 19 | Mở rộng | Tương tự | SUV đen tham chiếu; ứng viên sedan đen | camera3_offline_2 |
| 20 | Mở rộng | Không có kết quả | Tìm xe tải màu hồng | camera3_offline_2 |

Phân bố: loại 3, màu 3, loại+màu 3, camera 2, thời gian 2, không dấu 1, tiếng Anh 1, ảnh 2, tương tự 2, không kết quả 1. Không có test thống kê hoặc truy vết đa camera. Mỗi test có một camera và một video xác định; các ID quan sát `b1_*`, `e3_*`… được đặt độc lập với ID của AI.

## Cấu trúc

```text
eval/offline/
├── data/
│   ├── camera{1,2,3}_offline_{1,2}.mp4  # 6 hardlink tới video gốc
│   ├── sources.md
│   ├── manifest.json
│   └── evidence/<video>/              # 20 frame 1280×720 + contact_sheet.jpg
├── test_01/ … test_20/
│   ├── test_case.json
│   ├── ground_truth.json
│   ├── evidence/                      # ảnh toàn cảnh, crop truy vấn nếu có
│   ├── results/                       # rỗng ở giai đoạn chuẩn bị
│   └── report.md
├── bindings.example.json
├── prepare_evidence.py                # chỉ trích ảnh, không gọi AI/API
├── prepare_suite.py                   # tạo định nghĩa lần đầu, từ chối ghi đè
├── run_eval.py
├── metrics.py
├── generate_report.py
├── README.md
└── report.md
```

Đường dẫn trong test/GT tính từ thư mục test; đường dẫn manifest tính từ `eval/offline/`. `bindings` nhận đường dẫn từ thư mục chạy lệnh. Các lệnh bên dưới chạy tại gốc repository. Runner và báo cáo dùng thư viện chuẩn Python 3.10+; riêng tái trích ảnh/tạo crop cần OpenCV và Pillow (đã có trong `backend/.venv`). Các script chuẩn bị đã được chạy; không cần chạy lại. `prepare_suite.py` không phải công cụ cập nhật Ground Truth đã duyệt.

## Ground Truth và giới hạn quan sát

Đã giải mã đầy đủ **600 frame/clip, 30 FPS, 20 giây**, quan sát contact sheet từng giây 0–19 của cả 6 clip, mở thêm ảnh gốc để nhận dạng/crop xe. Đây là quan sát hình ảnh thực tế, không đọc nhãn/track/kết quả AI để lập đáp án. Quan sát lấy mẫu không chứng minh được mọi đối tượng nhỏ/che khuất hoặc sự vắng mặt tuyệt đối.

`test_11` và `test_14`: đã xác định một xe buýt xanh xuyên suốt clip camera 2 mở rộng; Ground Truth `VERIFIED`, `exhaustive=true`. Xe ở đầu clip gần máy quay, sau đó đi lên đường phía trên phải và còn trong hàng xe xa. Mốc 19.967s là frame cuối của clip, không phải suy đoán thời điểm xe rời cảnh.

**18 test còn lại**: `test_01`–`test_10`, `test_12`, `test_13`, `test_15`–`test_20` có Ground Truth `NEEDS_MANUAL_VERIFICATION`, `exhaustive=false`. Có danh sách quan sát ban đầu, mô tả, camera/video, khoảng giây quan sát và ảnh minh chứng; chưa coi danh sách này là đầy đủ để tính Recall. Khoảng giây lấy mẫu không phải ranh giới chính xác từng frame. Với nhóm xe máy chưa tách được từng xe, bản ghi hiện tại là ghi nhận cần tách, chưa phải một đối tượng chuẩn đã xác minh.

Người duyệt cần xem chậm toàn clip, bổ sung/tách mọi đối tượng phù hợp, sửa màu chưa rõ (đặc biệt đen/xám, trắng/bạc, xanh ngọc/xanh dương), ghi bbox và thời điểm. Chỉ đặt `status=VERIFIED`, `exhaustive=true`, `reviewer` có tên khi danh sách hoàn chỉnh. Test 20 phải duyệt toàn phạm vi và đặt thêm `absence_verified=true`; danh sách rỗng hiện tại không chứng minh kết quả âm.

Hai ảnh truy vấn là crop từ ảnh gốc, có `crop_xyxy` và tọa độ/mốc gốc trong JSON. Tiêu chí phù hợp cho ảnh/tương tự nằm ở `relevance_definition`, xác định trước khi tìm kiếm. Tìm tương tự loại chính đối tượng tham chiếu; tìm bằng ảnh có thể trả chính xe trong ảnh. Không mở rộng tập phù hợp chỉ vì hệ thống xếp hạng cao.

## Hợp đồng API và phạm vi thực tế

Đã đối chiếu mã nguồn hiện tại:

- [SearchPatch và SearchExecute](../../backend/trafficlens/schemas/commands.py): `POST /api/commands` với `search.update`, sau đó `search.execute` (`history=false`, `imageB64` cho ảnh tải lên).
- [SearchService](../../backend/trafficlens/services/search_service.py): Offline chỉ tra cứu khi `status=played`, `indexed >= duration`; Streaming có thể tra cứu phần đã index. `SearchPatch` không có `sourceIds`/`runIds`.
- [StateService](../../backend/trafficlens/services/state_service.py): `GET /api/state`; chỉ lấy kết quả theo thứ tự `search.snapshotIds`. `state.results` còn chứa mục saved và reference, không được coi toàn bộ là kết quả tìm kiếm.
- [ResultMapper](../../backend/trafficlens/services/results.py): DTO có camera/source/run, `offset`, loại/màu và thumbnail, không có bbox đối tượng. Không thể tự khẳng định danh tính chỉ từ nhãn AI.
- [Media API](../../backend/trafficlens/api/routers/media.py): tải video để kiểm SHA-256 và thumbnail thật làm minh chứng.

Runner mặc định tự tìm nguồn theo tên tệp chính xác và run Offline hoàn tất trên camera định trước; `bindings.json` giải quyết nguồn/run trùng tên. Mỗi test gửi bộ lọc camera thật. Nếu camera còn bất kỳ run tra cứu được nào khác (bao gồm Streaming hoặc lần phân tích trùng), runner **chặn trước truy vấn** với `NEEDS_MANUAL_VERIFICATION`. Không dùng trường API không hỗ trợ; không lọc hậu kỳ để che kết quả từ video khác hoặc mất thứ hạng do top-K.

Để chạy cả hai tập với dữ liệu cùng tồn tại, dùng **hai môi trường API/DB/vector độc lập**, mỗi camera chỉ có run tương ứng với tập đó; truyền `--baseline-api` và `--extended-api`. Nếu dùng một API, chỉ tập có phạm vi cô lập được chạy, tập kia sẽ được ghi thiếu dữ liệu/cần xác minh. Không xóa hoặc đổi dữ liệu hiện tại để đạt điều kiện này.

UI lọc thời gian theo **ngày và phút**, múi giờ UTC+7. Test 07/16 lấy ngày, phút bắt đầu và kết thúc từ `run.startAt + [0,19]s`; không dùng ngày hiện tại hoặc thời gian trên tên video thay cho thời gian sự kiện đã lưu. Vì clip chỉ 20s, bộ lọc có thể chọn cùng một phút và bao trùm toàn clip. Đây là kiểm tra lọc ngày/phút dương tính, chưa chứng minh độ chính xác ở mức giây hoặc biên loại trừ. Clip qua nửa đêm được chuyển sang cần xác minh vì UI chỉ nhận một ngày.

## Điều kiện trước lần chạy tương lai

1. Có môi trường Eval cô lập; không mở phiên UI khác hoặc để worker thay đổi run trong lúc chạy. API lưu trạng thái tìm kiếm chung. Runner chỉ gửi lệnh tìm kiếm, không gửi lệnh phân tích/reset/upload/Streaming, nhưng sẽ thay đổi trạng thái biểu mẫu tìm kiếm.
2. Nguồn phải đúng byte video trong manifest. Runner so SHA-256 cả video cục bộ và media API; cache media theo nguồn trong một batch.
3. Có run Offline hoàn tất, `indexed >= duration`, đúng camera; `database.saved > 0`, không còn `pending`/`aggregating`/`failed`/`error` hoặc lỗi progress. Nếu API không có summary để xác nhận dữ liệu phục vụ tra cứu, runner giữ `MISSING_DATA`. Đây chỉ là kiểm tra sẵn sàng, không dùng số track làm Ground Truth. Nếu `offline_2` chưa phân tích: giữ `MISSING_DATA`, không chấm FAIL, không tự chạy pipeline. Việc chuẩn bị dữ liệu đã phân tích sau này cần nằm trong phạm vi công việc được cho phép riêng.
4. `/api/health` báo database, vector DB, object store, AI service `ok`. Lỗi 404/503 được ghi thiếu dữ liệu; lỗi HTTP khác/transport/malformed response ghi ERROR. Không gán FAIL cho lỗi hạ tầng.
5. Hoàn thiện Ground Truth để chấm chất lượng. Có thể lưu phản hồi thật cho GT chưa xác minh, nhưng trạng thái chấm là `NEEDS_MANUAL_VERIFICATION` và loại khỏi metric chất lượng.
6. Test tương tự cần reference thực đã xác minh: copy `bindings.example.json` thành `bindings.json`, điền `result_id`, `thumbnail_sha256`, tên `reviewer`, đường dẫn/minh chứng `evidence`, rồi `verified=true`. Đối chiếu với seed ở `reference_observation` bằng hình ảnh, đúng camera/video/thời gian; không gán ID chỉ do nhãn AI. Reference cần hiện diện trong `state.results`, ví dụ mục đã lưu từ trước; runner không tự tìm kiếm phụ để lấy reference. SHA-256 thumbnail hiện tại phải khớp bản duyệt.

## Lệnh chạy — chỉ dùng sau giai đoạn chuẩn bị

**Các lệnh Eval dưới đây chưa được thực thi.** Thay URL ví dụ bằng API thật của môi trường Eval. Có thể đặt token qua biến môi trường `TRAFFICLENS_EVAL_TOKEN` nếu gateway yêu cầu; không ghi token vào file kết quả.

```powershell
# Tạo cấu hình riêng và điền source/run/reference đã xác minh nếu cần
Copy-Item eval/offline/bindings.example.json eval/offline/bindings.json

# Toàn bộ 20 test trên hai môi trường độc lập
python eval/offline/run_eval.py --all --baseline-api http://localhost:8000/api --extended-api http://localhost:8001/api --bindings eval/offline/bindings.json --isolated-server

# Riêng Baseline
python eval/offline/run_eval.py --split baseline --api-base http://localhost:8000/api --bindings eval/offline/bindings.json --isolated-server

# Riêng tập mở rộng
python eval/offline/run_eval.py --split extended --api-base http://localhost:8001/api --bindings eval/offline/bindings.json --isolated-server

# Một test hoặc nhiều ID
python eval/offline/run_eval.py --test test_01 --api-base http://localhost:8000/api --isolated-server
python eval/offline/run_eval.py --test test_09 test_10 --api-base http://localhost:8000/api --bindings eval/offline/bindings.json --timeout 180 --isolated-server

# Chỉ tái tạo báo cáo từ tệp đã có; không chạy test và không gọi API
python eval/offline/generate_report.py
```

Mã thoát runner: `0` mọi test được chọn PASS; `1` có FAIL/ERROR; `2` còn thiếu dữ liệu/cần xác minh. Không có chế độ mock. Không có kết quả mặc định giả định thành công khi API không trả lời.

## Đối chiếu đối tượng và chấm điểm

Ground Truth dùng ID quan sát độc lập. Vì DTO chưa trả bbox, runner không tự suy diễn rằng hai xe cùng loại/màu/thời gian là cùng một xe. Với kết quả không rỗng, cần người duyệt so thumbnail thật với ảnh/video gốc, mốc giây, camera và đặc điểm nhận dạng. Ground Truth VERIFIED nhưng chưa đối chiếu kết quả vẫn là `NEEDS_MANUAL_VERIFICATION`. Với GT dương đã xác minh đầy đủ và kết quả rỗng, tự tính Recall=0 và FAIL; với GT âm đã xác minh, tự PASS/FAIL theo số kết quả rỗng/không rỗng.

Mỗi lần tìm kiếm lưu `results/run_000001.json`, `run_000002.json`… và thư mục ảnh cùng tên. Tệp chứa request (không lưu base64/token), raw state trước/sau, kết quả theo snapshot, thời gian phản hồi, hash bộ test/GT/ảnh và lý do trạng thái. Không ghi đè lịch sử. Thời gian đo từ POST `search.execute` đến GET state hoàn tất, không gồm health/media/preflight/search.update/tải thumbnail; đơn vị ms.

Khi đã chạy thật, copy `judgments.template.json` trong thư mục ảnh của lần chạy thành `judgments.json`. Với **mọi hạng**:

- `object_id`: ID GT phù hợp, hoặc JSON `null` khi không phù hợp; `UNREVIEWED` không được chấp nhận.
- `evidence`: đường dẫn ảnh có thật tính từ `results/`, ví dụ `run_000001/rank_001.jpg`.
- `reason`: mô tả so sánh hình dáng/đặc điểm với bằng chứng gốc, không chỉ ID AI.
- `duplicate_key`: chỉ điền cho các kết quả không phù hợp đã xác minh là cùng một đối tượng vật lý; khác đối tượng phải khác khóa. Các mảnh track cùng ID GT tự gộp.

Điền `reviewer`, đặt `status=VERIFIED`, giữ hash khớp danh sách kết quả và bản GT đã duyệt. Nếu cập nhật GT sau lần tìm kiếm, phải rà lại toàn bộ đối chiếu theo GT mới và cập nhật `truth_sha256` bằng cùng quy tắc JSON canonical trong `metrics.digest`; không chỉ đổi trạng thái.

```powershell
# Sau khi đã có run thật và đối chiếu thật: chấm lại từ dữ liệu lưu,
# tạo một lần chấm mới, không gọi API và không sửa kết quả cũ
python eval/offline/run_eval.py --test test_11 --review-run eval/offline/test_11/results/run_000001.json --judgments eval/offline/test_11/results/run_000001/judgments.json
```

Runner kiểm tra camera/video, offset ±1s so với khoảng GT và hash kết quả/GT; người duyệt chịu trách nhiệm xác minh hình ảnh. Nếu ảnh thất lạc hoặc chưa đủ định danh, không đánh dấu đối chiếu VERIFIED. Một ID track của AI không phải căn cứ duy nhất.

## Công thức metric

Sau đối chiếu, gộp các mảnh của **cùng đối tượng vật lý đã xác minh**, giữ hạng đầu tiên, nén lại thứ hạng. Không gộp hai xe khác nhau chỉ vì cùng màu/loại hoặc đứng gần nhau. Các kết quả không phù hợp chưa chứng minh trùng nhau đều tính FP.

| Chỉ số | Quy tắc |
|---|---|
| Pass Rate | PASS / (PASS + FAIL); loại mọi trạng thái khác |
| Precision | TP / (TP + FP); GT dương, trả rỗng → 0 |
| Recall | TP / số đối tượng GT phù hợp |
| F1 | 2PR / (P + R), bằng 0 khi P + R = 0 |
| Precision@5 | TP trong 5 hạng đầu / 5; thiếu hạng được tính không phù hợp |
| Recall@5 | TP trong 5 hạng đầu / số đối tượng GT phù hợp |
| MRR | 1 / hạng phù hợp đầu tiên, không tìm thấy → 0 |
| Response Time Avg/P50/P95 | Các tìm kiếm thật hoàn tất, kể cả chưa chấm GT; percentile nội suy tuyến tính trên (n−1)q |

Mỗi đối tượng GT chỉ được tính TP một lần. Các metric xếp hạng không áp dụng cho test âm (20): để `N/A`, chỉ dùng PASS/FAIL khi sự vắng mặt đã xác minh. Ngưỡng test dương: Precision ≥ 0.8 **và** Recall ≥ 0.8. Không tính NOT_RUN/MISSING_DATA/ERROR/NEEDS_MANUAL_VERIFICATION vào chất lượng; số lượng bị loại và mẫu thời gian được báo riêng. Toàn bộ/nhóm/tập dùng macro average, mỗi test đủ điều kiện có trọng số bằng nhau.

Báo cáo tổng hợp dùng lần lưu mới nhất của từng test, lịch sử vẫn giữ đầy đủ. Bảng batch thể hiện tập test thực chạy; chỉ tính chênh lệch giữa hai batch đầy đủ có cùng suite hash, tập ID được chọn, tập được chấm và tập có thời gian. Review là một batch riêng, có liên kết về lần tìm kiếm gốc; các chênh lệch ở batch review phản ánh thay đổi đối chiếu, không phải tốc độ một lần gọi API mới.

## Kiểm tra đã thực hiện trong giai đoạn chuẩn bị

Chỉ kiểm tra cú pháp Python bằng AST, cấu trúc/JSON, phân bố nhóm và split, đường dẫn ảnh, số frame/SHA-256 video, cùng điều kiện `NOT_RUN`/`results` rỗng. Không thực thi `run_eval.py` (kể cả `--help`), không chạy test case, không chạy lại Giai đoạn 2.2. Chức năng tìm kiếm và dữ liệu phân tích được giữ nguyên; không commit.
