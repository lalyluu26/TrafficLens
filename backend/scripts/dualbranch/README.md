# Overlay hai nhánh ô tô / xe máy và tìm cặp đối tượng (`dualbranch`)

Trả lời câu hỏi về hai đối tượng, ví dụ "xe máy đỏ cạnh ô tô xanh", và cho mỗi nhóm xe một bộ mã hoá ảnh riêng. Không sửa file gốc nào: overlay chạy chồng lên stack chính có `aifix`, bỏ ra thì hệ thống trở về như cũ.

Dựa trên hai bài báo:

- **MVR**: *PLOS ONE* 2025, [10.1371/journal.pone.0327468](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0327468)
- **KSE**: tái nhận dạng xe bằng bỏ phiếu, [Kỷ yếu KSE 2025](https://kse2026.kse-conferences.org/wp-content/uploads/sites/13/2025/10/kse-2025-proceedings.pdf), trang PDF 460–465

**Tình trạng:** code chạy đủ ba luồng trong test. Chưa có `car_encoder.pt` và `moto_encoder.pt` (cần dữ liệu và GPU), nên hiện cả hai nhánh dùng CLIP sẵn có. Đã chạy trên stack chính ngày 25/12/2026: 5 lượt, 419 track đều có khung từng thời điểm; mới xem bằng mắt vài cặp đầu của 6 câu hỏi.

## Chạy (Git Bash, thư mục gốc repo)

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.aifix.yml -f docker-compose.dualbranch.yml up -d --build
```

Nếu `backend/dataset` trống, thêm `-f docker-compose.no-offline-dataset.yml` để lượt Offline không bị kẹt.

Sau đó bấm "Xử lý lại" cho các lượt Offline: lượt cũ chưa lưu khung của từng thời điểm nên chưa trả lời được câu hỏi về cặp.

Gỡ: chạy lại lệnh trên **không** có `-f docker-compose.dualbranch.yml`. Bảng và chỉ mục gốc vẫn đầy đủ; `dual_track_boxes`, `car_vecs`, `moto_vecs` nằm yên, không ai đọc.

## Ba luồng

| Luồng | Làm gì | File |
|---|---|---|
| 1. Huấn luyện | `car_encoder.pt` (CityFlow-NL) và `moto_encoder.pt` (MoRe) trên Kaggle 2×T4 | `training/` |
| 2. Nạp dữ liệu | Kafka, Spark, YOLO, ByteTrack, OCR và màu giữ như cũ. Thêm: gộp người lái vào xe máy, mã hoá theo nhánh, hướng rẽ, khung từng thời điểm. Ghi `car_vecs` / `moto_vecs` (Qdrant) và `dual_track_boxes` (PostgreSQL) | `branches`, `encoders`, `motion`, `camera`, `ingest`, `linking`, `store` |
| 3. Truy vấn | Tách câu thành chủ thể, quan hệ, mốc; tìm hai phía song song; ghép cặp và chấm điểm; vẽ ảnh minh chứng | `relation`, `search`, `pairing`, `evidence`, `services`, `routes` |

Hai track thành cặp khi cùng camera, cách nhau không quá Δt = 1,5 giây và vị trí hợp với quan hệ. Điểm: `S = 0,3·Sim_chủ_thể + 0,2·Sim_mốc + 0,2·Thuộc_tính + 0,3·Vị_trí`. Không tìm được mốc hợp lệ thì trả các chủ thể tốt nhất kèm cờ `noAnchor`.

Giao diện không cần sửa: thẻ kết quả nhận tiêu đề, thời điểm và ảnh minh chứng (đỏ là chủ thể, xanh dương là mốc) từ API. Có thêm ba route:

- `POST /api/dual/search`: hỏi một câu về cặp, không đổi trạng thái giao diện
- `GET /api/dual/pairs`: các cặp đứng sau kết quả đang hiện
- `GET /api/dual/evidence/{subject}/{anchor}?t=&u=`: ảnh minh chứng

## Lấy gì từ mỗi nguồn

| Nguồn | Phần dùng | Phần tự chọn hoặc thay đổi |
|---|---|---|
| MVR | Mô tả "màu + loại + hướng"; hướng rẽ từ hồi quy tuyến tính đoạn đầu và cuối; công thức 6, 7; Match Control (MCS); tỉa theo mức liên quan | Ngưỡng đi thẳng ±25° thay cho [−10°, 5°], kèm R² ≥ 0,9. MCS tắt khi truy vấn, vì nhiều xe máy có thể đứng cạnh cùng một ô tô; chỉ dùng khi đánh giá |
| KSE | Bỏ phiếu ID giữa hai camera: một ID được 4 phiếu mới nối | Cửa sổ W = 6 và τ không có trong bài; τ lấy từ lúc huấn luyện (nhận nhầm 1 %) |
| HCMIU-CVIP | CLIP hai luồng khung cảnh + xe; InfoNCE, Circle và phân loại ID | Vector 512 chiều thay 2048. Tự viết, vì code công bố không có giấy phép |
| MoRe | Gộp khung người và xe máy khi điểm và IoU đều từ 0,3; nới 10 % | |
| AANet | EfficientNetV2 + multi-atrous + self-attention, SupCon + ArcFace theo sơ đồ yêu cầu | Chỉ đọc được tóm tắt của bài, nên kích thước từng khối là tự chọn |

## Huấn luyện trên Kaggle (GPU T4 ×2)

Cả hai bộ dữ liệu phải tự xin quyền tải. Chép cả thư mục `dualbranch` lên Kaggle, rồi chạy trong `training/`:

```bash
torchrun --nproc_per_node=2 train_car.py --root /kaggle/input/<cityflow-nl> --out /kaggle/working/car --max-hours 11

python train_moto.py index --root /kaggle/input/<more> --csv more.csv --pattern "(?P<split>train|test)/(?P<id>[^/]+)/(?P<camera>c\d+)_"
torchrun --nproc_per_node=2 train_moto.py train --root /kaggle/input/<more> --csv more.csv --out /kaggle/working/moto --max-hours 11
```

- `--pattern` phải sửa theo tên thư mục thật của MoRe. Lệnh `index` in số xe tìm được để đối chiếu với 1913 / 1914.
- `last.pt` được ghi sau mỗi epoch. Chạy lại đúng lệnh cũ, cùng `--out`, là tiếp tục.
- Kết quả tốt nhất nằm ở `<out>/car_encoder.pt` và `<out>/moto_encoder.pt`, kèm số đo và ngưỡng. Chép vào `backend/data/dualbranch/`, khởi động lại `ai`, rồi "Xử lý lại".
- Nhánh ô tô báo MRR, R@1/5/10 qua từng bước công thức 6 → 7 → MCS → tỉa. Nhánh xe máy báo R@1 và mAP theo từng cặp camera.
- Đáp án của tập test CityFlow-NL không công khai, nên script giữ lại 184 track của tập train để đo. **Số đo này không so trực tiếp được với bảng trong bài báo.** Bản tốt nhất cũng được chọn trên chính tập đo đó (nhánh xe máy: trên tập test của MoRe), nên số hơi lạc quan.

## Số đo

Commit `19a4fa4270891ad3eda6b3ccfa2f03c86ac7405e` cộng overlay này (chưa commit). Kết quả trong `backend/data/eval/dualbranch/` (git bỏ qua). Lệnh đầy đủ ở đầu mỗi script.

| Đo gì | Kết quả | Lệnh, file |
|---|---|---|
| Xe bị báo "rẽ" trên đường gần như thẳng (UA-DETRAC MVI_20011 và MVI_20032, 4 ảnh/giây, 39 track đủ dài trong 62) | ngưỡng của bài: 13/39; ±25°: 1/39 | `tools/check_turns.py`, `turns.json` |
| "Xe máy trước/sau xe tải" bị đảo, video cầm tay CAM-01 `33397-…` (mọi xe tải đều chạy về phía máy quay) | trước khi sửa: 7/9 cặp "sau" sai, 1/11 cặp "trước" sai (tính lại ngoại tuyến từ khung đã lưu); sau khi sửa, trên API đang chạy: 0 cặp sai | `tools/check_directions.py`, `directions.json` |
| Tìm cặp trên 5000 track giả (SQLite, Qdrant trong bộ nhớ) | 0,36 giây cho cả câu hỏi (máy này; lần khác khi máy bận: 1,21 giây) | `pytest -s … -k many`, `latency_5000.txt` |
| Chi phí hai mạng đúng kích thước, trọng số ngẫu nhiên, CPU 6 luồng, 8 ảnh cắt | ô tô 615 ms, xe máy 637 ms, câu chữ 32 ms; thêm 700 MB RAM | `tools/check_encoders.py`, `encoders_random_weights.json` |

**Chưa đo:**

- Độ chính xác của hai bộ mã hoá (MRR, R-1, mAP): chưa có dữ liệu và GPU.
- Độ chính xác của kết quả tìm cặp: chưa có câu hỏi được gán nhãn. Trọng số, giới hạn khoảng cách và thang CLIP 0,18–0,32 đều là giá trị chọn tay.
- Tỉ lệ xe rẽ thật bị bỏ sót với ±25°: chưa có nhãn hướng rẽ.
- Thời gian xử lý trên stack Docker khi có file `.pt`. Hai mạng mới làm worker chậm thêm.

## Thứ tự camera (`journey.py`)

- **Câu "A rồi đến B"**: "xe buýt ở camera A rồi đến camera B", "từ giao lộ A đến đại lộ B", "ở B sau khi qua A". Kết quả là các xe ở camera đầu nối được sang camera sau, theo đúng thứ tự và cửa sổ thời gian di chuyển trong `dataset.yaml`; thẻ kết quả ghi thời gian đến nơi, nút "Xem lộ trình" mở A → B. "A và B" vẫn là tìm ở cả hai camera. Ngày, giờ và bộ lọc camera áp dụng cho camera đầu.
- **Truy vết**: nhiều track ở B có thể cùng nối về một track ở A và chung `global_id`; bản gốc liệt kê tất cả nên lộ trình lặp B, B, B. Giờ mỗi lần xe qua một camera chỉ giữ track khớp nhất, bước kế tiếp luôn ở camera khác. Dữ liệu đã lưu không đổi, không cần "Xử lý lại".
- Chưa kết hợp thứ tự camera với quan hệ hai đối tượng trong cùng một câu.

Thử trên hai video ga An Phú → ga Thảo Điền (2026-12-27, stack `trafficlens-vntest`, chưa có bộ mã hoá huấn luyện): 39/39 lượt xe buýt không còn lặp camera. Câu hỏi trên 648 xe máy mất khoảng 11 giây. Xem ảnh 20 cặp mà ba câu hỏi trả về: khoảng 7 cặp đúng cùng một xe (xe buýt 4/6, xe máy 3/8, ô tô 0/6; do Claude xem, chưa có người kiểm lại). Thứ tự camera đúng không có nghĩa là đúng xe.

## Cần biết

- "Trước" và "sau" tính theo hướng chạy của xe mốc trong ảnh; mốc đứng yên thì theo chủ thể, cả hai đứng yên thì theo hướng nhìn của camera. Khoảng cách tính bằng cỡ vật trong ảnh, không phải mét.
- **Máy quay di chuyển** (cầm tay, lia): worker đo chuyển động của nền giữa các khung (`camera.py`) và trừ đi trước khi tính hướng, nên "trước/sau", hướng rẽ và quy tắc biển số không bị đảo. Chỉ lưu cho track gặp lúc máy di chuyển (bảng `dual_track_camera`). Lượt xử lý trước khi có phần này cần "Xử lý lại". Khi máy lia quá nhanh hoặc chuyển cảnh, hướng được coi là không rõ.
- `moto_encoder.pt` chỉ đọc ảnh. Câu tiếng Việt vẫn tìm xe máy qua vector CLIP; mạng này phục vụ nối xe giữa các camera.
- Bỏ phiếu cần ít nhất 4 ảnh cắt mỗi track. Hệ thống gốc chỉ lưu thêm ảnh khi chất lượng tăng 15 %, nên track có cỡ không đổi thường thiếu ảnh và quay về quy tắc nối cũ. Không có file `.pt` thì cũng dùng quy tắc cũ.
- YOLO không có lớp SUV và xe van: chúng nằm trong "ô tô", "xe tải" hoặc "phương tiện khác", đều thuộc nhánh ô tô. Xe đạp và người đi bộ không có nhánh riêng.
- Khi bật "Gộp các khung hình gần nhau", các chủ thể giống nhau cũng bị gộp như ở bản gốc.

## Cấu hình

Các biến `TL_DUAL_*` hay dùng, đặt trong `.env` hoặc trước lệnh `docker compose`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TL_DUAL_MAX_DT_MS` | 1500 | Δt giữa hai đối tượng |
| `TL_DUAL_BESIDE_GAP`, `_NEAR_GAP`, `_LANE_GAP` | 0,8 / 2,5 / 2,5 | khoảng cách lớn nhất cho "cạnh", "gần", "trước/sau" (số lần cỡ vật) |
| `TL_DUAL_WEIGHT_SUBJECT`, `_ANCHOR`, `_ATTRIBUTES`, `_SPATIAL` | 0,3 / 0,2 / 0,2 / 0,3 | w1 … w4 |
| `TL_DUAL_TURN_ANGLE` | 25 | góc bắt đầu tính là rẽ |
| `TL_DUAL_VOTE`, `_VOTE_WINDOW`, `_VOTE_COUNT` | true / 6 / 4 | bỏ phiếu của KSE |
| `TL_DUAL_REAR_PLATE_ONLY` | true | bỏ biển số đọc được từ xe máy đang chạy về phía camera |
| `TL_DUAL_MCS_PENALTY` | 0 | MCS khi truy vấn (0 = tắt) |
| `TL_DUAL_ENCODER_DIM` | 512 | phải khớp `--dim` lúc huấn luyện |
| `TL_AI_MEMORY` | 4g | giới hạn RAM của `ai` |

## Test

```bash
cd backend && .venv/Scripts/python -m pytest -q scripts/dualbranch/tests
```

`tests/smoke_training.py` chạy thử hai script huấn luyện trên CPU bằng dữ liệu vẽ sẵn (học, dừng rồi chạy tiếp, hai tiến trình). Nó cần torch, cách chạy ghi ở đầu file.

## Nguồn khác

- [HCMIU-CVIP](https://openaccess.thecvf.com/content/CVPR2023W/AICity/html/Le_Tracked-Vehicle_Retrieval_by_Natural_Language_Descriptions_With_Multi-Contextual_Adaptive_Knowledge_CVPRW_2023_paper.html) và [code](https://github.com/zef1611/AIC23_NLRetrieval_HCMIU_CVIP)
- [MLVR](https://openaccess.thecvf.com/content/CVPR2023W/AICity/html/Xie_A_Unified_Multi-Modal_Structure_for_Retrieving_Tracked_Vehicles_Through_Natural_CVPRW_2023_paper.html) và [code](https://github.com/eadst/MLVR)
- [MoRe](https://openaccess.thecvf.com/content/WACV2021/html/Figueiredo_MoRe_A_Large-Scale_Motorcycle_Re-Identification_Dataset_WACV_2021_paper.html)
- [AANet](https://doi.org/10.1109/MAPR59823.2023.10288740)
