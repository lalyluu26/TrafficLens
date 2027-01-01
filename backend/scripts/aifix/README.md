# Overlay sửa lỗi AI (`aifix`)

Xem [bảo vệ ID và đối chứng Tracking trên camera 1](../tracking_eval/README.md) cho thay đổi kiểm tra loại xe, mất dấu, chuyển động và ngoại hình sau ByteTrack.

Sửa các lỗi phía AI trong "Báo cáo lỗi TrafficLens" (Nhóm 10, commit `26efc82`; bản cập nhật 20/12 ở commit `19a4fa4` thêm lỗi 13) mà không sửa file gốc nào. Mỗi bản sửa là một phép gán lại hoặc bọc đối tượng gốc lúc khởi động, và tắt được bằng biến `TL_AIFIX_*`.

| Lỗi | Bản sửa | Biến (mặc định) |
|---|---|---|
| 1. Sai màu | Giữ cách tính màu của bản gốc, nhưng ảnh cắt có độ tin cậy màu dưới ngưỡng thì không gán màu ("không rõ màu"). Cắt vùng giữa ảnh và câu mô tả theo loại xe vẫn bật được, nhưng đo thấy kém hơn (xem bên dưới) | `TL_AIFIX_COLOR_FIX`, `_COLOR_MIN_CONF` (0,4), `_COLOR_MARGIN` (0), `_COLOR_CLASS_PROMPTS` (false) |
| 2. Nhãn, ảnh đại diện và màu lấy từ hai vật khác nhau | Ảnh đại diện, vector ngoại hình **và màu** chỉ lấy từ các khung thuộc lớp thắng phiếu | `TL_AIFIX_CLASS_CONSISTENT` |
| 3. Xe lạ bị ép thành "xe tải" | YOLO không có lớp jeepney, xe van hay xe ba bánh nên gọi chúng là xe tải. Khi một track thắng phiếu là xe tải kết thúc, vector ngoại hình của nó được so với câu mô tả xe tải / jeepney / xe van / xe buýt / ô tô; nếu không gần xe tải nhất thì track mang loại `other` ("Phương tiện khác"). Các loại khác không bị động đến. Phía API: nhãn tiếng Việt, các cụm "phương tiện khác", "jeepney", "xe van", "xe lam", "xe ba gác" … và danh sách loại xe của bộ hiểu câu bằng LLM (`aifix_overlay/others.py`). Ngưỡng độ tin cậy loại xe tuỳ chọn, mặc định tắt | `TL_AIFIX_OTHER_VEHICLE` (true), `_OTHER_MIN_CONF` (0 = tắt) |
| Xe máy, người đi bộ không tra được | Ở 2 ảnh/giây, xe máy và người đi xa hơn kích thước của chính nó giữa hai khung: IoU bằng 0, và phát hiện có độ tin cậy 0,3–0,5 không bao giờ mở track (ngưỡng gốc 0,5). Bộ theo dõi dùng IoU có đệm (BIoU) và hạ ngưỡng. YOLO nhận ảnh 960 thay vì 640 và ngưỡng phát hiện 0,25 thay vì 0,35 (hai giá trị này đặt trong `docker-compose.aifix.yml`, mặc định trong code giữ nguyên) | `TL_AIFIX_TRACKER_FIX`, `_TRACKER_IOU_BUFFER` (0,5), `_TRACKER_HIGH_CONF` (0,3), `_TRACKER_ACTIVATION` (0,25), `_DETECTOR_IMGSZ` (960; 0 = 640), `TL_DETECTOR_CONFIDENCE` (0,25) |
| Một track gộp nhiều xe | Khi xe rời khung hình, IoU có đệm dễ nối track đó sang xe vừa tới; cả track chỉ còn một ảnh đại diện, nên các xe khác không tra ra được. Bản sửa mở track mới khi khung mới gần như không chồng khung cũ (IoU < 0,3) **và** histogram màu HSV khác hẳn (hệ số Bhattacharyya < ngưỡng) | `TL_AIFIX_TRACKER_SPLIT` (0,8; 0 = tắt) |
| Người đi xe máy / xe đạp thành "người đi bộ" | YOLO hay chỉ thấy người mà không thấy xe. Mỗi khung "person" còn lại được CLIP so với câu mô tả người đi bộ / đi xe máy / đi xe đạp trên ảnh cắt rộng thêm 40 %, rồi mang loại xe tương ứng trước khi vào bộ theo dõi | `TL_AIFIX_RIDER_FIX` (true) |
| 5. "con người" thêm từ ngữ nghĩa "con" | Thêm "con" vào danh sách từ dừng của parser | `TL_AIFIX_STOPWORDS` ("con") |
| Câu mô tả tự do xếp hạng gần ngẫu nhiên (không có trong báo cáo lỗi) | Bộ phân tích gốc bỏ các từ đã biết trước khi đưa câu cho CLIP: "xe bốn chỗ nhỏ gọn" chỉ còn "bốn nhỏ gọn". Bản sửa giữ nguyên bộ lọc (loại xe, màu, camera, thời gian) nhưng gửi nguyên câu cho CLIP. Câu không có phần mô tả thì không đổi | `TL_AIFIX_SEMANTIC_FULL_QUESTION` (true) |
| Chữ "người" luôn thành loại "người đi bộ" (không có trong báo cáo lỗi) | Ba quy tắc trong `aifix_overlay/questions.py`: (1) "người" đứng sau tên xe chỉ bổ nghĩa cho xe ("xe máy chở hai người"); (2) người đi xe là xe đó, không nêu loại thì là xe máy hoặc xe đạp ("người đi xe", cả "xe hai bánh"); (3) màu của mũ, ba lô, túi không lọc như màu của vật, và màu quần áo không lọc như màu của xe. "người và xe máy", "người đi bộ", "người đứng cạnh xe buýt", "người chờ xe buýt" vẫn hiểu như cũ | `TL_AIFIX_PEOPLE_WORDS` (true) |
| 6. Truy vết nối nhầm | Hai track khác loại không bao giờ được nối, trừ khi biển số trùng khớp; `TL_TRACE_THRESHOLD` = 0,72. Mới: nếu một ứng viên khác cùng loại, trong cửa sổ thời gian, có điểm ngoại hình cách ứng viên tốt nhất dưới `TL_AIFIX_LINK_MARGIN` thì không nối (không phân biệt được) | `TL_AIFIX_STRICT_CLASS_LINK`, `_LINK_MARGIN` (0,02), `TL_TRACE_THRESHOLD` |
| 13. "Tìm cảnh tương tự" ra vật khác | Chỉ giữ kết quả cùng loại với ảnh mẫu; kết quả cùng lượt phát, cách ảnh mẫu dưới 10 giây (cùng khung cảnh) bị nhân điểm 0,5 nên xuống cuối; ngưỡng điểm tối thiểu tuỳ chọn | `TL_AIFIX_SIMILAR_SAME_CLASS`, `_SIMILAR_SCENE_SECONDS` (10), `_SIMILAR_SCENE_PENALTY` (0,5), `_SIMILAR_MIN_SCORE` (0 = tắt) |

**Chưa sửa trong overlay này:**
- **Lỗi 4** (kết quả mờ hiện như bình thường): chỉ chỉnh được ngưỡng bằng `TL_SEMANTIC_MIN_SCORE`. Ảnh mờ ít nhất không còn bị gán màu (lỗi 1): ảnh mờ có độ tin cậy màu thấp.
- **Lỗi 7, 8, 9:** dữ liệu và vận hành.

**Lỗi 10–12** là lỗi giao diện, đã sửa trực tiếp trong `src/**` (không thuộc overlay này, nên không tắt được bằng biến môi trường).

**Lỗi 3** cần thêm một dòng vào file gốc `src/data/labels.ts` (`other: "Phương tiện khác"`): dòng chi tiết kết quả và thẻ "Hệ thống hiểu câu hỏi" hiện thẳng mã loại xe, và overlay không đổi được giao diện. README gốc vẫn ghi "5 loại xe" (không sửa).

## Chạy (Git Bash, thư mục gốc repo)

Stack chính:

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.aifix.yml up -d --build
```

Sau đó bấm "Xử lý lại" cho các lượt Offline (README gốc), vì màu, ảnh đại diện và vector chỉ đổi khi xử lý lại.

Đo trên UA-DETRAC (cấu hình e7; `run_experiment.sh` đặt ảnh 640 trừ khi truyền `TL_AIFIX_DETECTOR_IMGSZ=960`):

```bash
TL_EVAL_PROJECT=trafficlens-eval-aifix TL_EVAL_FRESH=1 bash backend/scripts/eval/run_experiment.sh f1-aifix \
    TL_SAMPLE_FPS=2 TL_DETECTOR_CONFIDENCE=0.15 TL_AIFIX=1
```

Kết hợp với ViCLIP-OT: thêm `docker-compose.aifix.yml` **sau** `docker-compose.viclip.yml`, với `TL_AIFIX_AI_BASE=viclip_overlay.ai` và `TL_AIFIX_API_BASE=viclip_overlay.app`. `run_experiment.sh` tự đặt hai biến này khi có cả `TL_VICLIP_MODE` và `TL_AIFIX=1`.

## Dừng và gỡ

Chạy lại `docker compose ... up -d` **không** có `-f docker-compose.aifix.yml`, rồi "Xử lý lại".

## Test

```bash
cd backend && .venv/Scripts/python -m pytest -q scripts/aifix/tests
```

## Trước và sau trên stack chính

Bốn video của stack chính (65 giây), các câu trong báo cáo lỗi. Lệnh: `tools/recheck_report.py --label before` (stack gốc), `--label after2 --replay` (có overlay, 2 ảnh/giây) và `--label fps4 --replay --fps 4` (có overlay, 4 ảnh/giây). Kết quả: `backend/data/eval/recheck_20261221T142415Z_before/`, `recheck_20261221T150608Z_after2/`, `recheck_20261221T154214Z_fps4/`. "Đúng loại" do Claude xem ảnh đại diện của mọi track (`sheet_all_classes.jpg`; ở 4 ảnh/giây là `classes/class_<loại>.jpg` và cột `seen` của `classes/class_tracks.csv`), **chưa có người duyệt**.

| Câu | Gốc, 2 ảnh/giây | Overlay, 2 ảnh/giây | Đúng loại | Overlay, 4 ảnh/giây | Đúng loại |
|---|---|---|---|---|---|
| xe máy | 0 | 11 | 11/11 | **27** | 24/27 (3 vệt đèn mờ ở CAM-02) |
| xe đạp | 0 | 5 | 4/5 | 4 | 4/4 |
| con người | | 2 | 2/2 | **13** | 12/13 (một xe máy) |
| người đi bộ | 1 (là ô tô) | 2 | 2/2 | 5 | 5/5 |
| xe buýt | 6 | 17 | 13/17 | **44** | 39/44 (2 xe van, 1 ô tô, 2 ảnh không rõ) |
| xe tải | 2 (jeepney) | 8 | 0/8 | 15 | 0/15 (9 jeepney, 5 xe van, 1 xe buýt): lỗi 3 chưa sửa |
| xe buýt màu vàng | 2 (đều sai) | 1 | 1/1 | 3 | 3/3; xe trong báo cáo (CAM-02 giây 13) đứng đầu |
| xe buýt màu xanh | 1 (xe màu vàng) | 0 | | 0 | nhìn bằng mắt có 9 track xe xanh lá, 2 xe xanh dương, đều không đủ tin cậy để gán màu |
| Tìm cảnh tương tự từ xe buýt CAM-02 giây 13 | 51, gồm 43 ô tô | 13, đều có nhãn xe buýt | | 37, đều có nhãn xe buýt | |
| Truy vết từng xe buýt | xe nào cũng bị nối | không xe nào bị nối | | không xe nào bị nối | |
| Thời gian xử lý | | 130 khung, khoảng 3 phút 20 giây | | 250 khung, 8 phút 23 giây | |

- **4 ảnh/giây tìm được nhiều vật hơn, đổi lại xử lý lâu hơn khoảng 2,5 lần.** Trên CPU, AI chậm hơn thời gian thực khoảng 8 lần (503 giây cho 65 giây video), nên chỉ hợp với video ngắn. Quay về: `tools/recheck_report.py --label fps2 --replay --fps 2`.
- Một vật có thể hiện nhiều lần, vì track bị đứt: trong 24 track xe máy đúng có ít nhất 3 track là xe đã có. Số track không phải số xe.
- "Ô tô màu đỏ" vẫn kém ở CAM-02: đèn hậu ban đêm làm CLIP chọn màu đỏ.

**Câu có chữ "người"** (`--label people_before` / `people_after --top 8 --queries ...`, `recheck_20261221T161546Z_people_before/`, `recheck_20261221T161602Z_people_after/`; 4 ảnh/giây):

| Câu | Trước | Sau |
|---|---|---|
| xe hai bánh chở hai người | 13 người đi bộ | 27 xe máy, 4 xe đạp |
| người đi xe đội mũ bảo hiểm vàng | 0 | 27 xe máy, 4 xe đạp; người đội mũ vàng ở hạng 4 |
| xe máy chở hai người | 27 xe máy, 13 người đi bộ | 27 xe máy |
| người chạy xe máy | 19 xe máy, 5 người đi bộ | 19 xe máy |
| xe buýt chở nhiều người | 44 xe buýt, 13 người đi bộ | 44 xe buýt |
| người đeo ba lô / người đi bộ / con người | 13 / 5 / 13 người | không đổi |

## Số đo dùng để chọn mặc định

Mọi số dưới đây đo trên commit `19a4fa4` cộng các thay đổi chưa commit của overlay này; file kết quả nằm trong `backend/data/eval` (không commit).

**Màu (lỗi 1).** 147 ảnh đại diện track (52 của 3 video stack chính, 95 của UA-DETRAC), màu do người gán bằng mắt, cần được duyệt lại (`color_label/labels.csv`; "a|b" chấp nhận cả hai màu, 22 ảnh mờ ghi "unknown"). Kết quả `color_label/color_accuracy.csv`, script trong `tools/` (xem `tools/README.md`). Trên 125 ảnh có màu rõ:

| Cách tính | Ngưỡng | Có màu | Đúng / có màu | Sai / tất cả |
|---|---|---|---|---|
| CLIP gốc (ảnh cắt đủ, câu "a photo of a red vehicle") | không | 100 % | 0,64 | 0,36 |
| CLIP gốc | 0,4 | 51 % | 0,73 | 0,14 |
| CLIP gốc | 0,5 | 34 % | 0,81 | 0,06 |
| Vùng giữa (cắt 15 %) + câu theo loại xe (bản sửa cũ) | không | 100 % | 0,52 | 0,48 |
| Vùng giữa (cắt 15 %), câu gốc | không | 100 % | 0,54 | 0,46 |
| Ảnh đủ, câu theo loại xe | không | 100 % | 0,62 | 0,38 |
| ViCLIP-OT, câu tiếng Việt | không | 100 % | 0,52 | 0,48 |

Cắt vùng giữa làm màu kém đi (mất phần thân xe ở ảnh cắt nhỏ); câu theo loại xe không giúp gì. Phần có ích là ngưỡng: 0,4 giảm tỉ lệ gán sai từ 36 % xuống 14 % nhưng một nửa số xe không còn màu (tìm "xe màu đỏ" sẽ không ra các xe đó). Trong 39 xe có màu thật sự (không phải trắng, đen, xám, bạc), ngưỡng 0,4 chỉ giữ đúng 10, không ngưỡng thì 20. Tính màu trực tiếp từ điểm ảnh HSV (`tools/colour_pixels.py`) không khá hơn: đúng 0,70–0,73 trên các ảnh có màu, tìm được 6–11/39 xe có màu. Muốn ít sai hơn nữa: `TL_AIFIX_COLOR_MIN_CONF=0.5`; muốn tìm được nhiều hơn và chấp nhận sai: `0`. Số đo trên ảnh đại diện (một ảnh mỗi track); trong pipeline, ngưỡng áp lên từng ảnh cắt trước khi bầu màu của track.

**Bộ theo dõi.** Tái hiện offline bước phát hiện và theo dõi của AI worker trên đúng các khung UA-DETRAC của thí nghiệm e7 (`backend/data/eval/_trk_*`, script `tools/diag_detrac.py`), chấm bằng TrackEval (`eval_tracking.py`), mức track đã lưu (≥ 2 khung). Bản gốc ở conf 0,15 cho lại đúng số của e7 (IDF1 0,719, 31 lần đổi ID, 95 track).

| conf YOLO | Ảnh vào | Bộ theo dõi | HOTA | IDF1 | MOTA | Đổi ID | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 0,35 (mặc định của code) | 640 | gốc | 0,530 | 0,692 | 0,549 | 29 | 27 | 210 |
| 0,35 | 640 | BIoU 0,5 | 0,607 | 0,786 | 0,661 | 11 | 36 | 153 |
| 0,25 | 640 | gốc | 0,539 | 0,704 | 0,558 | 29 | 36 | 196 |
| 0,25 | 960 | gốc | 0,604 | 0,790 | 0,624 | 13 | 79 | 130 |
| 0,25 | 640 | BIoU 0,5 | 0,620 | 0,796 | 0,685 | 13 | 54 | 119 |
| **0,25** | **960** | **BIoU 0,5** (mặc định của overlay) | 0,624 | 0,774 | 0,658 | 18 | 108 | 76 |
| 0,15 (e7) | 640 | gốc | 0,548 | 0,719 | 0,580 | 31 | 37 | 180 |
| 0,15 | 640 | BIoU 0,3 | 0,616 | 0,787 | 0,663 | 13 | 80 | 106 |
| 0,15 | 640 | BIoU 0,5 | 0,607 | 0,761 | 0,659 | 18 | 90 | 93 |

BIoU đi cùng ngưỡng ghép 0,3 và ngưỡng mở track 0,25. Trên UA-DETRAC (ô tô, ảnh ngang) ảnh 960 không hơn 640: bỏ sót ít hơn (76 so với 119) nhưng báo nhầm nhiều hơn (108 so với 54). Overlay chọn 960 vì xe máy và người ở video dọc CAM-03. Số track ≥ 2 khung ở CAM-03, 2 ảnh/giây, chỉ đếm, không có nhãn:

| conf | Ảnh vào | Bộ theo dõi | Xe máy | Người |
|---|---|---|---|---|
| 0,35 | 640 | gốc | 0 | 0 |
| 0,35 | 640 | BIoU 0,5 | 2 | 1 |
| 0,35 | 960 | BIoU 0,5 | 5 | 6 |
| 0,25 | 640 | BIoU 0,5 | 6 | 3 |
| 0,25 | 960 | BIoU 0,5 | 7 | 6 |

CAM-01 (conf 0,25, ảnh 640): từ 1 lên 14 track ô tô. Ảnh 960 tốn khoảng 2,6 lần thời gian phát hiện.

**Tách track khi vật đổi.** Hai phép đo độc lập (script `tools/pseudo_gt_*.py` và `tools/diag_detrac.py`):

1. Ba video stack chính không có nhãn. Định danh tham chiếu lấy từ ByteTrack chạy ở ~30 ảnh/giây trên cùng phát hiện (conf 0,25, ảnh 960), rồi chấm các biến thể ở 2 ảnh/giây. "Tra ra được" = số vật chiếm đa số ở ít nhất một track đã lưu, trên tổng số vật có ≥ 2 quan sát. Đây là thước so sánh giữa các biến thể, không phải độ chính xác tuyệt đối.

| Biến thể | CAM-01 + CAM-03 | trong đó xe máy, xe đạp, người | CAM-02 (tua nhanh) |
|---|---|---|---|
| Bản gốc (conf 0,25, ảnh 960) | 29/96 | 0/26 | 35/113 |
| BIoU 0,5 | 53/96 | 9/26 | 44/113 |
| BIoU 0,5 + tách ở 0,8 | 57/96 | 12/26 | 64/113 |

2. UA-DETRAC có nhãn thật (không dùng để chọn ngưỡng ở bước 1); 0,8 cho HOTA và MOTA cao nhất trong 0,6 / 0,7 / 0,8 / 0,9 ở cả ba cấu hình:

| Cấu hình (BIoU 0,5) | HOTA | IDF1 | MOTA | Đổi ID |
|---|---|---|---|---|
| conf 0,15, ảnh 640: không tách → tách 0,8 | 0,607 → 0,629 | 0,761 → 0,795 | 0,659 → 0,690 | 18 → 17 |
| conf 0,25, ảnh 640: không tách → tách 0,8 | 0,620 → 0,630 | 0,796 → 0,805 | 0,685 → 0,690 | 13 → 12 |
| conf 0,25, ảnh 960: không tách → tách 0,8 | 0,624 → 0,653 | 0,774 → 0,807 | 0,658 → 0,688 | 18 → 17 |

**Số ảnh/giây là giới hạn chính.** Cùng thước đo 1, với BIoU 0,5 và bộ theo dõi riêng cho ô tô và cho người/xe hai bánh (chưa tách track): CAM-03 tra ra được 41/70 vật ở 2 ảnh/giây, 51/70 ở 3–4, 55/70 ở 5; riêng xe máy, xe đạp và người 11/26 → 21/26 (3) → 22/26 (4). CAM-01: 16/26 → 21/26 (3) → 24/26 (4). Chi phí tăng theo số ảnh. Lần chạy thật ở 4 ảnh/giây trên stack chính: xem bảng "Trước và sau".

**Chạy thật trên UA-DETRAC** (`20261221T151054Z_f2-aifix_e7b26576`, cấu hình e7: 2 ảnh/giây, conf 0,15, ảnh 640; DB khớp phép tính offline): HOTA 0,548 → 0,629, IDF1 0,719 → 0,795, đổi ID 31 → 17, recall xe 0,695 → 0,837, precision 0,917 → 0,876. Câu tra theo thuộc tính: mAP 0,457 → 0,649.

**Câu mô tả tự do.** Ở lượt đó, câu ngữ nghĩa lại giảm (mAP 0,372 → 0,216) vì hai lý do (`tools/semantic_text_probe.py`): phần chữ còn lại sau khi bộ phân tích bỏ từ gần như không mang nghĩa, nên thứ tự gần ngẫu nhiên và xấu đi khi có nhiều track hơn; và 72/143 track xe nằm ngoài vùng có nhãn của UA-DETRAC (bản gốc: 25/86) nên bị tính là sai. `TL_AIFIX_SEMANTIC_FULL_QUESTION` sửa lý do thứ nhất (`20261221T155519Z_f3-aifix_6a1bd025`, mọi thứ khác giữ nguyên):

| 15 câu ngữ nghĩa | mAP | P@10 | R@10 | MRR | mAP khi bỏ xe không có nhãn |
|---|---|---|---|---|---|
| Bản gốc (e7) | 0,372 | 0,247 | 0,370 | 0,513 | 0,536 |
| Overlay, phần chữ đã bỏ từ | 0,216 | 0,153 | 0,232 | 0,293 | 0,430 |
| Overlay, nguyên câu (mặc định) | 0,333 | 0,267 | 0,520 | 0,590 | 0,627 |

Theo ngôn ngữ, so với phần chữ đã bỏ từ: có dấu 0,090 → 0,389, không dấu 0,078 → 0,170, tiếng Anh 0,480 → 0,441. Chỉ có 5 nhu cầu × 3 ngôn ngữ. Trên stack chính, 3 trong 7 câu thử tốt lên rõ, 4 câu gần như không đổi.

**Người đi xe.** 110 khung "person" của 3 video (2 ảnh/giây), nhãn gán bằng mắt (`pseudo_gt/rider_labeled.json`; 4 khung không phải người bị loại). Trên ảnh cắt rộng: 54/54 người đi bộ giữ nguyên, 16/16 xe đạp đúng; xe máy 24/36 đúng, 4 thành xe đạp, 8 vẫn là người đi bộ. Trên ảnh cắt sát chỉ nhận được 22/52 người đi xe. CAM-02 và CAM-03 mỗi nơi một góc quay, nên con số này chưa đại diện cho camera khác.

**Tìm cảnh tương tự và truy vết (lỗi 6, 13).** Trên dữ liệu Re-ID có nhãn của UA-DETRAC (`reid.json`), điểm CLIP của hai xe khác nhau trung bình 0,89, của cùng một xe 0,85 (AUC 0,29 ở mức track): **không ngưỡng nào tách được đúng và sai**, nên `_SIMILAR_MIN_SCORE` để tắt. Với ViCLIP-OT (AUC 0,64) ngưỡng 0,85 giữ 67 % cặp đúng và 25 % cặp sai. Phép kiểm chênh lệch (`_LINK_MARGIN`), đo trong cùng camera: ứng viên đứng đầu đúng 7 % với CLIP; giữ lại khi chênh ≥ 0,02 thì còn 11 % lượt, đúng 13 %. Với ViCLIP-OT: 28 %, và 61 % trên 25 % lượt được giữ. Nghĩa là với CLIP, truy vết sẽ ít khi tìm thấy gì; đó là đúng hơn là nối nhầm.

## Giới hạn

- **Chi phí CPU:** mặc định bản sửa màu không mã hoá thêm. Chỉ khi `TL_AIFIX_COLOR_MARGIN` > 0, mỗi ảnh cắt phải qua CLIP thêm một lần.
- **Nhãn màu do một người gán**, chưa có người thứ hai duyệt; 147 ảnh là ít.
- **Người đi xe:** thêm một lần mã hoá CLIP cho mỗi khung "person". Khung của người được lưu với loại xe, nên màu thường là màu áo người lái, không phải màu xe.
- **Checkpoint:** worker lưu bộ theo dõi vào PostgreSQL sau mỗi lô. Bật hoặc tắt overlay khi có lượt đang phát dở sẽ trộn hai bộ theo dõi: đợi lượt xong rồi "Reset và phát lại" / "Xử lý lại".
- **CAM-02 là video tua nhanh:** giữa hai khung, xe gần như đổi hết, nên track ở đây vẫn hay gộp nhiều xe (độ thuần 0,57 sau khi tách, 0,34 trước khi tách).
- **Bộ theo dõi:** chỉ có nhãn để chấm trên UA-DETRAC (ô tô, ban ngày); với xe máy ở stack chính mới đếm số track, chưa có nhãn.
- **Câu có chữ "người":** bản sửa chỉ chọn đúng loại xe; thứ tự vẫn do CLIP. CLIP không đếm được "hai người", và khung xe máy của YOLO thường cắt mất đầu người lái nên khó thấy mũ. Các quy tắc viết theo cụm từ, nên cách nói lạ vẫn có thể bị hiểu sai.
- **Lỗi 3:** chỉ có 1 xe tải thật có nhãn để thử (UA-DETRAC MVI_20011), nên chưa biết bao nhiêu xe tải thật sẽ bị gọi nhầm là "phương tiện khác". Jeepney và xe van chỉ thành "phương tiện khác", chưa có loại riêng: CLIP gọi 17/39 xe buýt đúng là jeepney và 8/40 ô tô là xe van, nên thêm loại mới sẽ gắn sai nhiều xe đang đúng; muốn nhận ra chúng phải huấn luyện thêm. "xe van" chỉ ra các xe van YOLO gọi là xe tải; xe van YOLO gọi là ô tô vẫn là ô tô.
- **Lỗi 13:** lọc cùng loại phụ thuộc vào nhãn loại đúng (lỗi 2, 3). Tìm bằng ảnh tải lên (không có ảnh mẫu trong chỉ mục) không lọc được theo loại.
- **Lỗi 2:** chưa tách một track thành hai khi lớp đổi giữa chừng. Track vẫn là một, chỉ ảnh và vector được lấy nhất quán theo lớp thắng.
- **Lỗi 6:** không sửa được thời gian `recorded_at` của video (dữ liệu khai báo khi tải video lên).
