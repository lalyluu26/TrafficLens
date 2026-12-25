# Công cụ đo của overlay `aifix`

Các script dùng để chọn giá trị mặc định trong `../README.md` (mục "Số đo dùng để chọn mặc định"). Kết quả ghi vào `backend/data/eval` (không commit).

Lệnh chạy trong Git Bash, từ thư mục gốc repo. Image `trafficlens-ai` cần có sẵn; nó được build cùng stack chính.

## Thử lại các câu của báo cáo lỗi trên stack đang chạy

`recheck_report.py` gửi đúng các lệnh mà giao diện dùng (`/api/commands`): 11 câu tra cứu, "Tìm cảnh tương tự" từ xe buýt CAM-02 00:13, rồi truy vết từng xe buýt. Kết quả nằm trong `backend/data/eval/recheck_<UTC>_<label>/`: `results.json`, `results.csv`, `sheet_<n>.jpg` (6 kết quả đầu của mỗi câu).

```bash
backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/recheck_report.py --label before
backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/recheck_report.py --label after --replay
```

`--replay` bấm "Reset và phát lại" / "Xử lý lại" cho **mọi** lượt trước khi đo: track, ảnh đại diện và vector cũ của các lượt đó bị thay. Lượt có kết quả đã lưu sẽ bị API từ chối. `--queries "câu 1" "câu 2"` thay các câu của báo cáo lỗi bằng câu khác; `--top N` chọn số ảnh mỗi câu.

Không có `--replay` thì script chỉ đọc, và trả lại ô tìm kiếm cùng lộ trình đang mở khi xong.

`class_sheets.py --out <thư mục>` xuất ảnh đại diện của **mọi** track, xếp theo loại (`class_<loại>.jpg`), cùng `class_tracks.csv` có cột `seen` trống để ghi loại nhìn thấy bằng mắt. Script chỉ đọc.

`--fps N` của `recheck_report.py` (chỉ đi kèm `--replay`) đặt số ảnh/giây mà camera gửi cho AI trước khi phát lại. API và giao diện không có lệnh nào đổi giá trị này, nên script chạy `update cameras set fps = N` trong container PostgreSQL (`--postgres`, mặc định `trafficlens-postgres-1`). Giá trị nằm trong database, nên vẫn giữ sau khi khởi động lại stack.

```bash
backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/recheck_report.py --label fps4 --replay --fps 4
```

## Phát hiện và theo dõi

`diag_detect.py` và `diag_track.py` chạy trên video của stack chính, đọc chỉ đọc từ volume `trafficlens_object-store`. Chúng đếm số phát hiện và số track (≥ 2 khung) theo lớp, với nhiều giá trị `imgsz` / `conf` / tham số ByteTrack.

```bash
T=$(cygpath -am backend/scripts/aifix/tools)
MSYS_NO_PATHCONV=1 docker run --rm -v trafficlens_object-store:/objects:ro -v trafficlens_model-cache:/models:ro \
  -v "$T:/w" -e YOLO_CONFIG_DIR=/tmp/yolo -e PYTHONPATH=/app -w /app trafficlens-ai \
  python /w/diag_track.py /objects/videos/<video>.mp4 --out /tmp/diag_track.json
```

`diag_detrac.py` dùng đúng các khung UA-DETRAC của một thí nghiệm (`frames_<SEQ>.jsonl`). Nó ghi ra các thí nghiệm giả `backend/data/eval/_trk_*`; chấm các thí nghiệm này bằng TrackEval:

```bash
E=$(cygpath -am backend/data/eval)
MSYS_NO_PATHCONV=1 docker run --rm -v trafficlens_model-cache:/models:ro -v "$T:/w" -v "$E:/eval" \
  -e YOLO_CONFIG_DIR=/tmp/yolo -e PYTHONPATH=/app -w /app trafficlens-ai \
  python /w/diag_detrac.py --src /eval/<thí nghiệm e7> --eval-root /eval
for d in backend/data/eval/_trk_*; do
  backend/data/eval/.venv-trackeval/Scripts/python.exe -X utf8 backend/scripts/eval/eval_tracking.py --experiment $(basename $d)
done
```

`diag_strips.py` xuất ảnh cắt theo thời gian của từng track (một hàng = một track): cách nhanh nhất để thấy một track gộp nhiều xe. Chạy như `diag_track.py`, thêm `-v <thư mục>:/out` và `--out /out`.

Chấm "nối đúng / nối nhầm" trên video không có nhãn, gồm hai bước. Bước 1 mất khoảng 6 phút cho 3 video (CAM-02 là 4K), bước 2 dưới 1 phút:

```bash
P=$(cygpath -am backend/data/eval/pseudo_gt)
D="docker run --rm -v trafficlens_object-store:/objects:ro -v trafficlens_model-cache:/models:ro -v $T:/w:ro -v $P:/out -e YOLO_CONFIG_DIR=/tmp/yolo -e PYTHONPATH=/app -w /app trafficlens-ai"
MSYS_NO_PATHCONV=1 $D python /w/pseudo_gt_detect.py /objects/videos/<video>.mp4 --out /out
MSYS_NO_PATHCONV=1 $D sh -c 'python /w/pseudo_gt_eval.py /out/*.dets.json --out /out/grid.csv; python /w/pseudo_gt_split.py /out/*.dets.json --out /out/split.csv'
```

Biến thể `_split<ngưỡng>` của `diag_detrac.py` cần thêm `-v $(cygpath -am backend/scripts/aifix):/aifix:ro`; `--only <tên,tên>` chọn biến thể.

## Câu ngữ nghĩa

`semantic_text_probe.py` xếp hạng lại các câu N11–N15 từ vector đã lưu của một thí nghiệm, để biết mức giảm đến từ phần chữ gửi cho CLIP, từ các xe không có nhãn, hay từ hệ thống. Cần dịch vụ AI của một stack đang chạy (cổng: `docker port trafficlens-ai-1`).

```bash
backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/semantic_text_probe.py \
  --ai-url http://localhost:<cổng> e7=<thí nghiệm> f2=<thí nghiệm>
```

## Xe tải và phương tiện khác (lỗi 3)

Hai script chỉ đọc, dùng để chọn quy tắc trước khi viết bản sửa:

- `type_conf_probe.py <class_tracks.csv> <thí nghiệm UA-DETRAC>`: số track dưới từng ngưỡng độ tin cậy loại xe (0,20–0,35), theo loại và theo nhãn nhìn bằng mắt (cột `seen`); bên UA-DETRAC, độ tin cậy theo loại dự đoán × loại GT.
- `other_vehicle_probe.py --ai-url http://localhost:<cổng> --main <thư mục classes> --detrac backend/data/raw/detrac --out <csv>`: CLIP xếp ảnh đại diện của stack chính và ảnh cắt GT của UA-DETRAC vào xe tải / jeepney / xe van / xe buýt / ô tô, cùng câu mô tả với `patches.OTHER_PROMPTS`.

## Màu

Mọi script màu chạy trong `backend/data/eval/color_label`. Thư mục này chứa ảnh đại diện chép từ volume `thumbnails/`, cùng `items.csv` (loại xe và màu đã lưu) và `labels.csv` (nhãn do người gán).

1. `make_sheets.py`: tạo các ảnh tổng hợp có đánh số, để gán nhãn.
2. `score_clip.py`: chạy trong image `trafficlens-ai`, gắn `-v <color_label>:/w -v backend/scripts/aifix:/aifix:ro`.
3. `score_viclip.py`: chạy bằng venv của ViCLIP-OT (`E:/ViCLIP-OT-main/.venv`).
4. `analyse.py`: tính bảng `color_accuracy.csv`.
5. `colour_pixels.py`: thử tính màu từ điểm ảnh HSV (không khá hơn CLIP, nên không đưa vào overlay).
