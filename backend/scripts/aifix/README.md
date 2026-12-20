# Overlay sửa lỗi AI (`aifix`)

Sửa các lỗi phía AI trong "Báo cáo lỗi TrafficLens" (Nhóm 10, commit `26efc82`) mà không sửa file gốc nào. Mỗi bản sửa là một phép gán lại hoặc bọc đối tượng gốc lúc khởi động, và tắt được bằng biến `TL_AIFIX_*`.

| Lỗi | Bản sửa | Biến |
|---|---|---|
| 1. Sai màu | Phân loại lại màu trên vùng giữa ảnh xe (cắt `TL_AIFIX_COLOR_MARGIN` mỗi cạnh), câu mô tả theo loại xe ("a photo of a yellow bus"); độ tin cậy dưới `TL_AIFIX_COLOR_MIN_CONF` thì không gán màu | `TL_AIFIX_COLOR_FIX`, `_COLOR_MARGIN` (0,15), `_COLOR_MIN_CONF` (0,5) |
| 2. Nhãn và ảnh đại diện lấy từ hai vật khác nhau | Ảnh đại diện và vector ngoại hình chỉ lấy từ các khung thuộc lớp thắng phiếu | `TL_AIFIX_CLASS_CONSISTENT` |
| 5. "con người" thêm từ ngữ nghĩa "con" | Thêm "con" vào danh sách từ dừng của parser | `TL_AIFIX_STOPWORDS` ("con") |
| 6. Truy vết nối xe buýt với ô tô | Hai track khác loại không bao giờ được nối, trừ khi biển số trùng khớp; `TL_TRACE_THRESHOLD` = 0,72 (bằng `TL_LINK_THRESHOLD`) | `TL_AIFIX_STRICT_CLASS_LINK`, `TL_TRACE_THRESHOLD` |

**Chưa sửa trong overlay này:**
- **Lỗi 3** (xe lạ bị ép thành "xe tải"): cần thêm một loại xe mới, ảnh hưởng parser và giao diện.
- **Lỗi 4** (kết quả mờ hiện như bình thường): chỉ chỉnh được ngưỡng bằng `TL_SEMANTIC_MIN_SCORE`.
- **Lỗi 7, 8, 9:** dữ liệu và vận hành.
- **Lỗi 10–12:** giao diện, nằm trong `src/**`.

## Chạy (Git Bash, thư mục gốc repo)

Stack chính:

```bash
docker compose -f docker-compose.yml -f docker-compose.override.yml -f docker-compose.aifix.yml up -d --build
```

Sau đó bấm "Xử lý lại" cho các lượt Offline (README gốc), vì màu, ảnh đại diện và vector chỉ đổi khi xử lý lại.

Đo trên UA-DETRAC (cấu hình e7):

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

## Giới hạn

- **Chi phí CPU của bản sửa màu:** mỗi ảnh cắt phải qua CLIP thêm một lần (trên vùng giữa ảnh). Đặt `TL_AIFIX_COLOR_MARGIN=0` để dùng lại vector đã có, khi đó không tốn thêm lượt mã hoá nào.
- **Ngưỡng màu 0,5:** lấy từ báo cáo lỗi, chưa hiệu chỉnh. Với softmax ×100 trên 10 màu, ngưỡng này có thể bỏ màu của nhiều xe; cần đo trên tập đã gán nhãn.
- **Lỗi 2:** chưa tách một track thành hai khi lớp đổi giữa chừng. Track vẫn là một, chỉ ảnh và vector được lấy nhất quán theo lớp thắng.
- **Lỗi 6:** không sửa được thời gian `recorded_at` của video (dữ liệu khai báo khi tải video lên).
