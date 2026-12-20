# Overlay ViCLIP-OT (Việc 3)

Thay CLIP bằng mô hình image–text tiếng Việt **ViCLIP-OT** (`minhnguyent546/ViCLIP-OT`, GPL-3.0) mà không sửa file gốc nào. Mô hình gồm DINOv3 ViT-B/16 (ảnh) và vietnamese-sbert/PhoBERT (văn bản), vector 768 chiều, huấn luyện trên ảnh toàn cảnh của UIT-OpenViIC.

Mô hình được cố định ở commit `5a4b59089007fc4943811c368dd44c12cf780988` trên Hugging Face (`TL_VICLIP_REVISION`). Mã từ xa (`trust_remote_code`) của commit này đã được đọc trước khi dùng: không có `exec`, `subprocess` hay `torch.load`; chỉ gọi mạng để tải cấu hình của vietnamese-sbert và tải ảnh khi đầu vào là URL, mà overlay không bao giờ truyền URL.

## Hai phương án

| `TL_VICLIP_MODE` | Chỉ mục vector | Re-ID và truy vết | Màu | Câu truy vấn |
|---|---|---|---|---|
| `replace` | ViCLIP-OT, 768 chiều, collection `tracks_viclip` | ViCLIP-OT | CLIP (`TL_VICLIP_COLOR=clip`) hoặc ViCLIP-OT với câu mô tả màu tiếng Việt (`viclip`) | ViCLIP-OT |
| `rerank` | CLIP như cũ (512 chiều, `tracks`), thêm collection phụ `tracks_viclip_rr` | CLIP | CLIP | CLIP lọc, rồi ViCLIP-OT xếp hạng lại top-N bằng RRF (k=60) |

Ở chế độ `rerank`:
- Khi một track kết thúc, AI worker mã hoá ảnh đại diện (best-shot) của track bằng ViCLIP-OT và ghi vào collection phụ. Nếu bước này lỗi, worker chỉ ghi cảnh báo, pipeline vẫn chạy.
- Ở bước ngữ nghĩa của tra cứu, API giữ nguyên tập kết quả đạt `TL_SEMANTIC_MIN_SCORE` của CLIP và chỉ đổi thứ tự `TL_VICLIP_RERANK_TOP_N` kết quả đầu: RRF(d) = Σ 1/(k + hạng_i(d)).
- Tìm xe giống, truy vết, Reset/Xoá đi qua chỉ mục gốc, không đổi.

## Cài đặt

1. Tải mô hình vào cache HF của máy (một lần, khoảng 885 MB):
   ```bash
   E:/ViCLIP-OT-main/.venv/Scripts/python.exe -c "from transformers import AutoModel; AutoModel.from_pretrained('minhnguyent546/ViCLIP-OT', revision='5a4b59089007fc4943811c368dd44c12cf780988', trust_remote_code=True)"
   ```
2. Image AI riêng `trafficlens-viclip-ai:local` (`Dockerfile.ai` trong thư mục này): image AI gốc nhưng dùng đúng phiên bản trong `uv.lock` của ViCLIP-OT (torch 2.9.1, transformers 4.57.3, timm 1.0.24, sentence-transformers 5.1.0). Image AI gốc dùng transformers 5.x, không chạy được mã của ViCLIP-OT.
3. Mô hình phải có sẵn trong volume `model-cache`: `run_experiment.sh` tự chép ViCLIP-OT và vietnamese-sbert từ cache HF của máy vào volume (chỉ đọc cache của máy), để không phải tải lại 885 MB. Không bật `HF_HUB_OFFLINE=1`: transformers 4.57.3 vẫn hỏi Hub thông tin mô hình khi nạp tokenizer của CLIP đa ngôn ngữ và báo lỗi khi offline.

## Chạy (Git Bash, thư mục gốc repo)

Dùng một project riêng `trafficlens-viclip` (số chiều vector khác stack gốc); lần đầu `TL_EVAL_FRESH=1`, các lần sau chỉ "Xử lý lại". README gốc: chỉ chạy một stack mỗi lúc.

```bash
# (i) thay hẳn CLIP, cấu hình phát hiện e7 (2 ảnh/giây, ngưỡng 0,15)
TL_EVAL_PROJECT=trafficlens-viclip TL_EVAL_FRESH=1 bash backend/scripts/eval/run_experiment.sh v1-viclip-replace \
    TL_SAMPLE_FPS=2 TL_DETECTOR_CONFIDENCE=0.15 TL_VICLIP_MODE=replace

# (ii) CLIP + xếp hạng lại bằng ViCLIP-OT
TL_EVAL_PROJECT=trafficlens-viclip bash backend/scripts/eval/run_experiment.sh v2-viclip-rerank \
    TL_SAMPLE_FPS=2 TL_DETECTOR_CONFIDENCE=0.15 TL_VICLIP_MODE=rerank
```

Chạy tay, không qua wrapper:

```bash
TL_VICLIP_MODE=replace docker compose -p trafficlens-viclip -f docker-compose.yml -f docker-compose.detrac.yml \
    -f docker-compose.eval.yml -f docker-compose.viclip.yml --profile ai-pipeline up -d --build
```

Hiệu chỉnh ngưỡng bằng biến môi trường, không đổi mặc định trong code: `TL_SEMANTIC_MIN_SCORE`, `TL_LINK_THRESHOLD`, `TL_TRACE_THRESHOLD`. Sau khi đổi mô hình hoặc ngưỡng: build lại image, rồi "Xử lý lại" lượt Offline (README gốc).

Đánh giá truy xuất ảnh–văn bản trên UIT-OpenViIC (venv của ViCLIP-OT, không cần Docker):

```bash
HF_HUB_OFFLINE=1 E:/ViCLIP-OT-main/.venv/Scripts/python.exe backend/scripts/viclip/eval_openviic.py \
    --data-dir E:/ViCLIP-OT-main/notebooks/UIT-OpenViIC --split test --out-dir backend/data/eval/viec3
```

## Dừng

```bash
docker compose -p trafficlens-viclip stop        # giữ dữ liệu
# (một project cho cả hai phương án: lần sau chỉ "Xử lý lại")
```

Không dùng `down -v` trên project còn dữ liệu cần giữ.

## Test

```bash
cd backend && .venv/Scripts/python -m pytest -q scripts/viclip/tests
```

Không tải mô hình: ViCLIP-OT được thay bằng một bản giả cùng giao diện, Qdrant chạy trong bộ nhớ.

## Giới hạn

- **Lệch miền:** ViCLIP-OT học trên ảnh toàn cảnh có chú thích; TrafficLens mã hoá ảnh cắt nhỏ của từng xe, thường mờ và tối.
- **Chi phí CPU:** phần ảnh là ViT-B/16 (196 mảnh ảnh), so với ViT-B/32 của CLIP (49 mảnh). Trên máy thử, mã hoá một ảnh tốn khoảng 4 lần CLIP (số đo trong `backend/data/eval/REPORT.md`).
- **Bộ nhớ:** ở chế độ `rerank`, AI worker giữ cả CLIP và ViCLIP-OT, nên `mem_limit` của AI được nâng lên 4 GB.
- **Chế độ `rerank`:** mỗi track chỉ có một vector ViCLIP-OT, lấy từ ảnh đại diện; không phải trung bình nhiều ảnh cắt như vector CLIP.
- **Điểm số:** sau khi xếp hạng lại, điểm hiển thị chỉ còn giữ thứ tự, không còn là độ tương đồng cosine.
- **Giấy phép:** mô hình theo GPL-3.0; khi phân phối lại image có mô hình, phải theo điều khoản GPL-3.0.
