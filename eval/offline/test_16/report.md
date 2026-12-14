# test_16 — Tìm ô tô

Tập: `extended` · Nhóm: `time_filter`
Trạng thái mới nhất: **NOT_RUN**
Ground Truth: **NEEDS_MANUAL_VERIFICATION**

Đầu vào: Tìm ô tô

Tiêu chí: Precision ≥ 0.8 và Recall ≥ 0.8 sau đối chiếu đầy đủ; truy vấn rỗng phải trả 0 đối tượng.

## Chỉ số

| Chỉ số | Giá trị |
|---|---:|
| pass_rate | N/A |
| quality_included | 0 |
| quality_excluded | 1 |
| ranking_included | 0 |
| ranking_excluded | 1 |
| latency_included | 0 |
| precision | N/A |
| recall | N/A |
| f1 | N/A |
| precision_at_5 | N/A |
| recall_at_5 | N/A |
| mrr | N/A |
| response_avg_ms | N/A |
| response_p50_ms | N/A |
| response_p95_ms | N/A |

## Minh chứng và giới hạn

NEEDS_MANUAL_VERIFICATION: đã quan sát video qua ảnh trích mỗi giây; chưa khẳng định danh sách đầy đủ, chưa chốt ranh giới từng track/xe bị che khuất. Không được dùng danh sách tạm này làm tổng số đối tượng để tính Recall.

- `e1_white_suv`: SUV trắng thân cao, kính đen, đi từ phải xuống trái giữa nhiều xe máy.; [10, 19]s; [camera1_offline_2.mp4](../data/camera1_offline_2.mp4); [ảnh](evidence/e1_white_suv_at_16s.jpg).
- `e1_silver_car`: Ô tô bạc đi trước SUV trắng; không gộp với xe trắng chỉ do ánh sáng.; [5, 16]s; [camera1_offline_2.mp4](../data/camera1_offline_2.mp4); [ảnh](evidence/e1_silver_car_at_12s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
