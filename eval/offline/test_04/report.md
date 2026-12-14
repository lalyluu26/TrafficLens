# test_04 — Tìm xe màu đỏ

Tập: `baseline` · Nhóm: `color`
Trạng thái mới nhất: **NOT_RUN**
Ground Truth: **NEEDS_MANUAL_VERIFICATION**

Đầu vào: Tìm xe màu đỏ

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

- `b2_red_sedan`: Sedan đỏ phía trên chiếc hatchback đỏ, đi từ trái sang phải.; [9, 14]s; [camera2_offline_1.mp4](../data/camera2_offline_1.mp4); [ảnh](evidence/b2_red_sedan_at_10s.jpg).
- `b2_red_hatch`: Hatchback đỏ gần máy quay hơn sedan, phần đuôi tròn/cao.; [9, 14]s; [camera2_offline_1.mp4](../data/camera2_offline_1.mp4); [ảnh](evidence/b2_red_hatch_at_10s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
