# test_17 — Find white cars

Tập: `extended` · Nhóm: `english`
Trạng thái mới nhất: **NOT_RUN**
Ground Truth: **NEEDS_MANUAL_VERIFICATION**

Đầu vào: Find white cars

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

- `e2_white_suv`: SUV trắng đi từ trái lên đường phía trên phải; phân biệt van trắng thân hộp xuất hiện sau.; [2, 10]s; [camera2_offline_2.mp4](../data/camera2_offline_2.mp4); [ảnh](evidence/e2_white_suv_at_03s.jpg).
- `e2_white_mpv`: MPV trắng dài đi phía sau xe tải thùng bạt; không phải van giao hàng trắng.; [8, 14]s; [camera2_offline_2.mp4](../data/camera2_offline_2.mp4); [ảnh](evidence/e2_white_mpv_at_10s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
