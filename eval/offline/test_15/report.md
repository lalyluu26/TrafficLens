# test_15 — Tìm ô tô

Tập: `extended` · Nhóm: `camera_filter`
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

- `e3_black_suv`: SUV đen thân cao đi từ phải sang trái, mất một phần sau thân cây.; [0, 5]s; [camera3_offline_2.mp4](../data/camera3_offline_2.mp4); [ảnh](evidence/e3_black_suv_at_05s.jpg).
- `e3_black_sedan`: Sedan đen thứ hai, thân thấp hơn SUV, đi từ trái sang phải.; [12, 18]s; [camera3_offline_2.mp4](../data/camera3_offline_2.mp4); [ảnh](evidence/e3_black_sedan_at_13s.jpg).
- `e3_cyan_mpv`: MPV xanh ngọc/turquoise có chữ sáng bên hông, từ trái lên đường bên phải; màu xanh ngọc không đồng nhất chắc chắn với nhãn blue của AI.; [3, 13]s; [camera3_offline_2.mp4](../data/camera3_offline_2.mp4); [ảnh](evidence/e3_cyan_mpv_at_05s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
