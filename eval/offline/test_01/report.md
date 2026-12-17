# test_01 — Tìm ô tô

Tập: `baseline` · Nhóm: `vehicle_type`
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

- `b1_white_sedan`: Sedan trắng ở tiền cảnh, đi chéo từ phải sang trái; kính tối, đuôi ngắn.; [0, 3]s; [camera1_offline_1.mp4](../data/camera1_offline_1.mp4); [ảnh](evidence/b1_white_sedan_at_01s.jpg).
- `b1_black_mpv`: MPV tối màu dài, mâm sáng, từ giữa phải xuống trái.; [0, 8]s; [camera1_offline_1.mp4](../data/camera1_offline_1.mp4); [ảnh](evidence/b1_black_mpv_at_01s.jpg).
- `b1_dark_car`: Ô tô tối màu thứ hai đi từ đường phía trên xuống trái; chưa chốt màu đen/xám.; [4, 14]s; [camera1_offline_1.mp4](../data/camera1_offline_1.mp4); [ảnh](evidence/b1_dark_car_at_10s.jpg).
- `b1_white_suv`: Ô tô trắng thân cao đi phía trước xe hatchback bạc ở nửa cuối clip.; [11, 19]s; [camera1_offline_1.mp4](../data/camera1_offline_1.mp4); [ảnh](evidence/b1_white_suv_at_15s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
