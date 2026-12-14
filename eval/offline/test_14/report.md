# test_14 — Tìm xe buýt màu xanh dương

Tập: `extended` · Nhóm: `type_color`
Trạng thái mới nhất: **NOT_RUN**
Ground Truth: **VERIFIED**

Đầu vào: Tìm xe buýt màu xanh dương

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

Đã quan sát contact sheet 0–19s và ảnh gốc tại 1s, 7s, 10s, 12s: một xe buýt xanh đi từ tiền cảnh vào hàng xe xa, không thấy xe buýt khác trong clip. Đối chiếu kết quả vẫn cần ảnh vì DTO không có bbox.

- `e2_bus`: Xe buýt xanh dương/cyan thân lớn, mảng quảng cáo xanh đậm, hình trắng ở đuôi; đi từ trái lên đường trên phải và còn trong hàng xe xa.; [0, 19.967]s; [camera2_offline_2.mp4](../data/camera2_offline_2.mp4); [ảnh](evidence/e2_bus_at_01s.jpg).

## Lịch sử chạy

| Lần | Batch | Trạng thái | Thời gian ms | Lý do |
|---|---|---|---:|---|
| N/A | N/A | NOT_RUN | N/A | Chưa chạy |

## Phân tích lỗi

N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế.

Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.
