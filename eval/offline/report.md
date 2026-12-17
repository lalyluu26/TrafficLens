# Báo cáo kiểm thử tra cứu Offline — Giai đoạn 2.3

Tổng số test: **20**.

Bộ dữ liệu được chuẩn bị từ video thực tế. Không có kết quả giả định. Ground Truth chưa hoàn chỉnh không được dùng chấm chất lượng.

| Trạng thái | Số test |
|---|---:|
| PASS | 0 |
| FAIL | 0 |
| ERROR | 0 |
| NOT_RUN | 20 |
| MISSING_DATA | 0 |
| NEEDS_MANUAL_VERIFICATION | 0 |

Ground Truth cần xác minh: **18** test: test_01, test_02, test_03, test_04, test_05, test_06, test_07, test_08, test_09, test_10, test_12, test_13, test_15, test_16, test_17, test_18, test_19, test_20. Đây là trạng thái đáp án, độc lập với trạng thái chạy NOT_RUN.

## Từng test

| Test | Tập | Nhóm | Đầu vào | Camera/video | Trạng thái |
|---|---|---|---|---|---|
| [test_01](test_01/report.md) | baseline | vehicle_type | Tìm ô tô | CAM-01 / camera1_offline_1.mp4 | NOT_RUN |
| [test_02](test_02/report.md) | baseline | vehicle_type | Tìm xe máy | CAM-03 / camera3_offline_1.mp4 | NOT_RUN |
| [test_03](test_03/report.md) | baseline | color | Tìm xe màu trắng | CAM-01 / camera1_offline_1.mp4 | NOT_RUN |
| [test_04](test_04/report.md) | baseline | color | Tìm xe màu đỏ | CAM-02 / camera2_offline_1.mp4 | NOT_RUN |
| [test_05](test_05/report.md) | baseline | type_color | Tìm ô tô màu đen | CAM-02 / camera2_offline_1.mp4 | NOT_RUN |
| [test_06](test_06/report.md) | baseline | camera_filter | Tìm xe máy | CAM-02 / camera2_offline_1.mp4 | NOT_RUN |
| [test_07](test_07/report.md) | baseline | time_filter | Tìm ô tô | CAM-03 / camera3_offline_1.mp4 | NOT_RUN |
| [test_08](test_08/report.md) | baseline | vietnamese_unaccented | tim xe may | CAM-01 / camera1_offline_1.mp4 | NOT_RUN |
| [test_09](test_09/report.md) | baseline | image_upload | evidence/query.jpg | CAM-01 / camera1_offline_1.mp4 | NOT_RUN |
| [test_10](test_10/report.md) | baseline | similarity | b2_red_sedan | CAM-02 / camera2_offline_1.mp4 | NOT_RUN |
| [test_11](test_11/report.md) | extended | vehicle_type | Tìm xe buýt | CAM-02 / camera2_offline_2.mp4 | NOT_RUN |
| [test_12](test_12/report.md) | extended | color | Tìm xe màu đen | CAM-03 / camera3_offline_2.mp4 | NOT_RUN |
| [test_13](test_13/report.md) | extended | type_color | Tìm ô tô màu trắng | CAM-01 / camera1_offline_2.mp4 | NOT_RUN |
| [test_14](test_14/report.md) | extended | type_color | Tìm xe buýt màu xanh dương | CAM-02 / camera2_offline_2.mp4 | NOT_RUN |
| [test_15](test_15/report.md) | extended | camera_filter | Tìm ô tô | CAM-03 / camera3_offline_2.mp4 | NOT_RUN |
| [test_16](test_16/report.md) | extended | time_filter | Tìm ô tô | CAM-01 / camera1_offline_2.mp4 | NOT_RUN |
| [test_17](test_17/report.md) | extended | english | Find white cars | CAM-02 / camera2_offline_2.mp4 | NOT_RUN |
| [test_18](test_18/report.md) | extended | image_upload | evidence/query.jpg | CAM-03 / camera3_offline_2.mp4 | NOT_RUN |
| [test_19](test_19/report.md) | extended | similarity | e3_black_suv | CAM-03 / camera3_offline_2.mp4 | NOT_RUN |
| [test_20](test_20/report.md) | extended | no_results | Tìm xe tải màu hồng | CAM-03 / camera3_offline_2.mp4 | NOT_RUN |

## Chỉ số toàn bộ (macro average)

| Chỉ số | Giá trị |
|---|---:|
| pass_rate | N/A |
| quality_included | 0 |
| quality_excluded | 20 |
| ranking_included | 0 |
| ranking_excluded | 20 |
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

## Theo tập

| Nhóm | Tổng | PASS | FAIL | ERROR | NOT_RUN | Thiếu dữ liệu | Cần xác minh | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 0 | 0 | 0 | 10 | 0 | 0 | N/A |
| extended | 10 | 0 | 0 | 0 | 10 | 0 | 0 | N/A |

## Theo chức năng

| Nhóm | Tổng | PASS | FAIL | ERROR | NOT_RUN | Thiếu dữ liệu | Cần xác minh | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| camera_filter | 2 | 0 | 0 | 0 | 2 | 0 | 0 | N/A |
| color | 3 | 0 | 0 | 0 | 3 | 0 | 0 | N/A |
| english | 1 | 0 | 0 | 0 | 1 | 0 | 0 | N/A |
| image_upload | 2 | 0 | 0 | 0 | 2 | 0 | 0 | N/A |
| no_results | 1 | 0 | 0 | 0 | 1 | 0 | 0 | N/A |
| similarity | 2 | 0 | 0 | 0 | 2 | 0 | 0 | N/A |
| time_filter | 2 | 0 | 0 | 0 | 2 | 0 | 0 | N/A |
| type_color | 3 | 0 | 0 | 0 | 3 | 0 | 0 | N/A |
| vehicle_type | 3 | 0 | 0 | 0 | 3 | 0 | 0 | N/A |
| vietnamese_unaccented | 1 | 0 | 0 | 0 | 1 | 0 | 0 | N/A |

### Chỉ số baseline

| Chỉ số | Giá trị |
|---|---:|
| pass_rate | N/A |
| quality_included | 0 |
| quality_excluded | 10 |
| ranking_included | 0 |
| ranking_excluded | 10 |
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

### Chỉ số extended

| Chỉ số | Giá trị |
|---|---:|
| pass_rate | N/A |
| quality_included | 0 |
| quality_excluded | 10 |
| ranking_included | 0 |
| ranking_excluded | 10 |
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

## So sánh các lần chạy

Chỉ so sánh batch có cùng suite SHA-256, cùng danh sách test và cùng tập test đủ điều kiện chấm. Batch dở dang không so sánh ngang với batch đầy đủ.

| Batch | Suite | Test đã lưu | Test được chấm | Pass Rate | F1 | Response Avg ms |
|---|---|---|---:|---:|---:|
| N/A | N/A | N/A | N/A | N/A | N/A | N/A |

### Chênh lệch trên cùng tập đủ điều kiện

| Batch trước → sau | Δ Pass Rate | Δ F1 | Δ Response Avg ms |
|---|---:|---:|---:|
| N/A — chưa có hai batch tương thích đầy đủ | N/A | N/A | N/A |

## Lỗi và minh chứng

N/A — chưa chạy.

## Checklist nghiệm thu

- [x] 20 test, chia 10 Baseline / 10 mở rộng; đủ phân bố 10 nhóm.
- [x] Cả 6 video gốc có manifest SHA-256 và ảnh trích thực tế.
- [x] Đáp án độc lập; ảnh tải lên và tiêu chí tương tự xác định trước.
- [x] Script API thực, lịch sử riêng, kiểm tra phạm vi và thiếu dữ liệu.
- [ ] Xác minh đầy đủ danh sách đối tượng và trường hợp không có kết quả.
- [ ] Ánh xạ nguồn/run đúng video và kiểm tra SHA-256 của media API.
- [ ] Đủ dữ liệu đã phân tích, môi trường độc lập và AI/vector/store sẵn sàng.
- [ ] Chạy Eval và đối chiếu thumbnail (ngoài phạm vi chuẩn bị hiện tại).
