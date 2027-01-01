# Điều tra bus và thử ngưỡng confidence

Ngày 31/12/2026. Phân tích lại prediction đã lưu, không chạy inference mới,
không sửa nhãn và chưa đổi ngưỡng deployment. Đây là phân tích thăm dò trên chính
tập đã xem kết quả, không phải chọn ngưỡng tối ưu bằng tập kiểm thử độc lập.

## Có chấp nhận thêm 34 lượt confidence thấp được không?

Có thể ghi nhận 34 lượt này là có prediction bus khớp GT ở ngưỡng thấp.
Không cộng riêng chúng vào TP của phép đo confidence 0,25 trong khi bỏ qua các
prediction confidence thấp khác. Muốn đổi ngưỡng phải áp dụng cho mọi box bus.

34 lượt có confidence từ 0,0017126 đến 0,2377373. Thử các ngưỡng trên toàn bộ
prediction bus của 1.101 ảnh cho kết quả:

| Confidence | TP bus / 95 GT | FP theo bộ chấm | Precision | Recall |
|---|---:|---:|---:|---:|
| 0,25 | 34 | 118 | 22,37% | 35,79% |
| 0,20 | 42 | 144 | 22,58% | 44,21% |
| 0,15 | 50 | 207 | 19,46% | 52,63% |
| 0,10 | 51 | 279 | 15,45% | 53,68% |
| 0,05 | 52 | 472 | 9,92% | 54,74% |
| 0,01 | 66 | 1.695 | 3,75% | 69,47% |
| 0,001 | 83 | 6.798 | 1,21% | 87,37% |

Ngưỡng 0,001 giữ được cả 34 lượt và thêm 15 lượt trong nhóm 27 còn lại, nhưng
làm số box bus không khớp tăng mạnh. Không khuyến nghị chấp nhận toàn bộ theo cách
này để vận hành. FP vẫn chịu hạn chế nhãn/vùng bỏ qua đã ghi trong báo cáo chính;
không khẳng định mọi box FP là nhận nhầm thật.

Ngưỡng vận hành không đổi làm AP50 thay đổi ở đây: AP50 vẫn được tính từ cùng
toàn bộ prediction confidence ≥0,001; chỉ Precision/Recall tại điểm vận hành đổi.

## Điều tra 27 lượt còn lại

Đối chiếu từng frame với GT bus ID 46 trong MVI_20011:

- 12 lượt có box loại car đạt IoU ≥0,5 và confidence ≥0,25, nhưng không có bus
  hợp lệ ở ngưỡng này.
- 12 lượt có box lớp ngoài phạm vi đạt điều kiện tương tự. Không đưa lớp ngoài
  phạm vi trở lại kết quả dataset; đây chỉ là chẩn đoán đầu ra gốc.
- 3 lượt frame **596, 598, 627** không có bus đạt IoU ≥0,5 trong prediction đã lưu.
  Tuy nhiên vẫn có box loại khác khớp GT, confidence tương ứng khoảng
  **0,224; 0,210; 0,210**. Đây là nhầm loại kèm confidence thấp, không phải mất
  hoàn toàn khả năng định vị xe.

Trong 27 lượt, 15 vẫn có prediction bus đạt IoU ≥0,5 nếu chấp nhận confidence rất
thấp; 12 không có bus khớp trong dữ liệu xuất từ ngưỡng 0,001. Vì vậy “34 lượt thấp”
và “27 lượt còn lại” là các nhóm theo quy tắc ưu tiên tại ngưỡng 0,25, không phải
hai cơ chế lỗi hoàn toàn tách biệt.

## Quan sát ảnh và giới hạn giải thích nguyên nhân

GT bus của 27 frame có kích thước khoảng **46–56 × 56–77 pixel** trên ảnh 960×540.
Ảnh crop cho thấy chủ yếu mặt trước xe, chi tiết khá ít; box GT bám vị trí xe.
Khi resize về imgsz 640, bus chỉ còn rộng khoảng 31–37 pixel.

Các quan sát phù hợp với hiện tượng model chưa phân biệt ổn định bus với các loại
xe khác ở góc nhìn này. Đây là giả thuyết dựa trên ảnh và điểm số, chưa phải chứng
minh nhân quả; chưa thử thay độ phân giải hoặc fine-tune nên không khẳng định nguyên
nhân duy nhất là kích thước ảnh hay hứa một thay đổi sẽ khắc phục hết.

## Tệp kiểm chứng

- [Ảnh crop dễ đọc](../data/detector-eval-20261231/car-bus/bus-investigation/bus_examples_clean.jpg)
- [Chi tiết cả 27 lượt](../data/detector-eval-20261231/car-bus/bus-investigation/remaining_27.csv)
- [Chi tiết cả 95 lượt GT](../data/detector-eval-20261231/car-bus/bus-investigation/all_95_frames.csv)
- [Bảng ngưỡng](../data/detector-eval-20261231/car-bus/bus-investigation/thresholds.csv)
- [JSON kết quả](../data/detector-eval-20261231/car-bus/bus-investigation/diagnosis.json)

Giữ baseline 0,25 để đối chiếu. Có thể dùng 0,20 làm một cấu hình thử tiếp theo,
nhưng cần chọn bằng dữ liệu phát triển và xác nhận trên các bus/chuỗi độc lập;
một chiếc bus qua nhiều frame chưa đủ để chốt cấu hình cho cả hệ thống.
