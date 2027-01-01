# Nhận diện màu trắng, bạc, xám và màu áo

**Đề xuất chỉ dùng phần cải tiến áo trong bản thử ngoại tuyến.** Cách mới kết hợp vùng áo trước đây với vùng thân trên xác định từ vai và hông. Trên 54 nhãn màu áo, số đúng tăng từ 30 lên 31. Bộ phân loại màu xe trước đây được giữ nguyên vì cả hai thử nghiệm đều làm giảm số xe bạc nhận đúng từ 2 xuống 1 trong 7 xe.

## Kết quả của bản đề xuất

| Thuộc tính | Đúng / hợp lệ | Tỷ lệ đúng | Có dự đoán |
|---|---:|---:|---:|
| Màu áo | 31/54 | 57,41% | 48/54 |
| Màu xe toàn tập | 71/107 | 66,36% | 98/107 |
| Màu xe khi chấp nhận trắng và bạc thay nhau | 77/107 | 71,96% | 98/107 |
| Xe trắng | 20/29 | 68,97% | 27/29 |
| Xe bạc | 2/7 | 28,57% | 7/7 |
| Xe xám | 0/3 | 0% | 2/3 |

Giữ nguyên 467 mẫu huấn luyện và 109 mẫu kiểm thử từ các video tách biệt. Có 100 mẫu ghép được quỹ đạo và 107 nhãn màu xe hợp lệ. Tính nhãn hợp lệ thiếu dự đoán là sai. Màu áo chấm theo từng người. Số đúng tại camera 1 giữ ở 21/32 và camera 2 đạt 10/22.

Đây là kết quả kiểm tra lại trên các video đã dùng nhiều lần. Mỗi thử nghiệm chọn cấu hình bằng kiểm tra chéo theo video trong tập huấn luyện. Sau khi xem điểm kiểm thử của cả hai thử nghiệm, nhóm thay đổi được giữ lại chỉ gồm màu áo. Cần kiểm tra trên video mới để biết mức tăng một trường hợp có lặp lại hay không. Dịch vụ đang chạy chưa thay đổi.

## Cách thử và lỗi còn lại

Đối với màu xe, bộ phân loại thử nghiệm đo độ sáng vùng sơn ít cạnh so với cảnh, tỷ lệ vùng sáng, mức phản sáng và độ biến thiên giữa các ảnh. Bộ này chỉ xử lý tiếp khi dự đoán gốc thuộc đen, xám, bạc hoặc trắng. Với ô tô có 144 mẫu thuộc bốn màu để huấn luyện. Với xe máy, kiểm tra chéo giữ cách xử lý cũ. Thử nghiệm đầu thay trực tiếp dự đoán màu trung tính và đạt 70/107. Thử nghiệm thứ hai giảm ảnh hưởng của bộ mới khi điểm giữa hai màu dẫn đầu sát nhau và đạt 71/107. Riêng nhóm trắng, bạc, xám của thử nghiệm thứ hai đúng 21/39, trong khi bản đề xuất giữ được 22/39.

Trong bản đề xuất, 3 xe trắng bị đoán bạc và 3 xe bạc bị đoán trắng. Hai xe bạc còn lại bị đoán đen và đỏ. Ba xe xám lần lượt bị đoán nâu, đen và không ghép được quỹ đạo. Trường hợp không ghép cần xử lý ở bước ghép quỹ đạo. Cần bổ sung mẫu xám và bạc ở nhiều điều kiện sáng để kiểm tra thêm.

Đối với áo, dùng lại 1.419 quan sát tư thế và xử lý thêm 1.054 quan sát bằng YOLOv8n-pose. Chọn phần thân giữa vai và hông nằm trong vùng người, loại phần chồng lấn với người khác. Khi thiếu điểm vai, dùng vị trí tương đối trong vùng người. Bộ mới học từ 290 vùng áo có nhãn và được kết hợp với bộ cũ. Năm dự đoán thay đổi, gồm hai trường hợp sửa đúng (áo xám và xanh lá), một trường hợp từ đúng thành sai (áo trắng) và hai trường hợp vẫn sai (áo cam và bạc). Tập học của bộ màu áo mới không có nhãn áo bạc.

## Tệp kết quả

Mở [bảng kết quả đề xuất](shirt-only/metrics.csv) và [bảng đối chiếu 93 nhãn](shirt-only/focus.csv). Trong bảng đối chiếu, cột actual chứa nhãn đã duyệt, previous là dự đoán cũ, experiment là kết quả thử kết hợp cả hai bộ và prediction là bản đề xuất. [Xác minh bản đề xuất](shirt-only/verification.json) ghi các bước kiểm tra. Các tệp ở thư mục gốc thuộc thử nghiệm đầu. Thư mục fusion lưu thử nghiệm thứ hai.

## Chạy lại

Chạy từ thư mục gốc dự án. Cần ảnh và các tệp trung gian của những lượt trước, đặc biệt là segmented-colors-467-test109, cùng trọng số tư thế trong backend/data. Dùng thư mục đầu ra chưa tồn tại.

```powershell
$out = "performance_logs/neutral-shirt-467-test109-repeat"
.\tools\annotation\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/extend_shirt_pose.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/neutral_regions.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/fit_neutral_shirt.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/blend_neutral_shirt.py $out
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/check_neutral_shirt.py $out
```
