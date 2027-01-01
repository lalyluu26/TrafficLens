# Tìm ảnh và nhận diện màu

Xem [thuộc tính người trên xe và đánh giá độc lập](../scripts/attribute_eval/README.md) để chạy lại video Offline cũ, so sánh CLIP, HSV, GrabCut và chấm tìm kiếm E1–E4.

## Luồng tìm ảnh

Ảnh tải lên được nhận diện đối tượng chính và cắt theo khung. Loại đối tượng là bộ lọc cứng; màu là tín hiệu hỗ trợ. Ảnh chưa rõ loại hoặc nhiều đối tượng lớn ngang nhau vẫn yêu cầu chọn lại. Màu chưa rõ không chặn tìm kiếm.

PostgreSQL lọc lượt đã xử lý, loại xe, camera và ngày/giờ trước khi lấy Top-K vector. Thuộc tính SQL là nguồn chính, tránh payload vector cũ làm lọt sai loại hoặc bỏ mất ứng viên đúng loại. Lấy ít nhất 100 ứng viên (hoặc `TL_SEARCH_LIMIT` nếu lớn hơn) rồi xếp hạng lại trước khi giới hạn kết quả.

- Màu khớp/lệch chỉ tăng/giảm điểm nhẹ khi cả hai phía có màu đủ tin cậy. Không có màu thì không cộng/trừ.
- Ảnh có đủ chi tiết được kiểm tra bằng SIFT và RANSAC. Chỉ cộng bằng chứng khi các điểm tương ứng có hình học nhất quán. Ảnh ít chi tiết hoặc khác góc chụp có thể không cung cấp bằng chứng; không bị phạt vì thiếu điểm.
- Với `dualbranch`, so từng ảnh cắt thay vì chỉ vector trung bình của track. Có `moto_encoder.pt`/`car_encoder.pt` thì dùng thêm Re-ID, chỉ so vector cùng ID checkpoint. Track cũ/chưa có vector tương thích giữ điểm nền; không so chéo checkpoint.
- Gộp kết quả ảnh theo định danh trong cùng camera/video và cửa sổ 24 giây. Hai xe chỉ cùng loại/màu/thời điểm vẫn là hai kết quả. Định danh liên camera hiện vẫn phụ thuộc chất lượng bộ liên kết.

Mọi đọc ảnh và tính đặc trưng bổ sung chạy trong bước chuẩn bị, ngoài khóa trạng thái chung. Ảnh truy vấn và vector không được ghi vào lịch sử hay trạng thái trả về giao diện. Bộ lọc thay đổi khi đang chuẩn bị sẽ yêu cầu tìm lại.

## Màu

Ảnh xe đi qua GrabCut ở kích thước làm việc tối đa 192 pixel/cạnh để ước lượng tiền cảnh. Khung người lái phát hiện được dùng làm vùng loại trừ. Giữ toàn bộ hình dáng tiền cảnh thay vì cắt cố định vùng giữa. Vùng nền được thay bằng màu trung tính trước khi phân loại màu CLIP; vector ngoại hình vẫn lấy từ ảnh cắt gốc.

**GrabCut không phải mô hình phân vùng vỏ xe.** Nó có thể giữ yên/bánh xe, bỏ nhầm chi tiết hoặc không loại được người không phát hiện. Nếu tách vùng thất bại thì dùng ảnh cắt gốc; ảnh quá nhỏ/bị che gần hết để màu chưa rõ. Chưa có trọng số phân vùng thân xe chuyên biệt trong repo.

Giữ ngưỡng màu mặc định 0,4. Bầu màu dùng tối đa 5 khung có chất lượng cao nhất của lớp đối tượng thắng phiếu, trọng số là chất lượng × độ tin cậy màu. Đồng thuận dưới 0,6 để màu chưa rõ. Độ tin cậy cuối giữ cả độ tin cậy mô hình, không biến đồng thuận thành 100% chắc chắn.

`tracks.color_evidence` lưu hai màu đứng đầu, vùng đo, độ phủ, lý do từ chối, số mẫu và mức đồng thuận. Cột JSON nullable tự được thêm khi API/worker khởi động. Trang chi tiết giải thích màu chưa rõ; dữ liệu cũ chưa có bằng chứng vẫn hiển thị được.

## Cấu hình và giới hạn

| Biến | Mặc định | Công dụng |
|---|---|---|
| `TL_FOREGROUND_COLOR` | true | Bật ước lượng tiền cảnh để phân loại màu |
| `TL_COLOR_MIN_CONF` | 0.4 | Ngưỡng màu của core; khi dùng aifix, `TL_AIFIX_COLOR_MIN_CONF` thay giá trị này |
| `TL_IMAGE_CANDIDATE_LIMIT` | 100 | Số ứng viên tối thiểu trước xếp hạng lại |
| `TL_IMAGE_COLOR_WEIGHT` | 0.03 | Mức điều chỉnh điểm theo màu |
| `TL_IMAGE_DETAIL_WEIGHT` | 0.15 | Mức ảnh hưởng của chi tiết được xác minh |
| `TL_IMAGE_REID_WEIGHT` | 0.7 | Trọng số Re-ID có checkpoint tương thích |
| `TL_IMAGE_MIN_SCORE` | bỏ trống | Ngưỡng kết quả ảnh; chỉ đặt sau khi đo trên nhãn thật |

Các trọng số là giá trị khởi đầu có thể cấu hình, **chưa được hiệu chỉnh trên hai ảnh ví dụ**. Không hứa điểm cao chứng minh cùng một xe. Chưa có checkpoint Re-ID thì dùng CLIP và kiểm tra chi tiết; không tự tải/huấn luyện mô hình mới. Tách tiền cảnh thêm một lượt mã hóa màu, nên worker có thể chậm hơn.

Khởi động lại API/AI để nạp code. Tìm ảnh mới dùng luồng mới ngay; màu và vector của video cũ chỉ thay đổi khi **Xử lý lại** lượt tương ứng. Không tự động xóa hay xử lý lại dữ liệu đã lưu.

## Đánh giá bằng ảnh có đáp án

`scripts/eval/eval_image_appearance.py` nhận JSON gồm các ca có `id`, `image` (đường dẫn tương đối với JSON) hoặc `reference_id`, `relevant_ids` và `expected_color`. Có thể thêm `camera`, `date`, `start`, `end`, `group`. Nên có cùng xe ở nhiều góc chụp, xe khác nhưng cùng màu, người lái khác màu áo, xe chưa rõ màu và ảnh quá nhỏ. Hai ảnh ví dụ cần ảnh gốc và ID track đúng do người duyệt.

Từ `backend/`, đặt môi trường trỏ tới cùng database/kho ảnh/AI/Qdrant của stack rồi chạy:

```powershell
.venv/Scripts/python scripts/eval/eval_image_appearance.py --cases cases.json --dual --output report.json
```

Công cụ không thay trạng thái tìm kiếm/lịch sử trên giao diện. Báo cáo có Hit@1, Hit@5, mAP, độ phủ màu, độ chính xác trên phần có nhãn màu và thời gian. Dùng cùng tập ca và index để so trước/sau; tách tập hiệu chỉnh ngưỡng và tập kiểm tra. Các số màu trong README aifix thuộc phiên bản cũ, không phải kết quả đo của luồng tiền cảnh mới.
