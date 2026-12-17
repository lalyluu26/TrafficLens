# Nguồn video và minh chứng

Nguồn mô tả: [Nguon_video.md](../../../src/video_mock/TrafficVideos/Nguon_video.md) trong repository. Cả 6 clip thuộc bộ Tri1/traffic-videos, đoạn trích [120,140)s của bản ghi gốc. Không tải lại hoặc thay đổi video gốc. SHA-256 bên dưới được tính từ tệp thực tế, không lấy từ kết quả AI.

Các MP4 ở đây là **hardlink NTFS** tới tệp gốc trên cùng ổ đĩa: không nhân đôi dung lượng, không sao chép video vào từng test. Chỉ đọc: ghi vào hardlink cũng thay đổi video gốc. Các thao tác chuẩn bị chỉ đọc video và ghi ảnh/JSON riêng. Khi chuyển máy, có thể dùng đường dẫn `original` trong manifest hoặc tạo lại liên kết.

| Video | Camera | Tập | SHA-256 | Tệp gốc |
|---|---|---|---|---|
| [camera1_offline_1.mp4](camera1_offline_1.mp4) | CAM-01 | baseline | `9a167f23d4cba71885ddf024727fa12acea8cfb1f1f5c8f7bff383a076f49303` | [gốc](../../../src/video_mock/TrafficVideos/camera1/offline/camera1_offline_1.mp4) |
| [camera1_offline_2.mp4](camera1_offline_2.mp4) | CAM-01 | extended | `fbcb43971cdfa9fefdbb217f91fca8a94ec35f287db08f5c286e29c03b974a82` | [gốc](../../../src/video_mock/TrafficVideos/camera1/offline/camera1_offline_2.mp4) |
| [camera2_offline_1.mp4](camera2_offline_1.mp4) | CAM-02 | baseline | `b02b453cbee35b6000d55bf41f811345ca476fd258381fde58be3a282359b46a` | [gốc](../../../src/video_mock/TrafficVideos/camera2/offline/camera2_offline_1.mp4) |
| [camera2_offline_2.mp4](camera2_offline_2.mp4) | CAM-02 | extended | `065b32228a793345853b45b080219d3da3e3219fcbfe696fad5a5c3ae5bfab29` | [gốc](../../../src/video_mock/TrafficVideos/camera2/offline/camera2_offline_2.mp4) |
| [camera3_offline_1.mp4](camera3_offline_1.mp4) | CAM-03 | baseline | `83c52775e5bdee86726dba4efeb521f963cfaae4cce85253d9a85caf7fa0d25a` | [gốc](../../../src/video_mock/TrafficVideos/camera3/offline/camera3_offline_1.mp4) |
| [camera3_offline_2.mp4](camera3_offline_2.mp4) | CAM-03 | extended | `c7945414c2b9243fe0d288b43ac82a85c56b568fa7b044ec9ca39034d1e1abd0` | [gốc](../../../src/video_mock/TrafficVideos/camera3/offline/camera3_offline_2.mp4) |

Tất cả clip thực tế: **1280×720, 30 FPS, 600 frame, 20 giây**. Đã giải mã đủ 600/600 frame mỗi clip để trích ảnh. [Manifest](manifest.json) lưu FPS, số frame, số frame đã giải mã, thời lượng, đường dẫn gốc và frame_index của từng ảnh.

## Nhật ký quan sát

Đã xem contact sheet từng giây 0–19 của cả 6 video và mở thêm ảnh nguyên kích thước để nhận dạng/crop. Giải mã đủ frame chứng minh tệp đọc được; không đồng nghĩa đã gán nhãn mọi frame. Không dùng kết quả tra cứu hoặc ID AI làm đáp án.

| Video | Contact sheet | Ghi nhận chính |
|---|---|---|
| camera1_offline_1 | [xem](evidence/camera1_offline_1/contact_sheet.jpg) | Giao lộ đông xe máy; sedan trắng, MPV đen và ô tô khác; có xe buýt đỗ bên phải. Danh sách xe chưa đầy đủ. |
| camera1_offline_2 | [xem](evidence/camera1_offline_2/contact_sheet.jpg) | Minibus bạc, xe điện tham quan, SUV trắng, ô tô bạc và nhiều xe máy. Một số màu/loại cần phân biệt. |
| camera2_offline_1 | [xem](evidence/camera2_offline_1/contact_sheet.jpg) | MPV đen, hai xe con đỏ đi cạnh nhau, nhiều xe máy và xe khác. Cần rà thêm xe đỗ/xe xa. |
| camera2_offline_2 | [xem](evidence/camera2_offline_2/contact_sheet.jpg) | Một xe buýt xanh từ trái lên đường phía trên phải, còn trong hàng xe xa cuối clip. Có xe trắng, xe tải và xe máy khác. |
| camera3_offline_1 | [xem](evidence/camera3_offline_1/contact_sheet.jpg) | Thân cây/biển xanh che khuất; SUV bạc, nhiều xe máy, ô tô đen và xe xanh ngọc xuất hiện về sau. |
| camera3_offline_2 | [xem](evidence/camera3_offline_2/contact_sheet.jpg) | SUV đen, MPV xanh ngọc, sedan đen ở nửa sau, nhiều xe đỗ. Chưa xác minh vắng mặt xe tải hồng trên toàn clip. |

Mốc ảnh là giây từ đầu clip cục bộ, không phải từ đầu bản ghi gốc. Bbox/crop là pixel xyxy trên ảnh 1280×720. Thời gian sự kiện API lấy từ `run.startAt` thực tế; không suy ra từ ngày trích ảnh. Ảnh trích trực tiếp, chỉ crop vùng xe cho hai ảnh truy vấn; không dùng AI sinh/chỉnh sửa ảnh.

Ground Truth hoàn chỉnh: test_11 và test_14. Các test khác cần xác minh thủ công theo checklist từng `ground_truth.json`, đặc biệt danh sách đầy đủ và trường hợp không có kết quả.
