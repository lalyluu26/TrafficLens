# Quy ước gán nhãn UA-DETRAC

## Một phương tiện, một mẫu

- Dùng cùng lô trên hai máy. Mỗi người chọn đúng tên của mình, điền hoặc chỉnh nhãn theo ảnh, không xem CSV của người kia trước khi duyệt xong.
- Xem ảnh gốc, các ảnh cận cảnh và những frame lân cận. Nhãn mô tả cùng một xe ở frame được ghi ngay dưới tên video. Timestamp là số giây từ đầu video, frame đầu có số 1 và thời gian 0.
- Nếu sai khung, về frame gốc rồi vẽ lại sát phần xe nhìn thấy. Tọa độ theo pixel ảnh gốc, từ trái trên đến phải dưới, không tính biên phải và dưới. Không bao gồm bóng, phản chiếu, người đi bộ bên cạnh hay phần xe ngoài ảnh. Khung xe máy bám theo thân và bánh xe. Dùng ảnh toàn cảnh để xem người lái.
- Nếu sai đối tượng, xe trùng, khung chỉ chứa phông nền hoặc không thể phân biệt đối tượng nào được theo dõi, chọn **Loại mẫu**. Nếu chỉ sai loại xe, sửa loại. Nếu hai track cùng xe, giữ mẫu rõ hơn, nếu tương đương thì giữ mẫu xuất hiện trước. Bấm **Xem lại** nếu cần kiểm tra kỹ trước khi quyết định.
- Giá trị trống thể hiện thuộc tính không áp dụng hoặc được bỏ qua. **Không xác định** nghĩa là áp dụng nhưng thiếu bằng chứng. Hai dạng này đều không tham gia điểm đồng thuận của thuộc tính tương ứng. **Khác** là nhìn rõ và nằm ngoài danh sách.

## Thuộc tính

| Trường | Quy tắc |
|---|---|
| Loại phương tiện | Ô tô gồm sedan, taxi, SUV, MPV và van chở người. Xe có thùng tải hoặc cabin tách biệt là xe tải. Xe buýt gồm xe khách. Xe tay ga, xe mô tô và xe điện dạng tay ga là xe máy. Xe có bàn đạp và khung xe đạp là xe đạp. Khi không đủ bằng chứng, chọn Không xác định. |
| Màu xe | Chọn màu sơn chiếm phần lớn thân xe. Bỏ qua kính, lốp, đèn, biển số, nền đường và ánh phản chiếu. Với taxi hai màu, chọn màu chiếm nhiều diện tích nhất. Nếu ngang nhau và không có màu chủ đạo, chọn Khác. |
| Hướng đi | So sánh tâm xe theo thời gian tăng dần, không dựa vào đầu xe hay thứ tự các crop. So sánh dịch chuyển ngang chia chiều rộng ảnh với dịch chuyển dọc chia chiều cao. Chọn trục lớn hơn, ưu tiên ngang nếu bằng nhau. Đi gần camera thường là xuống. Chỉ chọn đứng yên khi thấy xe bất động rõ ràng qua nhiều frame. |
| Màu áo | Xe máy, xe đạp và loại Khác khi áp dụng. Chọn lớp áo ngoài, kể cả áo mưa, riêng cho từng người. Bỏ qua màu ba lô. |
| Màu mũ | Xe máy, xe đạp và loại Khác khi áp dụng. Chọn màu vỏ mũ riêng cho từng người. Nhìn rõ không có mũ bảo hiểm thì chọn Không đội mũ. Đầu bị che hoặc quá nhòe thì chọn Không xác định. |
| Số người | Xe máy, xe đạp và loại Khác khi áp dụng. Đếm cả người điều khiển, trẻ em và hành khách. Chỉ đếm khi tách được các cơ thể, bỏ qua người đi sát xe. Giao diện hỗ trợ 1–6. Nếu chưa rõ, chọn Không xác định; bỏ trống nếu không áp dụng. |

Dùng chung 12 giá trị màu gồm đen, trắng, xám, bạc, đỏ, xanh dương, xanh lá, vàng, nâu, cam, khác và không xác định. Xám là màu trung tính tối hoặc lì, bạc là xám sáng có ánh kim. Khi bóng tối hoặc đèn đường làm sai màu, so sánh nhiều ảnh, tránh suy đoán.

Xe máy, xe đạp và loại Khác đều cho phép nhập số người, màu áo và mũ theo từng người.
Với loại Khác, chỉ điền khi áp dụng; có thể bỏ trống các thuộc tính người nếu không áp dụng.
Người 1 là người điều khiển. Người 2, 3… là người ngồi sau theo thứ tự từ trước
ra sau. Nếu có trẻ ngồi phía trước người lái, xếp trẻ trước các hành khách phía sau.
Chọn số người trước, rồi điền màu áo và mũ riêng cho mỗi người.
Chọn **Không đội mũ** khi nhìn rõ người đó không có mũ bảo hiểm.
Nếu đầu bị che hoặc quá mờ, chọn **Không xác định**.
Khi giảm số người, các thuộc tính của người vượt quá số đã chọn được xóa.
Nhãn màu áo và mũ cũ tiếp tục được dùng cho người 1. Các người còn lại để trống
đến khi được xem và bổ sung.

## Duyệt và phân xử

1. Quan sát ảnh rồi điền hoặc chỉnh các thuộc tính. Ứng dụng tự lưu khi thay đổi. Bấm **Hoàn thành** để xác nhận mẫu, **→** để sang mẫu sau, **←** để quay lại hoặc **S** để đánh dấu xem lại sau. Để gỡ dấu, mở danh sách **Cần xem lại** trên trang tổng quan rồi chọn **Bỏ xem lại** hoặc nhấn **S**. Ứng dụng giữ nhãn và tính mẫu đủ thông tin vào tiến độ đã xử lý.
2. Kết thúc khi số chưa xử lý và cần xem lại đều bằng 0. Mỗi người xuất CSV của mình.
3. Người tổng hợp nhập đủ hai CSV của cùng lô. Mở đối chiếu, kiểm tra thuộc tính màu vàng và chọn giá trị A, B hoặc giá trị mới. Có thể vẽ khung cuối. Ghi căn cứ cụ thể, ví dụ “Frame 258 và 263 cho thấy áo mưa xanh, phần đỏ là ba lô”.
4. Sau quyết định phân xử đầu tiên, hai bản gốc bị khóa. Có thể sửa quyết định ở bộ lọc **Mọi bất đồng**. Chỉ dùng bản xuất sau khi số chờ phân xử về 0 làm kết quả hoàn chỉnh.
