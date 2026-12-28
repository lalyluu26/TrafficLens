export interface GuideGroup {
  id: string;
  title: string;
  route: string;
  purpose: string;
  rows: string[][];
}
export const guideGroups: GuideGroup[] = [
  {
    id: "overview",
    title: "Tổng quan",
    route: "/overview",
    purpose:
      "Điểm bắt đầu: nắm dữ liệu hiện có và chuyển nhanh đến công việc cần làm.",
    rows: [
      [
        "Thêm video nguồn",
        "Hộp thoại Tải video lên",
        "Chuyển sang Kho video nguồn và mở form chọn nhiều MP4.",
      ],
      [
        "Tra cứu video / Thử tìm kiếm",
        "Trang Tra cứu thông minh",
        "Mở trang tìm kiếm; Thử tìm kiếm tìm theo mô tả vừa nhập, để trống thì dùng câu gợi ý.",
      ],
      [
        "Xem tất cả camera",
        "Quản lý camera · Camera giả lập",
        "Xem danh sách toàn bộ nguồn mô phỏng.",
      ],
      [
        "Xem camera",
        "Trang Chi tiết camera",
        "Mở đúng camera của thẻ vừa chọn.",
      ],
      [
        "Tra cứu",
        "Trang Tra cứu thông minh",
        "Điền sẵn camera; người dùng nhập hoặc chỉnh mô tả rồi bấm Tìm kiếm.",
      ],
      [
        "Dùng lại / Xem lịch sử",
        "Trang Tra cứu / Ngăn lịch sử",
        "Dùng lại điền yêu cầu cũ; Xem lịch sử mở ngăn bên phải.",
      ],
    ],
  },
  {
    id: "sources",
    title: "Kho video nguồn",
    route: "/manage/videos",
    purpose:
      "Nơi chứa file gốc trước khi đưa vào camera. Upload chưa đồng nghĩa AI đã xử lý.",
    rows: [
      [
        "Kho video nguồn / Camera giả lập",
        "Hai tab trong Quản lý camera",
        "Chuyển giữa file gốc và các nguồn đang phát.",
      ],
      [
        "Tải video lên",
        "Hộp thoại Tải video lên",
        "Chọn một hoặc nhiều MP4; xem danh sách file trước khi thêm.",
      ],
      [
        "Chọn file / Chọn video",
        "Cửa sổ chọn file của máy",
        "Chỉ nhận video hợp lệ; file lỗi cần chọn lại.",
      ],
      [
        "Bỏ file",
        "Giữ nguyên hộp thoại upload",
        "Bỏ file khỏi lựa chọn trước khi xác nhận, không xóa file trong máy.",
      ],
      [
        "Thêm vào kho",
        "Quay về Kho video nguồn",
        "Kiểm tra khả năng đọc video rồi thêm metadata và tham chiếu nguồn. Trong prototype, file chỉ có trong phiên trình duyệt.",
      ],
      [
        "Xem trước",
        "Hộp thoại trình phát video nguồn",
        "Có thể xem toàn bộ file gốc. Xem trước không phát dữ liệu vào pipeline.",
      ],
      [
        "Xử lý Offline / Thêm vào hàng chờ Streaming",
        "Hộp thoại chọn camera",
        "Mỗi video chỉ gán cho một camera và một chế độ, kể cả khi đã hoàn tất. Offline chờ đến khi Streaming kết thúc; Streaming thêm vào hàng chờ, không tự bật camera.",
      ],
      [
        "Thêm vào danh sách chờ",
        "Giữ trang hiện tại, đóng hộp thoại",
        "Thêm tham chiếu video vào cuối hàng chờ. Không sao chép file gốc.",
      ],
      [
        "Xóa video",
        "Hộp thoại xác nhận",
        "Khóa nếu video còn trong danh sách phát hoặc có dữ liệu đã được lập chỉ mục.",
      ],
      [
        "Chọn lại file / Khôi phục nguồn",
        "Hộp thoại khôi phục nguồn cục bộ",
        "Riêng prototype: chọn lại đúng tên và dung lượng sau tải lại trang. Giữ nguyên tham chiếu camera.",
      ],
      [
        "Tìm video theo tên",
        "Giữ trang Kho video nguồn",
        "Lọc bảng video theo tên file; khác tìm nội dung bằng AI.",
      ],
    ],
  },
  {
    id: "cameras",
    title: "Camera giả lập và danh sách phát",
    route: "/manage/cameras",
    purpose:
      "Một camera là một nguồn logic. Mỗi thời điểm phát một video; nhiều camera có thể chạy đồng thời.",
    rows: [
      [
        "Tạo camera",
        "Hộp thoại Tạo camera",
        "Nhập tên bắt buộc và vị trí mô phỏng tùy chọn; mã camera được tạo tự động.",
      ],
      [
        "Tạo camera trong form",
        "Trang Chi tiết camera mới",
        "Tạo camera rỗng. Thêm video vào danh sách ở bước tiếp theo.",
      ],
      [
        "Xem camera",
        "Trang Chi tiết camera",
        "Hiện preview, vị trí phát, tiến độ xử lý và danh sách video.",
      ],
      [
        "Sửa thông tin",
        "Hộp thoại sửa camera",
        "Sửa tên và vị trí; giữ nguyên mã và các dữ liệu đang tham chiếu.",
      ],
      [
        "Lưu thay đổi",
        "Quay về trang camera",
        "Kiểm tra trường bắt buộc và lưu thông tin.",
      ],
      [
        "Thêm video",
        "Hộp thoại chọn từ kho nguồn",
        "Chọn nhiều video chưa được gán. Nguồn đã thuộc bất kỳ camera hoặc chế độ nào đều không thể chọn lại.",
      ],
      [
        "Bắt đầu",
        "Giữ trang camera, đổi trạng thái",
        "Phát video đầu trong hàng chờ. Nút khóa khi hàng chờ rỗng hoặc nguồn không đọc được.",
      ],
      [
        "Tạm dừng",
        "Giữ trang camera",
        "Giữ vị trí phát. Những frame đã gửi vẫn có thể được xử lý nốt.",
      ],
      ["Tiếp tục", "Giữ trang camera", "Phát tiếp đúng vị trí đã tạm dừng."],
      ["Gỡ video", "Giữ trang camera", "Dừng tác vụ và xóa kết quả phân tích, ảnh minh chứng cùng tham chiếu đã lưu. Giữ video nguồn; gán lại được sau khi dọn dữ liệu xong."],
      [
        "Kéo thả video",
        "Giữ danh sách phát",
        "Kéo video đến vị trí mới trong hàng chờ. Có thể chọn tay nắm ở cột Thứ tự và dùng phím mũi tên lên/xuống.",
      ],
      [
        "Bỏ khỏi danh sách",
        "Hộp thoại xác nhận",
        "Chỉ bỏ video chờ khỏi camera; không xóa nguồn trong kho.",
      ],
      [
        "Reset và phát lại",
        "Hộp thoại xác nhận",
        "Chỉ Reset lượt Streaming đã hoàn tất, không có tham chiếu đã lưu. Xóa dữ liệu lượt chọn, giữ Offline và nguồn, đưa về cuối hàng chờ.",
      ],
      [
        "Xử lý lại (Offline)",
        "Hộp thoại xác nhận",
        "Chỉ cho lượt Offline, kể cả lượt đang kẹt ở Đang xử lý; khóa khi có tham chiếu đã lưu. Xóa chỉ mục cũ của lượt, giữ vị trí trong lịch sử, AI xử lý lại video từ đầu.",
      ],
      [
        "Tra cứu camera này / Tra cứu",
        "Trang Tra cứu thông minh",
        "Điền sẵn camera rồi để người dùng thực hiện tìm kiếm.",
      ],
      [
        "Xóa camera",
        "Hộp thoại xác nhận",
        "Chỉ được xóa camera rỗng, chưa có danh sách phát và dữ liệu.",
      ],
      [
        "Quay lại danh sách camera",
        "Quản lý camera · Camera giả lập",
        "Không dừng nguồn camera đang phát.",
      ],
    ],
  },
  {
    id: "search",
    title: "Tra cứu và lịch sử tìm kiếm",
    route: "/search",
    purpose:
      "Tìm theo văn bản hoặc ảnh; áp dụng camera, ngày và khoảng giờ trong cùng một lần tìm.",
    rows: [
      [
        "Bằng văn bản / Bằng hình ảnh",
        "Hai chế độ nhập trên cùng trang",
        "Tìm riêng từng chế độ. Chưa làm kết hợp văn bản và ảnh.",
      ],
      [
        "Câu gợi ý",
        "Giữ trang Tra cứu",
        "Điền và chạy một truy vấn mẫu để thử giao diện.",
      ],
      [
        "Mô tả đối tượng đang chuyển động",
        "Ô mô tả",
        "Ví dụ: xe buýt dừng trạm, ô tô / xe máy / xe đạp đang chuyển động, người đi bộ, người đứng chờ xe buýt. Backend lọc theo loại đối tượng và trạng thái chạy/dừng đo từ quỹ đạo.",
      ],
      [
        "Chọn ảnh / Đổi ảnh",
        "Cửa sổ chọn ảnh trên máy",
        "Hiện ảnh tham chiếu. Prototype chưa chạy mô hình so khớp ảnh.",
      ],
      [
        "Bỏ ảnh",
        "Giữ trang Tra cứu",
        "Bỏ ảnh tham chiếu hiện tại; không xóa file trên máy.",
      ],
      [
        "Camera / Ngày / Từ giờ / Đến giờ",
        "Bộ lọc trên cùng form",
        "Ngày giờ là thời gian mô phỏng. Bấm Tìm kiếm để áp dụng; giờ bắt đầu không sau giờ kết thúc.",
      ],
      [
        "Gộp các khung hình gần nhau",
        "Tùy chọn truy vấn",
        "Gộp mẫu gần nhau trong cùng lượt phát để danh sách bớt lặp.",
      ],
      [
        "Xóa bộ lọc",
        "Giữ trang Tra cứu",
        "Đưa camera/ngày/giờ về mặc định, giữ mô tả hoặc ảnh; chờ bấm Tìm kiếm.",
      ],
      [
        "Tìm kiếm",
        "Vùng kết quả trên cùng trang",
        "Kiểm tra đầu vào, truy vấn dữ liệu đã lập chỉ mục, lưu lịch sử.",
      ],
      [
        "Độ liên quan / Mới nhất / Cũ nhất",
        "Sắp xếp kết quả hiện có",
        "Chỉ đổi thứ tự kết quả, không đổi dữ liệu camera.",
      ],
      [
        "Cập nhật kết quả",
        "Giữ trang Tra cứu",
        "Chạy lại yêu cầu trên dữ liệu mới; không tạo truy vấn lịch sử trùng chỉ vì làm mới.",
      ],
      [
        "Trang trước / Trang sau",
        "Vùng kết quả",
        "Mỗi trang tối đa 6 kết quả; khóa khi tới đầu/cuối.",
      ],
      [
        "Xem video / Bấm ảnh kết quả",
        "Trang Chi tiết kết quả",
        "Mở đúng camera, video nguồn và thời điểm đã tìm.",
      ],
      [
        "Lưu / Đã lưu",
        "Kho cá nhân hoặc hộp thoại Bỏ lưu",
        "Lưu nhanh vào Tất cả đã lưu. Bấm Đã lưu để xác nhận bỏ dấu trang.",
      ],
      [
        "Lịch sử",
        "Ngăn trượt bên phải",
        "Không phải trang menu riêng. Lưu yêu cầu, bộ lọc và thời điểm tìm.",
      ],
      [
        "Dùng lại",
        "Đóng lịch sử, điền lại form",
        "Chưa tự chạy tìm kiếm. Người dùng chỉnh nếu cần rồi bấm Tìm kiếm. Với ảnh cục bộ mất sau reload, chọn lại ảnh.",
      ],
      [
        "Xóa lượt tìm",
        "Giữ ngăn lịch sử",
        "Chỉ xóa một yêu cầu cũ. Kết quả đã lưu không bị ảnh hưởng.",
      ],
      [
        "Xóa toàn bộ lịch sử",
        "Hộp thoại xác nhận",
        "Xóa các yêu cầu cũ, không xóa video hay kết quả đã lưu.",
      ],
    ],
  },
  {
    id: "result",
    title: "Chi tiết kết quả",
    route: "/result/r_p11_6",
    purpose:
      "Xem cảnh đã tìm và ngữ cảnh lân cận; không tạo nghiệp vụ nhận diện hoặc xác minh sự kiện.",
    rows: [
      [
        "Quay lại kết quả / Quay lại kho cá nhân",
        "Trang mở chi tiết trước đó",
        "Giữ truy vấn, bộ lọc và trang kết quả để tiếp tục xem.",
      ],
      [
        "Phát / Tạm dừng trên trình xem",
        "Trình phát kết quả",
        "Chỉ điều khiển phần xem lại. Không bật/tắt camera mô phỏng.",
      ],
      [
        "Lùi 5 giây / Tiến 5 giây / Thanh tua",
        "Trình phát kết quả",
        "Chỉ di chuyển trong đoạn dữ liệu đã phát; không mở trước phần chưa tiếp nhận.",
      ],
      [
        "Chọn khung hình lân cận",
        "Trình phát kết quả",
        "Nhảy đến mốc tương ứng, ví dụ trước/sau 5 giây. Khung xanh khoanh đúng đối tượng của kết quả; mốc chưa có tọa độ của đối tượng thì không có khung.",
      ],
      [
        "Lưu kết quả / Đã lưu",
        "Kho cá nhân hoặc xác nhận bỏ lưu",
        "Một dấu trang tham chiếu tới video và mốc thời gian, không sao chép cả MP4.",
      ],
      [
        "Tìm cảnh tương tự",
        "Trang Tra cứu · Bằng hình ảnh",
        "Dùng khung hình làm ảnh tham chiếu, tìm trên mọi camera; bấm Tìm kiếm để thực hiện.",
      ],
      [
        "Tải ảnh minh họa",
        "Tải file PNG",
        "Prototype xuất ảnh minh họa có nhãn rõ ràng. Khi nối backend, tính năng Tải ảnh sẽ lấy frame thật.",
      ],
      [
        "Thêm vào bộ sưu tập",
        "Hộp thoại chọn nhóm",
        "Có sau khi lưu kết quả. Một kết quả có thể thuộc nhiều nhóm.",
      ],
      [
        "Mở camera nguồn",
        "Trang Chi tiết camera",
        "Xem nguồn và tiến độ camera gắn với kết quả.",
      ],
    ],
  },
  {
    id: "saved",
    title: "Kho cá nhân và bộ sưu tập",
    route: "/saved",
    purpose:
      "Tất cả đã lưu là danh sách chính. Bộ sưu tập là cách phân nhóm các dấu trang đó.",
    rows: [
      [
        "Tất cả đã lưu",
        "Danh sách trong Kho cá nhân",
        "Hiện mọi kết quả đã đánh dấu.",
      ],
      [
        "Bấm tên bộ sưu tập",
        "Danh sách nhóm trong Kho cá nhân",
        "Lọc các kết quả thuộc nhóm, không mở kho file khác.",
      ],
      [
        "Tạo bộ sưu tập",
        "Hộp thoại nhập tên và mô tả",
        "Tên bắt buộc, tránh trùng tên trong kho.",
      ],
      [
        "Sửa bộ sưu tập",
        "Hộp thoại sửa",
        "Đổi tên hoặc mô tả, giữ các dấu trang.",
      ],
      [
        "Xóa bộ sưu tập",
        "Hộp thoại xác nhận",
        "Xóa nhóm và liên kết nhóm. Kết quả vẫn ở Tất cả đã lưu.",
      ],
      [
        "Thêm vào bộ sưu tập",
        "Hộp thoại chọn một hoặc nhiều nhóm",
        "Đánh dấu các nhóm rồi bấm Lưu lựa chọn.",
      ],
      [
        "Bỏ khỏi bộ sưu tập",
        "Giữ danh sách nhóm",
        "Chỉ gỡ liên kết với nhóm đang xem; không bỏ dấu trang.",
      ],
      [
        "Ghi chú / Lưu ghi chú",
        "Hộp thoại ghi chú",
        "Ghi chú cho kết quả, dùng chung ở mọi bộ sưu tập.",
      ],
      [
        "Đã lưu / Bỏ lưu",
        "Hộp thoại xác nhận",
        "Bỏ dấu trang khỏi Tất cả đã lưu và mọi nhóm. Video nguồn giữ nguyên.",
      ],
      ["Xem video", "Trang Chi tiết kết quả", "Mở lại đúng mốc đã lưu."],
      [
        "Tìm trong kết quả và ghi chú",
        "Giữ Kho cá nhân",
        "Lọc nội dung đã lưu bằng chữ, không gọi AI.",
      ],
    ],
  },
  {
    id: "monitor",
    title: "Giám sát hệ thống",
    route: "/monitor",
    purpose:
      "Chỉ giữ các thông tin cần cho trình bày pipeline và đánh giá vận hành.",
    rows: [
      [
        "Làm mới chỉ số",
        "Giữ trang Giám sát",
        "Lấy trạng thái mới. Prototype chỉ tính lại số mô phỏng.",
      ],
      ["Mức độ nhật ký", "Giữ bảng nhật ký", "Lọc Tất cả, Thông tin hoặc Lỗi."],
      [
        "Hướng dẫn / Hướng dẫn giao diện",
        "Trang đang xem",
        "Mở bản đồ màn hình và bảng hành vi từng nút.",
      ],
      [
        "Mở màn hình ở tài liệu này",
        "Trang tương ứng",
        "Chuyển từ đặc tả sang đúng màn hình để bấm thử.",
      ],
      [
        "Đóng hoặc Hủy",
        "Quay về màn hình bên dưới",
        "Đóng form chưa lưu và không thay đổi dữ liệu. Phím Esc có cùng tác dụng.",
      ],
    ],
  },
];
