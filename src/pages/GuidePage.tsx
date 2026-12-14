import { useNavigate } from "react-router-dom";
import { guideGroups } from "../data/guide";
import { Button, Icon, PageHead } from "../components/ui/primitives";
import type { IconName } from "../components/ui/primitives";
export default function GuidePage() {
  const navigate = useNavigate();
  if (import.meta.env.VITE_SERVICE_MODE !== "mock") {
    const steps = [
      [
        "Tải video",
        "Thêm video vào kho, gán mỗi video cho một camera và bắt đầu phát.",
        "/manage/videos",
      ],
      [
        "Theo dõi luồng",
        "Camera gửi ảnh qua Kafka. Spark chuyển ảnh đến DFN5B. Khi có nhiều ảnh chờ, camera giả lập tự giảm nhịp để tránh mất khung hình.",
        "/monitor",
      ],
      [
        "Tìm một hoặc hai cảnh",
        "Mô tả nội dung, chẳng hạn “a yellow lion dance”. Có thể thêm cảnh sau và khoảng cách thời gian. OCR, lời nói và số lượng đối tượng cần catalog đã gắn nhãn.",
        "/search",
      ],
      [
        "Tìm theo ảnh hoặc clip",
        "Chọn ảnh hoặc clip tối đa 30 giây. Dùng dò pixel và xác minh chuỗi hình nếu cần tìm đúng đoạn phim. Chỉ khung hình đã lập chỉ mục mới xuất hiện.",
        "/search",
      ],
      [
        "Xem và lưu",
        "Mở thẻ kết quả để xem video gốc quanh thời điểm tìm thấy. Bấm Lưu để xem lại trong Kho cá nhân.",
        "/saved",
      ],
    ];
    return (
      <>
        <PageHead
          title="Tra cứu nội dung video"
          subtitle="Từ video nguồn tới khung hình cần tìm"
          eyebrow="HƯỚNG DẪN"
        />
        {steps.map(([title, text, path], i) => (
          <section key={title} className="panel section-gap">
            <div className="panel-body">
              <h2>
                {i + 1}. {title}
              </h2>
              <p>{text}</p>
              <Button variant="secondary" onClick={() => navigate(path)}>
                Mở trang
              </Button>
            </div>
          </section>
        ))}
      </>
    );
  }
  return (
    <>
      <PageHead
        title="Từng màn hình. Từng nút bấm."
        subtitle="Phạm vi triển khai đã thống nhất cho TrafficLens. Bấm tên màn hình để thử luồng thực tế."
        eyebrow="BẢN ĐẶC TẢ GIAO DIỆN"
        actions={
          <Button variant="primary" onClick={() => navigate("/search")}>
            <Icon name="search" />
            Mở trang tra cứu
          </Button>
        }
      />
      <section className="panel">
        <div className="panel-body guide-intro">
          <h2>5 mục chính, một quy trình thống nhất</h2>
          <p>
            Nhóm không có camera thật. Video có sẵn được tải vào kho, xử lý
            Offline hoặc phát dần qua camera giả lập. Chỉ dữ liệu đã được xử lý
            mới dùng để tra cứu. Khi gặp cảnh cần giữ lại, người dùng lưu dấu
            trang vào Kho cá nhân.
          </p>
          <div className="guide-flow">
            {[
              ["upload", "Tải video"],
              ["camera", "Tạo và phát camera"],
              ["search", "Tra cứu"],
              ["video", "Xem đúng đoạn"],
              ["bookmark", "Lưu kết quả"],
            ].map(([icon, label]) => (
              <div className="flow-step" key={label}>
                <Icon name={icon as IconName} />
                <span>{label}</span>
              </div>
            ))}
          </div>
          <p className="section-note">
            <strong>Giới hạn bản mẫu:</strong> trạng thái và truy vấn là mô
            phỏng trong trình duyệt; chưa có AI/Kafka/Spark thật. Video tải lên
            xem/phát trong phiên; kết quả tra cứu cho video này mang nhãn mô
            phỏng. Sau tải lại trang, cần chọn lại file; camera được tạm dừng.
          </p>
        </div>
      </section>
      <div className="guide-layout section-gap">
        <aside className="guide-nav">
          {guideGroups.map((g) => (
            <a
              key={g.id}
              href={`#guide-${g.id}`}
              onClick={(e) => {
                e.preventDefault();
                document
                  .getElementById(`guide-${g.id}`)
                  ?.scrollIntoView({ behavior: "smooth" });
              }}
            >
              {g.title}
            </a>
          ))}
          <a
            href="#guide-rules"
            onClick={(e) => {
              e.preventDefault();
              document
                .getElementById("guide-rules")
                ?.scrollIntoView({ behavior: "smooth" });
            }}
          >
            Quy tắc và phạm vi
          </a>
        </aside>
        <div>
          {guideGroups.map((g) => (
            <section
              className="panel guide-section"
              id={`guide-${g.id}`}
              key={g.id}
            >
              <header className="panel-head">
                <h2>{g.title}</h2>
                <Button
                  variant="secondary small"
                  onClick={() => navigate(g.route)}
                >
                  Mở màn hình
                </Button>
              </header>
              <div className="panel-body">
                <p>{g.purpose}</p>
                <div className="table-wrap">
                  <table className="data-table help-table">
                    <thead>
                      <tr>
                        <th>Nút hoặc điều khiển</th>
                        <th>Mở ở đâu</th>
                        <th>Hành vi và điều kiện</th>
                      </tr>
                    </thead>
                    <tbody>
                      {g.rows.map((row, i) => (
                        <tr key={i}>
                          <td>
                            <strong>{row[0]}</strong>
                          </td>
                          <td>{row[1]}</td>
                          <td>{row[2]}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          ))}
          <section id="guide-rules" className="panel guide-section">
            <div className="panel-body">
              <h2>Các quy tắc phải giữ khi triển khai</h2>
              <ol className="rules-list">
                <li>
                  <strong>Video nguồn chỉ lưu một lần.</strong> Camera, kết quả
                  và bộ sưu tập dùng ID tham chiếu.
                </li>
                <li>
                  <strong>Trạng thái phát và xử lý tách riêng.</strong> Chờ phát
                  / Đang phát / Tạm dừng / Đã phát khác với Chưa xử lý / Đang xử
                  lý / Hoàn tất.
                </li>
                <li>
                  <strong>Mỗi camera một video tại một thời điểm.</strong> Xử lý
                  xong mới chuyển video chờ tiếp theo. Nhiều camera có thể chạy
                  đồng thời.
                </li>
                <li>
                  <strong>Reset và phát lại có giới hạn.</strong> Chỉ Reset lượt
                  Streaming hoàn tất, chưa được lưu tham chiếu. Giữ nguyên file
                  nguồn và Offline, đưa về cuối hàng chờ.
                </li>
                <li>
                  <strong>Không tra cứu trước dữ liệu.</strong> Offline tra cứu
                  sau xử lý toàn bộ; Streaming tra cứu phần đã lập chỉ mục.
                </li>
                <li>
                  <strong>Tìm bằng ảnh là tìm tương tự.</strong> Không khẳng
                  định cùng một xe, không có truy vết hành trình.
                </li>
                <li>
                  <strong>Kho cá nhân dùng dấu trang.</strong> Xóa nhóm không
                  xóa dấu trang; bỏ lưu không xóa video gốc.
                </li>
                <li>
                  <strong>
                    Trong bản mẫu, tiến độ chạy khi ứng dụng đang mở.
                  </strong>{" "}
                  Hệ thống thật sẽ để backend điều khiển độc lập.
                </li>
              </ol>
              <h3>Phần giữ lại cho phiên bản đầu</h3>
              <p>
                Tìm bằng văn bản hoặc ảnh; lọc camera/ngày/giờ; gộp kết quả gần
                nhau; xem đoạn lân cận; tải ảnh; Offline và Streaming; lịch sử;
                lưu và nhóm kết quả; chỉ số pipeline cơ bản.
              </p>
              <h3>Chưa triển khai</h3>
              <p>
                Phát hiện sự kiện, cảnh báo, vi phạm, biển số, Vehicle ReID, bản
                đồ hành trình, chatbot, khoanh vùng ảnh, lọc màu, tìm kết hợp
                nhiều phương thức và điều khiển livestream chuyên nghiệp.
              </p>
              <h3>Khởi đầu dữ liệu vừa sức</h3>
              <p>
                Bắt đầu với 3 camera, mỗi camera 1 video. Thêm video thứ hai để
                kiểm tra chuyển danh sách. Tốc độ mô phỏng 1× và lấy mẫu 1 khung
                hình mỗi giây.
              </p>
            </div>
          </section>
        </div>
      </div>
    </>
  );
}
