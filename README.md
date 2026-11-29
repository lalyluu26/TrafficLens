# TrafficLens Frontend

Bản source frontend độc lập để nhóm SE363 chạy local và tiếp tục phát triển. Website đang triển khai không bị thay đổi bởi bản xuất này.

## Stack đã kiểm tra và chuyển đổi

Mã nguồn website gốc là HTML + CSS + JavaScript thuần, không có React/TypeScript/Vite. Bản xuất chuyển giao diện và các luồng tương tác sang React + TypeScript + Vite, React Router (HashRouter), Lucide React và Tailwind CSS 4. CSS gốc được giữ để bảo toàn màu sắc, font, khoảng cách, bố cục và responsive. Tailwind dùng theme/utilities, không bật Preflight để tránh ghi đè thiết kế hiện tại. Các nút/hộp thoại dùng components có sẵn trong `src/components/ui`; không cài thêm shadcn/ui vì không cần thay giao diện.

## Cài đặt và chạy local

Yêu cầu Node.js >= 20.19; khuyến nghị Node.js 22 hoặc 24 và npm. Giải nén ZIP, mở terminal tại thư mục có `package.json`:

```bash
npm install
npm run dev
```

Mở URL Vite in trong terminal (thường là `http://localhost:5173`). Nếu cổng bận, Vite sẽ chọn cổng khác. Windows PowerShell chạy được cùng các lệnh trên; nếu chính sách chặn `npm.ps1`, dùng `npm.cmd install` và `npm.cmd run dev`.

Không cần backend, API key hoặc `.env` để chạy demo. Dữ liệu mẫu có sẵn trong `src/data/seed.ts`.

```bash
npm run build
npm run preview
npm test
npm run format
```

`build` kiểm tra TypeScript strict rồi xuất bản build vào `dist/`. `preview` chỉ phục vụ kiểm tra build trên máy local. `test` chạy các kiểm thử quy tắc Offline/Streaming/Reset. `package-lock.json` đi kèm để dùng `npm ci` khi cần cài đúng phiên bản.

## Cấu trúc mã nguồn

| Thư mục/file                    | Nội dung                                                                                                       |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `src/app/`                      | Router, layout/sidebar, hộp thoại, ngăn lịch sử, toast và quản lý focus                                        |
| `src/pages/`                    | Tổng quan, nguồn video, danh sách/chi tiết camera, tra cứu, chi tiết kết quả, Kho cá nhân, Giám sát, Hướng dẫn |
| `src/components/camera/`        | Bảng lịch sử, hàng chờ, Streaming, pipeline, trình phát và form camera/video                                   |
| `src/components/search/`        | Thẻ kết quả, lịch sử, ghi chú, lưu và bộ sưu tập                                                               |
| `src/components/ui/`            | Button, Icon (Lucide), Field, Tag, Panel, Progress, Empty                                                      |
| `src/data/`                     | Fixture demo, bảng hướng dẫn, nhật ký và dữ liệu Giám sát mẫu                                                  |
| `src/types/index.ts`            | Types cho video, camera, lượt phát, kết quả, lịch sử, dấu trang, bộ sưu tập và command                         |
| `src/services/contracts.ts`     | Giao diện dịch vụ thay thế được                                                                                |
| `src/services/mock/service.ts`  | Các thao tác nghiệp vụ và persistence của prototype                                                            |
| `src/services/mock/pipeline.ts` | Mô phỏng pipeline mỗi giây, độc lập với JSX                                                                    |
| `src/services/selectors.ts`     | Lọc dữ liệu, điều kiện Reset, thống kê và sinh kết quả mẫu                                                     |
| `src/services/fastapi.ts`       | Adapter HTTP cho backend FastAPI theo hợp đồng bên dưới                                                        |
| `src/services/http.ts`          | HTTP client và lỗi API                                                                                         |
| `src/hooks/useTrafficLens.ts`   | Đồng bộ React với service bằng useSyncExternalStore                                                            |
| `src/styles/`                   | CSS gốc + Tailwind theme/utilities + phần tương thích React                                                    |
| `src/utils/`                    | Định dạng, cảnh SVG thủ tục, tải ảnh minh họa                                                                  |

## Chức năng được giữ

- Tổng quan: chỉ số dùng chung với camera, điều hướng, tra cứu nhanh, tìm kiếm gần đây.
- Kho nguồn: chọn nhiều MP4, đọc thời lượng/dung lượng, tìm theo tên, xem trước, xóa nguồn chưa tham chiếu và chọn lại file sau reload.
- Hai lựa chọn từ nguồn: xử lý Offline toàn bộ hoặc thêm tham chiếu vào cuối hàng chờ Streaming, không sao chép file nguồn.
- Camera: tạo/sửa, thẻ thống kê, lịch sử Offline/Streaming, bắt đầu/tạm dừng/tiếp tục, phóng to, tiến độ phát/AI/khung hình, thứ tự hàng chờ và bỏ nguồn khỏi hàng chờ.
- Kafka → Spark → AI → chỉ mục được mô phỏng theo từng giây. Mỗi camera phát một video; nhiều camera chạy đồng thời. Chờ cả phát và AI hoàn tất mới chuyển vào lịch sử và phát nguồn kế tiếp. Hết hàng chờ hiển thị Đã phát hết.
- Tra cứu: văn bản/ảnh tham chiếu, camera/ngày/giờ, gộp khung hình, sắp xếp, phân trang, snapshot kết quả và cập nhật khi có dữ liệu mới. Chỉ dùng phần đã lập chỉ mục; Offline chỉ tìm được sau hoàn tất toàn bộ.
- Chi tiết kết quả: cảnh minh họa, phát/tạm dừng, tua và khung hình lân cận, tìm tương tự, tải PNG minh họa, lưu và mở camera nguồn.
- Kho cá nhân: Tất cả đã lưu, tìm ghi chú, tạo/sửa/xóa bộ sưu tập, gán một kết quả vào nhiều nhóm, bỏ khỏi nhóm, ghi chú và xác nhận bỏ lưu.
- Lịch sử tìm kiếm: dùng lại, xóa từng lượt hoặc xác nhận xóa lịch sử.
- Reset: chỉ cho lượt Streaming đã hoàn tất, có hộp thoại giải thích. Khóa khi có dấu trang/bộ sưu tập tham chiếu; kiểm tra lại ngay lúc xác nhận. Giữ Offline/file nguồn/video khác, chỉ xóa chỉ mục lượt chọn và đưa về cuối hàng chờ; DB mô phỏng giảm và tăng lại theo tiến độ. Không có phát lại giữ dữ liệu cũ, xóa dữ liệu xử lý riêng hoặc Reset toàn bộ DB.
- Giám sát: chỉ số camera/khung hình chờ dùng chung với service; biểu đồ, độ trễ và nhật ký còn là ví dụ giao diện, có lọc mức độ.
- Hướng dẫn màn hình và quy tắc, menu responsive, Escape và focus trap cho hộp thoại.

## Phân biệt demo với dữ liệu thực tế

Đây là frontend prototype. Không có Kafka, Spark, mô hình AI, embedding hay database thật trong ZIP. Các cảnh SVG, điểm tương đồng, kết quả tìm kiếm và số khung hình là mô phỏng. Video tải lên được phát từ file thật đã chọn nhưng không được AI phân tích; kết quả sinh cho file này được ghi rõ là “Khung hình mô phỏng”. Tìm bằng ảnh không chạy mô hình so khớp thật.

Dữ liệu mẫu không kèm MP4 thật; minh họa SVG nằm trong source, không phụ thuộc CDN. Có thể tải MP4 của nhóm vào Kho nguồn để thử trình phát thật. File được tham chiếu bằng object URL, không upload lên server trong chế độ mock. Metadata và trạng thái được lưu trong localStorage (`trafficlens_ui_v3`); reload cần chọn lại đúng file theo tên và dung lượng để phát. Camera chuyển về tạm dừng sau reload. Tiến độ chạy trong tab khi ứng dụng mở, có thể bị trình duyệt tiết lưu ở nền; đóng tab không tiếp tục xử lý.

## Chuẩn bị tích hợp FastAPI

Mặc định dùng `MockTrafficLensService`. Pages/components không gọi `fetch` trực tiếp. Tầng thay thế là `TrafficLensService` trong `contracts.ts`, chọn implementation tại `services/index.ts`.

`FastApiTrafficLensService` là adapter chuẩn bị sẵn, **chưa có backend thực đi kèm và chưa kiểm thử kết nối backend**. Để dùng, triển khai hợp đồng API sau rồi tạo `.env.local` từ `.env.example`:

```dotenv
VITE_SERVICE_MODE=api
VITE_API_BASE_URL=http://localhost:8000/api
```

Khởi động lại Vite sau khi đổi env. Các biến `VITE_*` là cấu hình công khai trong frontend; không đặt token, mật khẩu hoặc API key vào đây.

| Endpoint đề xuất     | Hợp đồng                                                                     |
| -------------------- | ---------------------------------------------------------------------------- |
| `GET /api/state`     | Trả JSON đúng type `AppState`; adapter cập nhật mỗi giây                     |
| `POST /api/commands` | Nhận một `DomainCommand` phân biệt theo `type`; trả 2xx/204 hoặc lỗi 4xx/5xx |
| `POST /api/videos`   | Nhận multipart field `files` (nhiều file); sau đó GET state                  |

Nếu nhóm đã có REST endpoints khác, chỉ sửa `fastapi.ts` để ánh xạ command thành endpoints đó, không cần viết lại pages. Các loại command và payload nằm trong `src/types/index.ts`. Ví dụ:

```json
{ "type": "queue.add", "cameraId": "CAM-01", "sourceIds": ["s1", "s2"] }
```

Backend cần trả URL video phục vụ HTTP thay cho browser object URL (`SourceVideo.objectUrl` ở prototype); nên đổi DTO thành `playbackUrl` khi chuẩn hóa API. Backend phải sở hữu tiến độ pipeline, hàng chờ, kiểm tra quyền và transaction Reset. Khi Reset cần kiểm tra tham chiếu đã lưu ngay trong transaction để tránh race condition. Service phía frontend chỉ minh họa những quy tắc này.

Cấu hình CORS của FastAPI cho origin Vite (ví dụ `http://localhost:5173`). Không bật cookie/credentials hoặc thêm xác thực giả khi chưa có thiết kế xác thực từ backend.

## Kết quả kiểm tra bản xuất

- `npm install`: thành công.
- Vite dev server (`npm run dev`): khởi động được, tải trang local thành công và bấm thử các màn hình bằng trình duyệt.
- `npm run build`: TypeScript strict và Vite production build thành công.
- `npm test`: 12 kiểm thử nghiệp vụ thành công (hàng chờ, Offline, tuần tự Streaming/AI, pause/resume, đa camera, chỉ mục, Reset, tham chiếu đã lưu, bộ sưu tập, lịch sử và bảo vệ nguồn).
- Kiểm tra giao diện local: Tổng quan, nguồn video/chọn camera Offline, tiến độ Offline, phóng to Streaming, tra cứu, lưu/xem kết quả, tạo bộ sưu tập và lọc nhật ký Giám sát.

Các lệnh được xác minh với Node.js 24 / npm 11 trên môi trường Linux. Chưa kiểm thử mọi trình duyệt hoặc mọi phiên bản Windows. Bộ ZIP không chứa node_modules, bản build dist, thông tin triển khai, API key, token, dữ liệu trình duyệt hay MP4 cá nhân. Chỉ chứa mã nguồn, cấu hình công khai, package-lock và tài liệu.
