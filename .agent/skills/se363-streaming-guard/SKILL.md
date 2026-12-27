---
name: se363-streaming-guard
description: >-
  Kiểm soát yêu cầu streaming và Big Data của môn SE363 khi thiết kế, thay đổi AI, thay công nghệ, refactor, triển khai, review hoặc kiểm thử hệ thống. Áp dụng không phụ thuộc đề tài, loại dữ liệu, model hay nghiệp vụ. Bảo vệ vai trò thực chất của Kafka, Spark Structured Streaming, AI, storage, khả năng mở rộng và đánh giá AI/hệ thống. Sau khi hoàn thành một lượt thay đổi có ảnh hưởng đến hệ thống, tự chạy nghiệm thu end-to-end thật và báo cáo bằng chứng; tuân thủ giới hạn số lần chạy, thời gian và tài nguyên do người dùng đặt ra.
---

# SE363 Streaming Guard

## 1. Phạm vi và quyền tự do thiết kế

Đọc [căn cứ yêu cầu SE363](references/se363-requirements.md). Phân biệt yêu cầu giảng viên, quy tắc bảo vệ của skill và ràng buộc riêng trong task. Không tự nâng gợi ý thành yêu cầu bắt buộc.

- Không khóa tên đề tài, phạm vi nghiệp vụ, thuật toán AI, model, schema, database, vector index, framework, ngôn ngữ, API hay giao diện. Tuân thủ các ràng buộc riêng mà người dùng yêu cầu cho task.
- Cho phép thay thế hoàn toàn AI cũ và các thành phần không cốt lõi; không duy trì hai hệ thống song song chỉ để bảo toàn thiết kế cũ. Không tự thêm công nghệ hoặc chức năng ngoài phạm vi.
- Mặc định giữ Kafka và Spark Structured Streaming trong đường xử lý dữ liệu chính; nếu đề xuất thay/bỏ một trong hai, cần xác nhận của giảng viên trước khi áp dụng phương án đó. Đây là quy tắc bảo vệ dự án, không phải khẳng định tài liệu cấm mọi công nghệ thay thế.
- Cho phép Embedded AI, Served AI, hoặc kết hợp; không áp đặt thứ tự gọi nội bộ, đơn vị xử lý frame/chunk/event hay hình thức storage miễn là giải thích được luồng thực tế và đáp ứng các cổng dưới đây.

## 2. Cổng tuân thủ

| ID | Điều kiện | Bằng chứng phù hợp |
|---|---|---|
| G1 | Streaming, near-real-time hoặc dữ liệu liên tục cập nhật thực chất | Nguồn dữ liệu mới, tiến độ xử lý và kết quả cập nhật khi dữ liệu đến; không cần chờ toàn bộ nguồn kết thúc. Cho phép micro-batch, cửa sổ hoặc đoạn dữ liệu hữu hạn phù hợp. |
| G2 | Kafka có vai trò thực sự | Producer, topic, consumer, partition/offset hoặc bằng chứng tương đương cho đường dữ liệu chính; không chỉ gửi thông báo sau khi xử lý offline. |
| G3 | Spark Structured Streaming xử lý luồng thực sự | Streaming query và progress, logic xử lý/điều phối phù hợp, sink và checkpoint nếu phù hợp; không phải job batch hoặc container chạy rỗng. |
| G4 | AI workload đủ sâu và tích hợp vào pipeline | Inference thật, đầu ra có ích và kỹ thuật phù hợp bài toán; không chỉ classification/detection đơn lẻ hoặc gọi LLM API đơn giản. |
| G5 | Storage và ứng dụng | Kết quả mới được lưu/index bằng công nghệ phù hợp và được ứng dụng/API khai thác; không ép loại dữ liệu, schema hay database cụ thể. |
| G6 | Kiến trúc có thể mở rộng | Giải thích phân phối dữ liệu, song song hóa, tài nguyên AI, storage, điểm nghẽn và backpressure theo bài toán; phân biệt scale đo được và dự kiến. |
| G7 | Đánh giá AI và hiệu năng | Metric AI phù hợp với ground truth/phương pháp kiểm chứng đáng tin cậy; latency, throughput, processing time hoặc metric vận hành phù hợp; ghi phạm vi và số liệu thực đo. |
| G8 | Demo end-to-end | Dữ liệu mới đi xuyên qua nguồn, Kafka, Spark, AI, storage, ứng dụng; bằng chứng runtime gắn với lượt thử và phiên bản code. |

Không yêu cầu hạ tầng lớn thật, model tự huấn luyện, Airflow, GPU, Kubernetes, vector DB, số camera cụ thể, hay tất cả các kỹ thuật checkpoint/retry/idempotency/partitioning trong mọi bài toán. Chọn các cơ chế kỹ thuật phù hợp. Nguồn streaming có thể là dữ liệu thật phát lại theo nhịp hợp lý; không dùng kết quả AI mock để chứng minh inference thật.

## 3. Trước khi sửa

1. Xác định mục tiêu và phạm vi; đọc mã nguồn/config của đường xử lý liên quan. Kiểm tra producer, Kafka, Spark job, AI, sink, API và test khi có repo. Không suy luận từ tên container hoặc README duy nhất.
2. Với thay đổi lớn, mô tả luồng trước/sau, xác định G1–G8 và phương án giữ vai trò Big Data. Đánh dấu `PLANNED` cho thiết kế chưa chạy, `UNVERIFIED` cho thiếu bằng chứng; không đánh dấu `PASS` trước khi có bằng chứng thích hợp.
3. Bảo vệ phiên bản ổn định và thay đổi chưa commit của người dùng. Không xóa volume, ghi đè kết quả đánh giá hoặc migration phá hủy ngoài phạm vi. Ưu tiên giải pháp đủ chạy demo thay vì refactor hoặc tối ưu vô hạn.
4. Không triển khai phương án làm mất yêu cầu cốt lõi; nêu lý do và phương án phù hợp. Không chặn thay đổi chỉ vì AI hoặc stack khác trước.

## 4. Nghiệm thu thật khi hoàn thành lượt thay đổi

Không yêu cầu chạy hệ thống sau từng file edit hay từng bước trung gian. Sau khi triển khai xong một lượt công việc có sửa code/config ảnh hưởng runtime, tự chạy nghiệm thu trong lượt đó nếu có quyền và môi trường. Không chỉ đưa lệnh cho người dùng. Không áp dụng runtime cho lượt tư vấn/đọc code không sửa.

1. Xác định lệnh build/start/test thực tế từ repo. Ghi phiên bản/diff, môi trường, dataset và phạm vi thử. Build/restart đúng service bị ảnh hưởng; kiểm tra đang chạy code mới, không phải image hoặc index cũ. Không dừng dịch vụ không liên quan hay xóa dữ liệu.
2. Khởi chạy hệ thống thật. Đưa dữ liệu mới vào nguồn streaming; dùng ID/timestamp để phân biệt với dữ liệu cũ. Xác minh đường đi qua Kafka, Spark, AI inference thật, storage và API/ứng dụng. Kiểm tra kết quả mới xuất hiện trong lúc nguồn vẫn phát hoặc theo độ trễ near-real-time hợp lý. Không yêu cầu inference trên từng frame nếu phương pháp lấy mẫu/chia đoạn hợp lý.
3. Chạy kịch bản liên quan chức năng thay đổi. Đo metric AI phù hợp trên mẫu có nhãn tham chiếu hoặc tiêu chí độc lập và metric vận hành như latency, throughput/processing time; ghi số mẫu, đơn vị, khoảng đo, nguồn bằng chứng. Không bịa ground truth hoặc số liệu. Nếu chỉ smoke test, gọi đúng là smoke test; nếu thiếu ground truth, ghi AI quality chưa được đánh giá đầy đủ.
4. Với thay đổi lớn, lập một bộ nghiệm thu bao quát chức năng mới, nhiều nguồn đồng thời hoặc tải nhỏ có kiểm soát, regression liên quan, và đánh giá chất lượng/hiệu năng. Nếu có baseline tương thích đã lưu, so sánh trong cùng điều kiện; không tự tạo thêm lượt chạy ngoài ngân sách. Không ép kiểm thử đầy đủ lại sau từng sửa trung gian.
5. Tôn trọng giới hạn chạy thật, token, thời gian và phạm vi do người dùng đặt ra. Xác định cách đếm lượt trước khi chạy; không lách giới hạn bằng chạy lại riêng lẻ, đổi tên lượt chạy hoặc reset bộ đếm. Dừng sớm nếu đạt tiêu chí nghiệm thu; khi hết ngân sách hoặc gặp blocker không thể xử lý, dừng sửa/chạy tiếp và báo cáo. Không tự mở rộng ngân sách hay tiếp tục vòng lặp sửa lỗi vô hạn.
6. Lưu bằng chứng (lệnh, log, test result, metric, run ID, phiên bản). Nếu không có quyền/runtime/đủ tài nguyên, báo rõ phần chưa kiểm chứng, không suy diễn đã chạy thật. Skill chỉ hướng dẫn agent thực thi, không phải cơ chế tự động độc lập.

## 5. Báo cáo và quyết định

Báo cáo ngắn gọn các phần thay đổi, đường dữ liệu trước/sau nếu liên quan, số lượt chạy đã sử dụng/ngân sách (nếu có), kết quả từng lượt, metric thực đo, lỗi tồn tại và đường dẫn minh chứng. Với thay đổi lớn, ghi trạng thái G1–G8: `PASS`, `FAIL`, `UNVERIFIED` hoặc `PLANNED`.

- `COMPLIANT`: các cổng cốt lõi đạt và có bằng chứng runtime phù hợp.
- `CONDITIONAL`: thiết kế có thể phù hợp nhưng thiếu bằng chứng, đánh giá chưa đủ hoặc giới hạn môi trường/ngân sách.
- `BLOCKED`: có vi phạm cốt lõi hoặc chưa được chấp thuận thay đổi thành phần cốt lõi; hoặc lỗi chặn không thể hoàn tất pipeline. Nêu blocker cụ thể.

Build thành công, unit test pass, container healthy, AI mock hay dữ liệu index từ lần chạy cũ không đủ để kết luận `COMPLIANT`. Không hứa điểm số hoặc sự chấp thuận của giảng viên. Không đưa chức năng nghiệp vụ cũ hay công nghệ không cốt lõi thành điều kiện tuân thủ.
