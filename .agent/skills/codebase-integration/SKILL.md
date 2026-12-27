---
name: codebase-integration
description: Hướng dẫn tích hợp, di chuyển hoặc thay thế một subsystem, thư viện hay AI pipeline từ codebase nguồn sang codebase đích. Dùng khi port source code, thay engine, migrate backend, tích hợp model hoặc thuật toán, chuyển offline sang streaming, review thay đổi tích hợp đang dang dở, hoặc cần kiểm chứng đầy đủ tính năng nguồn trên hệ thống đích. Ưu tiên phân tích trước khi sửa, bảo toàn thuật toán nguồn, tôn trọng ràng buộc người dùng, tránh kiến trúc song song không cần thiết và nghiệm thu bằng hệ thống thật trong ngân sách kiểm thử được giao.
---
# Codebase Integration & Migration

## Nguyên tắc
- Đọc yêu cầu mới nhất, AGENTS.md và các skill liên quan. Phân biệt ràng buộc bắt buộc, phần được thay, và phần chưa quyết định. Không mặc định phải giữ logic cũ; phân biệt thay thế (replacement) với bổ sung (augmentation).
- Không viết code trước khi hoàn thành phân tích nguồn/đích, đối chiếu năng lực và chọn phương án. Không yêu cầu phê duyệt thêm nếu mục tiêu đã rõ; nếu quyết định không thể đảo ngược hoặc vượt quyền, báo blocker.
- Bảo toàn hành vi và thuật toán cốt lõi của nguồn; ưu tiên tái sử dụng implementation gốc thay vì viết lại đơn giản hóa. Cho phép adapter hoặc sửa cấu trúc cần thiết để phù hợp đích, nhưng phải giải thích sai khác.
- Không tự đổi model, weights, preprocessing, scoring, threshold, index semantics hay fallback làm thay đổi hành vi. Nếu nguồn không chạy được, tìm nguyên nhân và cách khôi phục đúng phiên bản; ghi rõ blocker hoặc phương án thay thế chưa tương đương. Không tải artifact không đáng tin, không ghi secret.
- Không làm mất thay đổi người dùng, dữ liệu hoặc baseline. Không reset hard, restore toàn bộ, clean, xóa volume, force-push hay ghi đè nguồn nếu chưa được phép. Giữ điểm phục hồi có thể xác minh; không tự commit/push nếu chưa được yêu cầu.

## Quy trình bắt buộc

### 1. Khảo sát read-only
- Xác định đường dẫn, revision, working tree, diff hiện tại, entrypoint, tài liệu, cấu hình, dependency lock, mô hình/trọng số, test và dữ liệu cần thiết của cả hai codebase.
- Lần theo luồng thật từ input đến output: preprocessing, model inference, postprocessing, storage/index, query, API, UI, job/background worker và lifecycle. Đọc module thực thi và call site; không chỉ dựa README hoặc tên file. Không cần đọc từng binary, vendor hay generated file.
- Kiểm tra khả năng dùng lại code, license, runtime, CPU/GPU/RAM/disk, framework/model version, model checksum khi có nguồn đối chiếu, schema/dimension và cách rebuild index. Không tuyên bố đã kiểm tra nếu chưa có bằng chứng.
- Nếu đã có tích hợp dang dở, phân loại từng nhóm diff: giữ, sửa, bỏ, chưa rõ. Phân biệt thay đổi của người dùng với thay đổi của agent. Nếu không xác định được quyền sở hữu diff, không xóa; ưu tiên nhánh/worktree riêng từ baseline đã xác minh nếu có quyền và cần làm lại.

### 2. Chọn phương án trước khi sửa
- Lập bảng mapping theo mẫu `references/integration-checklist.md`: từng năng lực nguồn, vị trí code, dependencies, vị trí tích hợp, mức độ bảo toàn và bằng chứng cần kiểm thử.
- Vẽ luồng đích dự kiến, xác định boundary cần giữ, contract input/output và phần thay thế; so sánh tái sử dụng thay đổi hiện có với làm lại có kiểm soát. Chọn phương án đơn giản nhất đáp ứng yêu cầu, giải thích trade-off.
- Định nghĩa tiêu chí nghiệm thu, dữ liệu thật, chỉ số chất lượng, test cases, ngân sách chạy thật và cách rollback. Nếu người dùng đặt giới hạn chạy, ghi rõ ngay trước lần chạy đầu tiên. Không tự tăng ngân sách.
- Gửi tóm tắt phương án cho người dùng trước khi viết code; nếu đã được yêu cầu triển khai, tiếp tục trong cùng lượt mà không chờ xác nhận trừ khi có blocker cần quyết định.

### 3. Triển khai
- Port code nguồn và dependencies theo từng đường xử lý hoàn chỉnh; chỉ sửa nơi cần cho contract đích. Ghi lại các sai khác với nguồn và lý do.
- Với replacement, loại bỏ các call path cũ khỏi đường chạy chính và các thành phần thừa đã xác minh có thể bỏ an toàn. Không duy trì hai engine/index chỉ để tương thích mặc định; nếu cần chạy song song tạm thời, nêu lý do, phạm vi và kế hoạch kết thúc.
- Nếu chuyển offline sang streaming, thiết kế xử lý incremental, event identity/timestamps, trạng thái theo nguồn, ordering khi cần, retry/checkpoint, dedup hoặc idempotency phù hợp, index visibility và lỗi/backpressure. Không chạy lại toàn bộ corpus mỗi batch nếu không cần. Không trộn embedding từ model khác nhau vào một index nếu không có phương pháp tương thích đã chứng minh.
- Giữ đúng các ràng buộc của đích (ví dụ FE, streaming, API được chỉ định). Thay đổi contract nếu được phép, cập nhật các caller tương ứng; không dùng dữ liệu giả để che chức năng thiếu. Ghi rõ feature chưa hỗ trợ.
- Chạy kiểm tra tĩnh, kiểm tra cấu hình và unit/contract test phù hợp trước khi chạy thật. Không dùng mock làm bằng chứng nghiệm thu thật.

### 4. Nghiệm thu thật có giới hạn
- Đọc `references/integration-checklist.md` để lập ma trận test và báo cáo. Dùng phiên bản vừa sửa, dữ liệu thật hoặc replay dữ liệu thật qua nguồn giả lập hợp lý, inference thật, storage thật, API và ứng dụng thật nếu thuộc phạm vi.
- Kiểm tra toàn bộ năng lực trong phạm vi đã cam kết, bao gồm các trường hợp có ground truth, các trường hợp biên và các ràng buộc hệ thống. Với streaming, chứng minh dữ liệu mới được xử lý, truy vấn được trong khi luồng còn chạy, và nhiều nguồn nếu yêu cầu.
- Ghi nhận từng lượt chạy thật trước khi bắt đầu: số lượt, revision/build, dataset, test plan và tiêu chí. Lượt chạy bị lỗi, hủy hoặc timeout vẫn tính nếu đã bắt đầu thực thi kịch bản thật. Không chia nhỏ, đổi tên, chạy lại riêng ca lỗi hay mở phiên mới để vượt ngân sách. Kiểm tra tĩnh/unit offline không tính nhưng không được lách bằng cách chạy inference/pipeline thật dưới tên unit test.
- Sau một lượt thất bại, gom lỗi, phân tích nguyên nhân gốc và chỉ sửa lỗi thuộc phạm vi. Chạy lại nếu còn ngân sách và có khả năng cải thiện. Dừng sớm nếu đạt hoặc không thể tiến triển. Khi hết ngân sách, dừng cả việc sửa tiếp lẫn chạy thêm; giữ kết quả từng lượt và báo lỗi tồn tại. Không tự kéo dài phạm vi tối ưu.
- Đo chất lượng bằng dữ liệu nhãn độc lập phù hợp; nếu thiếu ground truth, báo chưa đánh giá được thay vì tự đặt kết quả. Ghi latency/throughput và điều kiện đo khi có yêu cầu. Không suy ra equivalence với source nếu không có bằng chứng.

### 5. Audit và bàn giao
- Đối chiếu lại từng capability với mapping ban đầu, code thực thi và kết quả runtime. Tách trạng thái IMPLEMENTED, VERIFIED, FAILED, BLOCKED, NOT IN SCOPE. Không gọi là hoàn chỉnh nếu có chức năng cam kết chưa verified.
- Báo phiên bản, quyết định kiến trúc, code giữ/thay/bỏ, sai khác nguồn, kết quả mỗi lượt, số lượt đã dùng, lệnh/log/đường dẫn bằng chứng, các blocker, cách chạy và rollback. Không báo thành công chỉ vì build/container health/unit test pass.
- Kết luận PASS nếu tất cả điều kiện bắt buộc có bằng chứng; PARTIAL nếu còn thiếu bằng chứng; BLOCKED nếu vi phạm hoặc không chạy được. Không tự push, xóa baseline hoặc tiếp tục sửa khi đã dừng.
