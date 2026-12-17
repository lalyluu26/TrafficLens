# TrafficLens: triển khai và kiểm thử ngày 06/12/2026

## Thay đổi

- Unique index `uq_runs_source_assignment`, kiểm tra toàn hệ thống trên FE/BE và khóa PostgreSQL chống request đồng thời. Lượt hoàn tất vẫn giữ nguồn; gỡ video giữ MP4, dừng producer, xóa kết quả/saved references/checkpoint và tạo cleanup bền vững cho Qdrant/ảnh.
- Khóa chung cho thay đổi lifecycle và khóa riêng theo run trong worker ngăn tác vụ cũ ghi sau khi xóa. Counter tiến độ chỉ khóa hàng run để không tuần tự hóa các worker độc lập.
- Airflow 2.10.5 trong Compose: metadata PostgreSQL riêng, init idempotent, scheduler, webserver và log volume. DAG kiểm tra dataset → dependency → AI → index → verify; yêu cầu Offline được xếp hàng sau Streaming, kể cả khi Streaming pause.
- Spark dùng shuffle/sort theo `run_id` trên executor, cùng hàm băm với routing worker; không collect frame về Driver. Cấu hình backend được truyền cho Spark Worker để executor dùng đúng URL AI. Driver chỉ nhận và lưu offset từng partition sau khi tất cả task thành công.
- Worker giữ ByteTrack và Track Aggregator qua micro-batch bằng checkpoint PostgreSQL. Output intent được commit trước khi ghi PostgreSQL/Qdrant/ảnh; retry cùng ID, không cập nhật tracker lại cho frame đã checkpoint. Marker độc lập phát hiện mất checkpoint ngay cả khi index progress vẫn bằng 0.
- Frame thiếu thứ tự, response AI thiếu, lỗi batch hoặc lỗi lưu track đều làm task thất bại. Không chạy final marker để che lỗi. Lệch phiên bản checkpoint cần xử lý lại riêng source bằng run ID mới.
- Timestamp tách offset/event/produced/indexed; pause/resume dùng checkpoint frame và gốc event time cố định. Latency lấy đồng hồ xử lý thực tế. Kafka có volume, cấu hình retention/partition/RF, lag theo offset Spark đã xử lý, probe broker thật và trạng thái từng worker endpoint.
- Model/thuật toán YOLO, ByteTrack, CLIP, OCR, quality và embedding không thay đổi; giữ Base64 và FPS mẫu cấu hình. Pin qdrant-client 1.15.1 theo server 1.15.4.

## Đã chạy

| Kiểm tra | Kết quả |
| --- | --- |
| Backend cuối cùng | 84 passed, 1 skipped; qdrant-client 1.15.1 |
| Checkpoint/recovery và control cũ | Mất checkpoint kể cả progress=0 bị chặn; start cũ không khởi động lại run đã pause/gỡ |
| Frontend | 24 passed |
| TypeScript + Vite production build | Passed |
| Compose chính, DETRAC và validation | `config --quiet` passed |
| Build API, AI và Spark | Build lại đủ 6 image trên source cuối cùng; stack chính đã khởi động thành công |
| Airflow migration + tạo admin | Passed trên metadata PostgreSQL validation |
| Airflow import DAG | Không có import error |
| Airflow UI + admin | Metadata healthy, đăng nhập CSRF form thành công, landing `/home` |
| DAG thật | Nhiều DAG run `success`; hai camera được xác minh, lần sau tái sử dụng track đã hoàn tất |
| Request gán nguồn đồng thời | Một request 204, request còn lại 400 |
| Mode barrier | Offline chờ Streaming; Streaming pause vẫn giữ quyền xử lý; verify không chấp nhận run chưa hoàn tất |
| Worker process loss | Kill/start worker thật sau checkpoint frame 1; Spark retry từ checkpoint, hai run sau đó hoàn tất |
| API/Spark restart | Đã thực hiện trong lúc validation chạy; các run tiếp tục, không xóa dataset |
| Replay Kafka | Track ID, số frame trong track và indexed timestamp giữ nguyên |
| Gỡ video + frame cũ | SQL tracks/saved refs bị xóa; replay frame cũ không tái tạo track; MP4 còn và gán lại được |
| Hai worker thật | Hai worker ID khác nhau được quan sát cùng xử lý hai run độc lập; cả hai được DAG xác minh |
| Spark standalone cluster | Executor ở container Worker riêng, 2 core, 10 task; RPC và offset thành công |
| Kafka persistent volume | Message còn nguyên sau `--force-recreate` broker container trên volume riêng |
| Kiểm tra trực tiếp ba kho | PostgreSQL/Qdrant count khớp cho 5 run, vector của run bị gỡ = 0, prefix ảnh đã biến mất, 7 source MP4 còn nguyên |
| Nâng cấp stack chính | Giữ nguyên 2 source, 2 run `played`, 7 track; không tự phân tích lại lịch sử |
| Di chuyển Kafka cũ sang volume | Sao lưu `/tmp/kafka-logs`, đối chiếu SHA-256 đủ 349 file (1.445.628.615 byte logic), giữ cluster ID; broker mới healthy |
| Offset khi nâng cấp | Khôi phục 3 partition từ Spark commit log; lag chính = 0, không có dấu hiệu mất dữ liệu |
| Airflow trên stack chính | Init exit 0; UI `/health` xác nhận metadata/scheduler healthy; DAG tự chạy và có nhiều lượt `success` |
| Fence PostgreSQL | Kiểm tra thực hai connection: khóa run không chặn FK insert hợp lệ; checkpoint cho run đã xóa bị FK từ chối |

Worker kiểm tra lại connection đang giữ lease trước khi checkpoint và ghi sink, tránh tự nối lại rồi mất khóa. FK cho track/checkpoint bảo vệ write mới; constraint `NOT VALID` không xóa dữ liệu lịch sử. Cleanup giữ tombstone tối thiểu cùng `completed_at`, tiếp tục quét trong cửa sổ timeout để dọn write bên ngoài đến muộn; source được dùng lại khi cleanup hoàn tất. Đây là cơ chế outbox/fencing/reconciliation, không phải transaction nguyên tử xuyên PostgreSQL, Qdrant và Object Storage.

Hai-worker acceptance đã phát hiện và sửa hai nghẽn thực tế: shuffle không cùng bucket với routing và khóa global cho từng progress message. Sau khi sửa, `live-workers.json` có `parallel_observed=true` và `verified=true`.

Các artifact chi tiết được lưu tại `backend/data/live-validation-resume.json`, `live-workers.json` và các file `live-*.json` phát sinh khi chạy script. Thư mục này được Git ignore để không đưa video/model/dữ liệu kiểm thử vào repository. Video kiểm thử tạo từ ảnh xe buýt đi kèm gói Ultralytics; inference dùng YOLO/ByteTrack/CLIP thật trên CPU, không phải fake detector.

## Phạm vi và giới hạn

- Docker Engine chỉ được cấp 3,666 GiB RAM. Engine đã hai lần trả lỗi 500 khi thử thêm cluster/UI trong lúc nhiều service đang dùng RAM. Đã restart Engine và chuyển sang kiểm thử tuần tự; không dùng kết quả timeout của những lần đó để tuyên bố pass.
- Một test PySpark trong pytest local bị skip vì môi trường Python Windows chưa cài PySpark. Spark thật đã xử lý Kafka trong container; kiểm thử executor container riêng có script độc lập `live_cluster.py`.
- Chưa kiểm thử GPU, PaddleOCR bật thật, S3/MinIO, cụm nhiều máy vật lý, mất broker/disk thực sự hoặc soak/load test dài hạn. Bài thử hiện tại dùng Object Store local trên volume Docker. RF=1 là cấu hình một broker, không cung cấp HA.
- Checkpoint Python yêu cầu phiên bản thư viện/model/FPS tương thích và database tin cậy. Không nhận checkpoint tùy ý từ HTTP. Run cũ của bản trước không có checkpoint phải được đánh giá/xử lý lại riêng; không tự xóa hoặc phân tích lại toàn bộ dữ liệu cũ.
- Cấu hình model cache/dataset mặc định không kèm dataset video sản xuất. Bootstrap tự chạy khi khai báo `offline` trong manifest; manifest rỗng là cài đặt chưa có dataset.
- Lịch sử đã hoàn tất trước nâng cấp nhưng không có checkpoint được giữ nguyên và không tự đưa vào chiến dịch DAG mới. Không chứng nhận độ phủ frame của lịch sử này; yêu cầu mới vẫn được xử lý. Run dở dang mất checkpoint phải xử lý lại riêng source.

## Vận hành và lặp lại

Xem README để khởi động Airflow, dùng DAG, thêm worker và chạy các script acceptance trên database/topic/volume riêng. Sau khi áp dụng source mới cần `docker compose up -d --build`; không dùng `down -v` để sửa lỗi pipeline. Kết quả validation không được nhập vào database sản xuất.
