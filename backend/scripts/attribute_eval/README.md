# Nhận diện thuộc tính và đánh giá trên lô 329 mẫu

Bản chốt, số liệu từng vòng, giới hạn và hướng dẫn chấm nhãn chính thức nằm trong [báo cáo đồ án](../../docs/bao-cao-tracking-thuoc-tinh-nguoi.md). Thuật toán và ngưỡng đã chốt; HSV + CLIP đầy đủ là mặc định. Chẩn đoán điểm thô chỉ bật trong script bằng `retain_diagnostics=True`, không giữ trong bộ nhớ AI mặc định. Báo cáo/log cũ vẫn phản ánh đúng lần đo của chúng, không phải phép đo lại sau khi dọn instrumentation.

## Đếm người và HSV chính trong rider-v3

Kết quả giới hạn camera 1, 20 giây, 3 FPS nằm trong `performance_logs/rider-v3-camera1-3fps`. `rider_v3_audit.py` phân biệt frame có người liên kết, không có detection người gần xe, detection yếu và ứng viên bị loại; ghi số frame thực tế của từng track, tách khỏi lịch sử tối đa 36 quan sát. Không gọi model.

`collect` bổ sung `countEvidence` cho mỗi quan sát xe. Frame không có người liên kết là thiếu bằng chứng, không phải một phiếu cho 0 người. Frame mơ hồ, người bị cắt biên, liên kết yếu hoặc còn ứng viên người gần xe chưa giải quyết được không chứng nhận tổng số người. Mẫu số đồng thuận chỉ gồm frame `usable`; vẫn cần hai frame cách nhau ít nhất 150 ms, đồng thuận 60%, khớp người một-một, không mất liên tục quá hai giây và không có quan sát số người lớn hơn. Lưu riêng số frame, mẫu số, số phiếu và tỷ lệ frame có bằng chứng. `countConf` là điểm nội bộ trên tập bằng chứng, không phải độ chính xác. Payload cũ không có `countEvidence` vẫn dùng quy tắc cũ.

Nhánh thử nghiệm tính HSV trước CLIP, chỉ bỏ lần CLIP lặp lại khi HSV màu có sắc mạnh đạt 0,6, lặp ít nhất hai quan sát, hình học/thời gian ổn định và đã có lượt CLIP kiểm tra không mâu thuẫn. Màu trung tính, HSV yếu, nhiều người và thay đổi hình học vẫn dùng CLIP. Nếu lượt kiểm tra trong cùng batch mâu thuẫn, các crop tạm hoãn được đưa qua CLIP. Không giảm ngưỡng màu hay thay prompt mũ. Quy tắc tổng hợp màu/mũ giữ nguyên; đây là thay đổi lịch gọi CLIP. **`selective_shirt_clip` mặc định false** vì phép đo chưa chứng minh tăng tốc. Script thử nghiệm bật riêng tham số này; cấu hình triển khai vẫn gọi đủ CLIP như rider-v2, kết hợp cách tổng hợp số người mới.

Chạy lại từ điểm và ảnh cache, không inference.

```powershell
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/rider_v3_audit.py
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/rider_v3_experiment.py
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/rider_v3_report.py
```

Thư mục kết quả phải có hai snapshot `before_ai_riders.py` và `before_temporal_riders.py` của rider-v2. Script kiểm tra tương thích prompt, dùng đúng 60 frame 3 FPS và lookup điểm theo hash pixel crop. Không có điểm tương thích thì dừng, không tự gọi YOLO hoặc tải model. `method-cohort.json` so HSV, CLIP và kết hợp trên đúng cùng nhóm quan sát của 22 bản ghi người trước thay đổi; không trộn với thay đổi tập frame đếm người.

`--measure` dùng CLIP có sẵn mã hóa lại các crop đã chọn chỉ để đo chi phí, dự đoán vẫn phát lại bằng điểm cache. Đo hai lượt mỗi cấu hình theo thứ tự trước/sau/sau/trước sau warm-up, giới hạn CPU/RAM giống nhau; không tính tải model, chuẩn bị ảnh hoặc đọc ghi báo cáo. Kết quả đo `after` là nhánh HSV chọn lọc thử nghiệm, không phải mặc định đã chốt. `deployed-replay.json` xác nhận mặc định mới bằng cache, không mã hóa lại CLIP. Luôn ghi rõ phép đo có mã hóa model thật hay chỉ lookup cache. Không diễn giải số dự đoán thành độ chính xác khi thiếu nhãn chuẩn. Các công cụ rider-v1/v2 dưới đây ghi lại những lượt cũ; dùng bộ `rider_v3_*` cho mã hiện tại.

## Đối chứng rider-v2 trên camera 1

Kết quả giới hạn 20 giây ở 3 FPS nằm trong `performance_logs/rider-v2-camera1-3fps/RESULTS.md`. Lượt này dùng 60 frame cùng detection và ID Tracking đã lưu, không chạy lại YOLO hoặc Tracking. `rider_v2_experiment.py` phát lại bản thuộc tính trước thay đổi và bản hiện tại bằng CLIP có sẵn. Các bản mã trước thay đổi, crop PNG, tọa độ, điểm trước ngưỡng và lý do loại được lưu cùng kết quả. Thư mục đầu ra phải mới, cần cache `tracking-camera1-20s` và các JPEG nguồn camera 1. Script chỉ dành cho đối chứng này.

`rider_v2_resummarize.py` chỉ tổng hợp lại quan sát đã lưu, không gọi model. `rider_v2_report.py` xuất bảng đối chứng, thống kê liên kết/tổng hợp và một ảnh tối đa tám quan sát, có cả trường hợp giữ unknown do mâu thuẫn phương pháp. Không có nhãn chuẩn độc lập cho đoạn này nên số dự đoán không phải độ chính xác. Thời gian thuộc tính không gồm tải model/prompt hoặc chuẩn bị, truyền và đọc ghi ảnh nguồn.

Luồng Offline và simulator bổ sung `sourceJpegB64` tùy chọn khi ảnh gốc lớn hơn ảnh detection. Bounding box vẫn thuộc hệ tọa độ detection, chỉ crop thuộc tính mới ánh xạ sang ảnh gốc sau Tracking. Ảnh cũ không có trường này vẫn dùng ảnh detection. Spark chuyển tiếp trường tùy chọn. Việc gửi thêm JPEG gốc làm tăng dung lượng thông điệp, chưa được đo toàn luồng trong đối chứng này. FPS mặc định giữ nguyên.

## Chẩn đoán thuộc tính trên cache Tracking

Phần này ghi lại công cụ chẩn đoán rider-v1. `rider_probe.py` dùng trace theo cấu trúc mã v1, không dùng trực tiếp với rider-v2; dùng các script `rider_v2_*` ở trên cho bản mới.

`rider_probe.py` chỉ đọc cache camera 1 trong 20 giây ở 1 và 3 FPS từ `performance_logs/tracking-camera1-20s`. Dùng detection người gốc và ID sau cải tiến đã lưu, không gọi YOLO hoặc chạy lại Tracking. Chỉ nạp CLIP hiện có. Kiểm tra hash để bảo đảm bản Tracking trùng lần đối chứng. Giữ nguyên hàm liên kết, cắt vùng, phân loại, ngưỡng và tổng hợp thuộc tính, bọc chúng bằng log chẩn đoán để giữ tọa độ, điểm HSV/CLIP trước ngưỡng và lý do loại.

Trong image AI hiện có, gắn mã nguồn backend vào `/app`, model cache vào `/models` và `performance_logs` vào `/reports`. Đầu ra phải là thư mục mới.

```sh
python scripts/attribute_eval/rider_probe.py --output /reports/rider-after-tracking-new
```

Xuất bảng và ảnh từ dữ liệu trung gian trên máy, không gọi model.

```powershell
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/rider_probe_report.py --directory performance_logs/rider-after-tracking-new --cache performance_logs/tracking-camera1-20s/cache
```

Kết quả lần chạy hiện tại ở `performance_logs/rider-after-tracking`. Có bảng tổng hợp, tọa độ và điểm từng quan sát, lý do unknown theo track, ảnh crop PNG và ảnh minh chứng tối đa tám quan sát người. Track được đếm khi có ít nhất hai frame, bỏ phiếu loại xe theo confidence detection. Không áp thêm bộ lọc embedding hoặc gộp danh tính. Các số người là bản ghi theo từng track. Thời gian đo có overhead chẩn đoán, không gồm nạp model/prompt và đọc ghi ảnh. Thiếu HSV ở vùng đầu có thể do CLIP chưa xác nhận mũ nên thuật toán chưa gọi bước nhận diện màu mũ.

## Chạy ứng dụng

Chạy `npm run dev:offline` từ thư mục gốc. Trong Tìm kiếm, mở **Tạo câu tìm kiếm theo thuộc tính**, chọn điều kiện và bấm **Điền vào ô tìm kiếm**. Có thể sửa câu, thêm camera hoặc khoảng giờ trước khi tìm. Ví dụ:

- Tìm xe máy đỏ chở hai người, người lái áo trắng đội mũ đen và người ngồi sau áo xanh lá.
- Xe đạp có người không đội mũ bảo hiểm.
- Phương tiện khác chở 3 người người thứ 3 áo cam.
- Xe máy có người chưa rõ có đội mũ.
- Xe máy có người đội mũ không xác định (đã xác nhận đội mũ, chưa biết màu).
- Ô tô màu trắng đi từ trái sang phải trong khoảng 8h đến 9h.

Bộ lọc SQL ràng buộc áo và mũ trên cùng một người. Mỗi mô tả người mới cần một người khác trên cùng xe. “Xanh” nhận cả xanh lá và xanh dương. “Màu xám” tách riêng khỏi bạc. Vẫn hỗ trợ câu không dấu, tìm ảnh, truy vấn mô tả mở và quan hệ giữa các xe. Tần suất xuất hiện của nhãn không quyết định việc hỗ trợ bộ lọc.

## Dữ liệu và giới hạn

- `TL_RIDER_ATTRIBUTES=true` bật xử lý người trong AI. Đặt `false` và khởi động lại ứng dụng để bỏ nhánh này. `TL_SAMPLE_FPS` của Offline mặc định là 1. Thay đổi tần số lấy mẫu có thể thay đổi cả track và chi phí. Offline dùng worker trực tiếp. Không cần bật Spark để chạy các lệnh ở đây.
- `trafficlens/ai/riders.py` lấy người từ lượt YOLOv8n có sẵn trước khi loại người lái. So vị trí đầu, hông, chân, độ chồng và độ cách biệt giữa các ứng viên với xe do ByteTrack theo dõi. Từ chối ghép mơ hồ, người trùng, vùng bị cắt, mờ, quá tối, quá nhỏ hoặc chồng người khác. Khung người được đổi nhãn thành xe không đủ để kết luận màu sơn. GrabCut dùng khung người để loại bớt vùng áo trên xe hai bánh.
- Vùng đầu lấy 18–82% chiều rộng và 0–23% chiều cao khung người, vùng áo lấy 24–76% chiều rộng và 23–48% chiều cao. Chọn tối đa ba vùng chất lượng cao cho mỗi khóa track/vùng/vị trí trong batch; sau ba lần, chỉ mã hóa thêm khi chất lượng vượt mức tốt nhất ít nhất 15%. Biểu quyết dùng tối đa năm phiếu chất lượng tốt nhất. Hai bộ prompt mũ bảo hiểm/đầu trần/mũ vải phải đồng ý, còn prompt mờ/rõ chỉ là chẩn đoán riêng. HSV đo màu áo và vỏ mũ. Chỉ xét màu mũ nếu có bằng chứng đội mũ. HSV hoặc CLIP độc lập cần ít nhất hai phiếu và đồng thuận 85%, với điểm tối thiểu tương ứng 0,6 và 0,65. Mâu thuẫn CLIP lặp lại ở mức chấp nhận cũ vẫn chặn kết luận HSV. CLIP và HSV khó phân biệt tóc, mũ vải, ba lô, kim loại và bóng tối.
- `trafficlens/pipeline/riders.py` giữ tối đa 36 quan sát cho mỗi loại xe. Cần ít nhất hai mốc cách nhau 150 ms và ít nhất 60% quan sát nhất quán để kết luận số người. Từng thuộc tính người cần ít nhất hai phiếu. Một người trên xe đang di chuyển cần ở gần giữa xe để gán vai trò. Với nhiều người cần góc nhìn ngang, trật tự ổn định và đủ cách biệt. Ưu tiên người lái ở vị trí 1, trẻ nhỏ ngồi trước ở vị trí 2 khi đủ bằng chứng. Không xác định thứ tự thì hiển thị A, B… và chỉ cho khớp điều kiện không chỉ định vị trí. Điểm tin cậy là điểm nội bộ, chưa hiệu chuẩn thành xác suất đúng.
- Khi số người unknown, các nhóm quan sát từng người được ghép một-một bằng hình học tương đối, kích thước và thời gian; từ chối ghép mơ hồ. Có thể lưu riêng màu áo hoặc mũ, giữ vai trò và số người unknown. Màu áo không được dùng để quyết định danh tính người. Không ghép thuộc tính của nhiều nhóm người vào cùng bản ghi.
- Xe máy, xe đạp và phương tiện khác có thể có 1–6 người. Nhóm khác phụ thuộc bộ đổi nhãn xe tải hiện có, chỉ xét người ngồi cao trên xe hở. Không suy ra không đội mũ từ việc không thấy đầu. Phân biệt `unknown`, `not_applicable` và bản ghi cũ chưa xử lý. Hồ sơ người lưu theo track trong PostgreSQL, không lập danh tính cá nhân.
- `RiderEncoder` nhận giao diện `ImageEmbedder` có `embed_images` và `embed_prompts`. Có thể thay adapter trong thực nghiệm riêng, cần hiệu chuẩn lại điểm và ngưỡng. Nếu thay không gian vector tìm kiếm, cần cặp encoder ảnh/văn bản tương thích và chỉ mục riêng. Hiện dùng CLIP, không thêm trọng số hay huấn luyện.

### Cập nhật video Offline cũ

Khi dịch vụ khởi động, `Database.create_schema()` thêm cột nullable vào `tracks`, bảng `track_riders` và chỉ mục còn thiếu. Dữ liệu cũ vẫn đọc được. PostgreSQL lưu điều kiện chi tiết và độ tin cậy. Payload Qdrant chính và các nhánh hiện có lưu phiên bản, trạng thái và số người. Tìm kiếm dùng PostgreSQL để kiểm tra từng người.

Trong PowerShell tại thư mục gốc, thay giá trị `$run` bằng ID lượt Offline đã hoàn tất. Lệnh đầu ghi thuộc tính cho các track còn thiếu phiên bản, lệnh sau dùng khi cần khôi phục ghi dở hoặc đồng bộ lại payload.

```powershell
$compose = @('-f','docker-compose.yml','-f','docker-compose.override.yml','-f','docker-compose.aifix.yml','-f','docker-compose.dualbranch.yml','-f','docker-compose.offline.yml')
$run = 'RUN_ID'
docker compose @compose exec api python -m dualbranch_overlay.backfill $run
docker compose @compose exec api python -m dualbranch_overlay.backfill $run --repair
```

Cần video gốc, cùng tần số lấy mẫu, khung track lưu trong `tracks.boxes` hoặc `dual_track_boxes` và AI bật thuộc tính. Chạy khi lượt không bị xóa hoặc đặt lại. Chỉ gửi mỗi khung liên quan một lần qua AI, ghép lại theo thời gian và IoU, bỏ qua trường hợp mơ hồ. Giữ ID, vector, ảnh và mục đã lưu. Kết quả tìm cũ cần tìm lại để cập nhật. `pending_riders` cho phép chạy tiếp sau gián đoạn giữa hai kho. `--repair` không chạy AI, không tái tạo vector bị mất. Thiếu vector chính sẽ báo lỗi và giữ tác vụ chờ.

## Sinh dự đoán độc lập

Từ thư mục gốc dùng Docker với image và cache model đã có của dự án. Thư mục đầu ra phải mới. Lệnh này đọc các ảnh gốc của 12 video, không kết nối DB, Qdrant, mạng hoặc CSV. Mặc định camera 30 FPS và MVI 25 FPS theo lô hiện tại. `--colors` bật ba phép thử màu. `--queries` chỉ dùng nội dung câu hỏi để mã hóa văn bản.

```powershell
$opts = @('run','--rm','--network','none','--cpus=2','--memory=4g',
  '-e','OMP_NUM_THREADS=2','-e','MKL_NUM_THREADS=2','-e','HF_HUB_OFFLINE=1',
  '-e','TL_DETECTOR_WEIGHTS=/models/yolov8n.pt','-v','trafficlens_model-cache:/models:ro',
  '-v',"${PWD}/backend/trafficlens:/app/trafficlens:ro",
  '-v',"${PWD}/backend/scripts/aifix:/app/scripts/aifix:ro",
  '-v',"${PWD}/backend/scripts/dualbranch:/app/scripts/dualbranch:ro",
  '-v',"${PWD}/backend/scripts/attribute_eval:/app/scripts/attribute_eval:ro",
  '-v',"${PWD}/tools/annotation/data/images:/images:ro",
  '-v',"${PWD}/performance_logs:/reports")
docker @opts trafficlens-ai:latest python scripts/attribute_eval/predict.py --images /images --out /reports/full-329 --fps 1 --colors --queries scripts/attribute_eval/queries.yaml
docker @opts -v "${PWD}/tools/annotation/data/batch.json:/batch.json:ro" trafficlens-ai:latest python scripts/attribute_eval/regions.py --images /images --batch /batch.json --output /reports/full-329/regions.json
```

Lệnh thứ hai là phép thử riêng trên tọa độ `views` của công cụ chuẩn bị mẫu, có thể có sai số khung. Dùng cùng ba cách nhận diện màu trên ảnh cắt, bỏ qua nhãn gợi ý. Các dự đoán này chỉ đi vào `referenceBoxColors`. Không dùng chúng để lọc, xếp hạng hoặc thay dự đoán toàn luồng.

## Kiểm tra khi chưa có nhãn

Hai lệnh sau chỉ đọc kết quả cục bộ. Mẫu số của từng dòng là số track, người được liên kết hoặc mẫu có sẵn tương ứng. Các tỷ lệ này không thể thay độ phủ trên nhãn hợp lệ.

```powershell
python backend/scripts/attribute_eval/diagnostics.py performance_logs/attr-final --before performance_logs/attr-before
python backend/scripts/attribute_eval/diagnostics.py performance_logs/attr-color-check --regions performance_logs/attr-color-check/regions.json
```

Với 972 vùng ảnh của 329 mẫu, sau tổng hợp theo mẫu, CLIP đưa ra màu cho 226/329 (68,7%), HSV cho 177/329 (53,8%) và GrabCut + CLIP cho 243/329 (73,9%). Nhánh GrabCut giữ cách dự phòng về ảnh gốc khi tách nền thất bại. Số này bao gồm cả mẫu có thể sẽ bị loại. Bản xuất hiện có 325 mẫu A hoàn thành, 4 mẫu A loại, 329 mẫu B chờ xử lý, 0 dòng nhãn cuối. Mọi thuộc tính hiện có 0 nhãn cuối hợp lệ. Chưa có accuracy, độ phủ theo nhãn hoặc điểm xếp hạng.

Lượt toàn luồng 12 video đã dừng trước khi ghi dự đoán. Hai thư mục `attr-final` và `attr-color-check` chỉ có track của hai video camera. Tệp `regions.json` độc lập có đủ 329 mẫu. Khi chấm điểm toàn bộ lô, cần chạy dự đoán đủ video và có thể dùng lại tệp vùng ảnh này nếu lô và cấu hình không đổi.

## Chấm điểm khi xuất đủ nhãn

Cần bản xuất cùng lô với `annotations_A.csv`, `annotations_B.csv`, `adjudication.csv` và `final_annotations.csv`. Phải hoàn tất cả A, B và phân xử mọi bất đồng. Chương trình bỏ mẫu bị loại và từ chối báo cáo thiếu, trùng hoặc lệch nguồn. Nếu bỏ thử nghiệm trên khung có sẵn thì bỏ đối số `--regions`.

```powershell
.\backend\.venv\Scripts\python.exe backend/scripts/attribute_eval/evaluate.py --batch tools/annotation/data/batch.json --export tools/annotation/exports/current-329samples --predictions performance_logs/full-329 --queries backend/scripts/attribute_eval/queries.yaml --regions performance_logs/full-329/regions.json --output performance_logs/report-329.json
```

- Ghép một-một theo video, thời điểm và IoU tối đa ≥ 0,5 với khung gần nhất trong nửa chu kỳ lấy mẫu. Ưu tiên khung đã phân xử tại mốc chính. Không dùng loại, màu hoặc ID track thật để chọn ứng viên. Kiểm tra `mapping` và `matched` trước khi diễn giải điểm.
- `attributes` báo loại, màu xe, hướng, chuyển động, số người, áo, trạng thái và màu mũ tổng hợp và theo từng vị trí 1–6. Hướng `stopped` tính là đứng yên. Trạng thái mũ suy từ màu vỏ mũ hoặc `no_helmet`. Không có nhãn vai trò riêng nên đánh giá người theo vị trí quy ước. Loại nhãn trống và `unknown` khỏi mẫu số từng thuộc tính, giữ mọi lớp hiếm có mẫu. `valid` là số nhãn dùng được. `accuracy` tính cả bỏ sót và từ chối là chưa đúng. `coverage` là tỷ lệ có dự đoán trên số hợp lệ, `accuracyCovered` chỉ tính phần đã dự đoán. Xem thêm `unknownRate`, `missed`, ma trận nhầm lẫn (hàng thật, cột dự đoán), precision, recall, F1 theo lớp, macro và có trọng số. Không có mẫu thì trả null.
- `queries.yaml` khai báo ID, câu hỏi và điều kiện đáp án `expected` hoặc danh sách đầy đủ `relevant_ids`. E1 xếp theo CLIP, E2 lọc SQL mở rộng và dùng điểm chất lượng sẵn có, E3 lọc theo parser cũ rồi xếp theo CLIP, E4 lọc mở rộng rồi xếp theo CLIP. Cả bốn dùng cùng tập track đầu vào, cùng câu và đáp án. E3/E4 dùng toàn văn để so sánh có kiểm soát. Ứng dụng thực chỉ cần CLIP khi có mô tả mở. Lô không có đồng hồ sự kiện tuyệt đối, nên lọc giờ và camera kiểm tra riêng bằng test.
- Chỉ sau xếp hạng mới bỏ các track chưa ghép và mẫu chưa đủ nhãn để kết luận liên quan (`unjudged`). Mẫu liên quan bị bỏ sót vẫn nằm trong mẫu số recall. P@5/10 chia cho 5/10, R@5/10 chia cho số đáp án chuẩn, MRR và mAP lấy trung bình trên truy vấn có đáp án. Ghi riêng số câu hợp lệ. Kết quả phản ánh phần đã được đánh giá.
- Các ngưỡng hiện tại đặt theo quy tắc, không tối ưu bằng nhãn. Nếu hiệu chỉnh sau này, tách trước theo phương tiện, giữ toàn bộ khung của cùng xe trong cùng nhóm và loại trùng xuyên video. Khóa ngưỡng và truy vấn trước khi chấm trên phần kiểm thử.

## Đo hiệu năng

Dùng lệnh `predict.py` ở trên, thay `--colors` bằng `--repeat 3 --videos camera1_offline_1 camera2_offline_1` và đổi thư mục đầu ra cho mỗi bản. Để đo bản gốc, trỏ ba mount mã nguồn `trafficlens`, `aifix`, `dualbranch` vào bản trích từ `dda8d74f`, giữ nguyên bộ đo hiện tại. `run.json` chứa từng lượt, `tracks.json` chứa dự đoán lượt cuối.

Kết quả đo cục bộ trên CPU giới hạn 2 lõi, RAM container 4 GiB, mỗi lượt 40 khung lấy ở 1 FPS. Đo đọc, thu phóng, mã hóa JPEG, AI và tổng hợp track sau khởi động nóng. Không tính tải model, xử lý truy vấn, giải mã video gốc, mạng, DB và giao diện. CPU tính theo thời gian CPU tiến trình, 100% là một lõi. RAM là đỉnh RSS của tiến trình kể từ khi khởi động.

| Trung vị 3 lượt | Trước | Sau |
|---|---:|---:|
| Thời gian (giây) | 171,02 | 238,35 |
| Khoảng thời gian (giây) | 162,48–230,91 | 144,20–249,61 |
| CPU (giây) | 316,62 | 430,65 |
| CPU (%) | 185,13 | 180,68 |
| RAM đỉnh (MiB) | 1.534,41 | 1.531,95 |
| Khung xử lý/giây | 0,234 | 0,168 |

Thời gian tăng khoảng 39% ở trung vị. Dao động lớn, các dịch vụ Offline đang chạy nền ở lần đo sau. Chưa thể quy toàn bộ chênh lệch cho nhánh người. Log cục bộ nằm trong `performance_logs/attr-before` và `performance_logs/attr-final`.

Lượt cuối có 101 track, gồm 49 xe máy. Có 6 track xe máy xác định được số người, 5 có vai trò người lái. Cả 6 người đều chưa rõ màu áo và trạng thái mũ. Lượt chẩn đoán `attr-color-check` ghi 81 lần liên kết người, chỉ 1 quan sát áo được cả HSV và CLIP đồng ý. Đây là số đầu ra thô trên hai video. Chưa thể kết luận chất lượng hoặc độ phủ trên 329 mẫu khi CSV cuối chưa có nhãn.
