# TrafficLens · Gán nhãn UA-DETRAC

Xe máy, xe đạp và loại **Khác** hỗ trợ 1–6 người. Chọn số người để hiện các ô màu áo
và mũ riêng. Người 1 là người lái, những người tiếp theo là hành khách.
Mục mũ có **Không đội mũ**. Màu áo và mũ đã lưu từ trước thuộc người 1.
Các cột mới trong CSV là shirt_color_2, helmet_color_2… đến người 6.
Ứng dụng vẫn nhập được CSV có bộ cột cũ trong cùng lô.
Với loại Khác, chỉ điền thuộc tính người khi áp dụng; có thể bỏ trống nếu không áp dụng.

Lô hiện tại có **12 video và 329 mẫu**. Ngoài 279 mẫu UA-DETRAC, đã bổ sung
30 mẫu xe máy từ `camera1_offline_1.mp4` và 20 mẫu xe máy từ
`camera2_offline_1.mp4`, lấy từ kho lưu trữ của database TrafficLens.
Hai video bổ sung chỉ lấy xe máy, đã loại ứng viên xe đạp khi kiểm tra ảnh.
Các thuộc tính khó đọc có thể dùng giá trị Không xác định.
Tiến độ của lô cũ được giữ khi chuyển sang lô mới.
Hai video này có 30 FPS. Timestamp được tính theo FPS thực tế của từng video.
Giao diện có khung ở các frame tracking đã lưu, các frame còn lại có thể không có khung.
Track `m224` bị gộp nhầm đã tách thành ba mẫu tại frame 177, 217 và 275.
Mỗi mẫu này chỉ giữ ảnh và khung của chính nó. Mẫu 177 giữ mã và nhãn đã nhập;
hai mẫu mới bắt đầu ở Chưa xử lý, không sao chép thuộc tính từ xe ở frame 177.

Để chia sẻ lô mới, dùng gói `exports/TrafficLens-B-329samples.zip`.
Các CSV xuất trước khi tách m224 có mã lô cũ, cần xuất lại từ ứng dụng.
Người B bắt đầu với toàn bộ thuộc tính trống, trạng thái Chưa xử lý;
CSV của B cũng để trống các thuộc tính chưa nhập. Ảnh và khung mẫu giữ để xác định xe.
Nhãn và tiến độ của A được giữ nguyên. B tự điền và lưu kết quả riêng.

Nếu cần chuẩn bị lại hai video offline, đặt MP4 tại `work/offline/`, chạy
`import_offline.py --out work/offline-new` rồi kiểm tra `additions.json`
và ảnh trước khi dùng `append_batch.py --additions work/offline-new`.
Dừng ứng dụng trước khi nối lô. Công cụ nối lô sao lưu batch và SQLite tại
`work/backups/` rồi chuyển nguyên các nhãn cũ sang mã lô mới.
Hai video bổ sung chỉ nhận mẫu xe máy; các thuộc tính chưa xác định cần được kiểm tra theo ảnh.

Ứng dụng cục bộ cho hai người. Máy gán nhãn chỉ cần Windows, Python 3.11 hoặc 3.12 và trình duyệt. Máy chuẩn bị dữ liệu cần thêm OpenCV, PyTorch và Ultralytics. Không cần dịch vụ TrafficLens, Kafka, Spark, khóa API hay máy chủ chung.

## Mở ngay

### Tải gói 329 mẫu cho người B

Mở [TrafficLens-B-329samples.zip](exports/TrafficLens-B-329samples.zip) trên GitHub
rồi bấm **Download raw** để tải gói khoảng 975 MiB. Gói được lưu bằng Git LFS,
gồm ứng dụng, hướng dẫn, 329 mẫu và toàn bộ ảnh của 12 video; không chứa kết quả
gán nhãn của A. Mã lô bắt đầu bằng **a8c95b3a**.

1. Cài Python 3.11 hoặc 3.12 trên Windows, giải nén ZIP rồi chạy `run.cmd`.
   Lần đầu cần Internet để tự cài thư viện.
2. Mở <http://127.0.0.1:8765>, chọn **B** và đọc `guideline.md` trong gói.
3. Xem ảnh, điền thuộc tính rồi bấm **Hoàn thành** cho từng mẫu. Không nhìn rõ
   thì chọn **Không xác định**. Kết quả tự lưu trong thư mục đã giải nén.
4. Khi không còn mẫu chưa xử lý hoặc cần xem lại, xuất `annotations_B.csv`
   và gửi lại người tổng hợp. Giữ nguyên `data/batch.json` và thư mục ảnh.

Nếu đã clone repo, cài Git LFS rồi chạy tại thư mục gốc để tải gói:

```powershell
git lfs install
git lfs pull --include="tools/annotation/exports/TrafficLens-B-329samples.zip"
```

### Mở trên máy đã có dữ liệu

Tại thư mục gốc repo, chạy trong PowerShell:

```powershell
.\tools\annotation\run.cmd
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765). Máy B giải nén gói chia sẻ rồi chạy `.\run.cmd` ngay trong thư mục giải nén. Lần đầu script tự tạo môi trường riêng và cài `requirements.txt` nếu thiếu, khi đó cần mạng. Nếu không có lệnh `py`, tạo môi trường bằng `python -m venv .venv` trước. Dừng bằng Ctrl+C. Nếu cổng bận, dùng `.\run.cmd --port 8766`.

Các lệnh còn lại chạy trong **tools/annotation**. Gói dữ liệu dùng ngay nằm ở `data/batch.json` và `data/images/`. Ảnh đã giải nén, nhãn, môi trường và kết quả nằm ngoài Git. Gói `exports/TrafficLens-B-329samples.zip` được lưu bằng Git LFS; sau khi clone, giải nén gói vào một thư mục riêng rồi chạy `run.cmd` trong thư mục đó, hoặc chạy bước chuẩn bị nếu cần tạo lô mới.

## Làm việc trên hai máy

1. Đọc [quy ước](guideline.md). Nếu thấy xe bị thiếu, trên máy chuẩn bị chọn video, nhập số frame, bấm **+ Thêm xe** và kéo khung. Kiểm tra không trùng xe ở các frame khác. Chỉ thêm trước khi chia lô và khi chưa có ai bắt đầu duyệt. Thêm xe làm thay đổi mã lô. Khung vẽ lại trong quá trình gán nhãn chỉ ảnh hưởng bản cá nhân.
2. Gửi riêng gói `exports/TrafficLens-B.zip` cho B theo điều kiện sử dụng dữ liệu của dự án. Nếu đã thêm xe hoặc đổi lô, tạo gói mới bằng `.\.venv\Scripts\python.exe share.py --out exports\lo-moi.zip`. Script không ghi đè ZIP và không đóng gói SQLite, CSV hay model. Đối chiếu 8 ký tự mã lô trên hai dashboard. Không chạy lấy mẫu lại trên máy B.
3. Mỗi người chọn A hoặc B tương ứng. Kết quả hiện tại của A được giữ nguyên; thuộc tính của B để trống để tự gán nhãn. Mỗi người có tiến độ riêng. Chọn **Bắt đầu** hoặc mở một video. Ứng dụng chạy local cho người dùng tin cậy, bộ chọn A/B không phải cơ chế xác thực.
4. Nếu đúng, nhấn **→** hoặc **Enter** để sang mẫu tiếp theo. Nếu sai, chỉnh trực tiếp. Mỗi thay đổi tự lưu vào `work/labels.sqlite`. Bấm **←** để quay lại. **S** đánh dấu cần xem lại. Để xác nhận một mẫu, bấm nút **Hoàn thành** bên dưới các thuộc tính; ứng dụng lưu trạng thái và giữ nguyên mẫu đang mở. Ô **Lọc danh sách** phía trên chỉ lọc mẫu, không thay đổi trạng thái. Để gỡ dấu xem lại, chọn đúng người, vào **Tổng quan → Cần xem lại → Mở danh sách**, rồi bấm **Hoàn thành**, **Bỏ xem lại** hoặc **S**. Với Bỏ xem lại, đủ khung và loại xe thì chuyển sang Hoàn thành; thiếu thông tin thì về Chưa xử lý. Chỉnh nhãn hoặc chuyển mẫu không tự gỡ dấu xem lại. Nhấp ảnh để phóng to, Esc để đóng. Dùng **[** và **]** để lùi hoặc tiến frame. Chọn **Về #** để chỉnh khung ở frame đại diện.
5. B xuất `annotations_B.csv`. Trên máy tổng hợp đang có kết quả A, chọn B rồi **Nhập CSV B**. Có thể nhập cả hai CSV vào một bản sao trống. CSV gồm cả mẫu chưa xem với thuộc tính trống và trạng thái pending, cùng mẫu Chưa xử lý đang chỉnh dở. Khi nhập, ứng dụng bỏ qua dòng pending còn nguyên giá trị khởi đầu của đúng người và giữ các chỉnh sửa ở dòng pending khác. Giữ nguyên UTF-8, tên cột, ID, tọa độ và mã lô. Nhập lặp dữ liệu giống nhau được phép. Sai mã lô, trùng dòng hoặc ghi đè nhãn khác sẽ hủy cả lần nhập.
6. **Đối chiếu** mở khi cả hai hoàn thành toàn bộ lô. Có thể lọc bất đồng theo thuộc tính, chọn A/B từng ô, nhập giá trị khác, vẽ khung và ghi lý do. Lần lưu phân xử đầu tiên khóa nhãn gốc. Khi hết mẫu chờ xử lý, tải ZIP **8 CSV**. Nhãn cuối loại các mẫu bị bác bỏ hoặc chưa giải quyết.

Cả hai dùng chung ảnh và khung mẫu, lưu kết quả riêng. Chỉ số được tính trên nhãn hai người đã duyệt trước phân xử.

Không sửa batch.json trong quá trình làm việc. Mã lô được tính từ toàn bộ nội dung tệp đó. Sao lưu SQLite cùng đúng gói dữ liệu khi đã tắt ứng dụng. Đổi lô có thể dùng `.\run.cmd --data data2 --db work\lo2.sqlite`.

## Chuẩn bị lại trên máy có repo

Chỉ thực hiện nếu cần thay đổi danh sách, seed hoặc số mẫu. Lô hiện tại có 10 video, 9.913 frame, tối đa 30 mẫu mỗi video, seed 42. MVI_20032 có 9 track XML. Tổng cộng 279 mẫu. Danh sách trong `videos.json` phải có đúng 10 mã khác nhau. Giữ ba mã của `backend/config/dataset.detrac.yaml`. MVI_20051 bổ sung góc đường gần bến xe, MVI_39821 là cảnh đêm còn sáng, MVI_40131, MVI_40204 và MVI_40711 có trời nhiều mây, đường chia làn và giao lộ. MVI_40902 và MVI_63562 có mưa, góc ngang và chéo.

- Dùng ảnh gốc và XML từ [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac). Dữ liệu trên máy này được trích chọn từ [bản lưu UA-DETRAC trên Kaggle](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig). Khi sử dụng cho nghiên cứu, trích dẫn Longyin Wen và cộng sự, *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, CVIU 2020.
- Mỗi thư mục `work/raw/MVI_12345/` chứa `MVI_12345.xml` và `img00001.jpg`, `img00002.jpg`… Gốc mặc định dự phòng là `../../backend/data/raw/detrac/`. Có thể chỉ định `--raw D:\UA\raw` và `--config videos.json` cho các bước. Chỉ dùng dữ liệu UA-DETRAC. Thư mục đầu ra phải mới.
- Để dùng GPU, cài PyTorch có CUDA phù hợp máy trước khi cài phần chuẩn bị. Công cụ tự chọn GPU nếu PyTorch thấy CUDA, nếu không dùng CPU. Cần trọng số cục bộ `../../backend/data/validation-yolov8n.pt` hoặc chỉ định `--weights` cho hai bước tracking. Chỉ dùng trọng số tin cậy.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-prep.txt
.\.venv\Scripts\python.exe detect.py --out work\tracks2 --stride 3 --size 640
.\.venv\Scripts\python.exe refine.py --out work\tracks2
.\.venv\Scripts\python.exe prepare.py --tracks work\tracks2 --count 30 --seed 42 --out data2
.\run.cmd --data data2 --db work\lo2.sqlite
```

`detect.py` quét toàn bộ 10 chuỗi theo bước frame, YOLO lớp 3 và ByteTrack riêng từng video. Đặt `--stride 1` để quét dày hơn. `refine.py` bổ sung lượt quét lề đường cho các vùng nhỏ trong `regions.json`, mỗi vùng có [trái, trên, phải, dưới, frame đầu, frame cuối]. Không có vùng phù hợp thì video vẫn có kết quả lượt toàn cảnh. Dùng thư mục tracking mới cho mỗi lượt để tránh dùng lại vùng cũ.

`prepare.py` lọc track quá ngắn, đối chiếu IoU với XML, ghép các đoạn trùng hoặc liền nhau và ưu tiên lấy xe máy cùng đại diện từng loại XML. Ảnh đại diện được xếp theo độ nét Laplacian, diện tích, che khuất, cắt biên và chất lượng khung. Giữ tối đa ba ảnh cách nhau ít nhất 5 frame. Mỗi mẫu có ID ổn định theo video và track. Bản gốc không bị sửa. Để lấy mẫu lại từ **đúng kết quả tracking trên máy này**, dùng `prepare.py --tracks work/tracks --review work/review.json --out data2`. Tệp review chứa danh sách mã track loại bỏ và các nhóm nối thủ công, chỉ áp dụng cho lượt tracking đã kiểm tra đó.

Thông tin người lái khó đọc có thể để Không xác định. Chuẩn bị một lô mới sẽ để các thuộc tính trống. Phần theo dõi xe máy dùng YOLO. Số xe máy là số track ứng viên sau lọc, có thể sót xe hoặc nhầm xe đạp, cần được kiểm tra theo ảnh.

## CSV và chỉ số

Ngoài nút tải trên giao diện, người tổng hợp có thể xuất vào thư mục **mới** bằng `.\.venv\Scripts\python.exe export.py --out exports\dot1`. Có thể truyền cùng `--data` và `--db` như khi mở ứng dụng.

| Tệp | Nội dung |
|---|---|
| samples.csv | ID, video, track, frame, thời gian, khung, ảnh đại diện và giá trị ban đầu |
| annotations_A.csv, annotations_B.csv | Kết quả từng người, gồm cả trạng thái xem lại và loại |
| disagreements.csv | Một dòng cho mỗi trường khác nhau, kể cả trống so với có nhãn |
| adjudication.csv | Quyết định và lý do |
| final_annotations.csv | Mẫu hợp lệ đã đồng thuận hoặc đã phân xử |
| agreement_metrics.csv | Đồng thuận A và B trước phân xử |
| dataset_statistics.csv | Tổng track XML, xe máy phát hiện, cơ cấu mẫu, tiến độ, xe máy do từng người xác nhận và số cuối theo video |

Tọa độ là [x1,y1,x2,y2] theo pixel. Timestamp bằng (frame_id − 1)/25 giây. Thống kê loại ban đầu gộp van vào car. Hướng dùng mã ltr, rtl, up, down theo TrafficLens. Tính tỷ lệ khớp chính xác và Cohen κ trên cặp hoàn thành, cùng có giá trị xác định. Thuộc tính người chỉ tính khi hai bên đều có giá trị xác định. Số người dùng thêm κ có trọng số tuyến tính. So khung chỉ khi cả hai đã thay đổi khung gốc, báo cả tỷ lệ trùng tuyệt đối và IoU trung bình. Không có cặp hoặc κ không xác định thì để trống. Mẫu bị loại chỉ tham gia so sánh trạng thái. Các file đối chiếu và kết quả cuối còn trống trước khi cả hai hoàn tất.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest -v
```

Trên máy phát triển có Node.js, chạy thêm `node --test test_ui.cjs` để kiểm tra nút xem lại và luồng lưu ở giao diện.

Kiểm thử dùng SQLite và lô tạm. Gói máy B chỉ chứa ứng dụng, hướng dẫn và lô ảnh dùng chung. Các lệnh chuẩn bị, tạo ZIP, kiểm thử và xuất bằng CLI chạy trên máy có mã nguồn đầy đủ.
