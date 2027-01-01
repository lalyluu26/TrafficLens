# Dữ liệu và bằng chứng cho bộ màu 467/109

Gói bàn giao cố định từ các thí nghiệm đã lưu, gắn với runtime `segmented-467-shirt-fusion-v1`.
Có **467 mẫu train / 11 video**, **109 mẫu test / 4 video**, **100 test ghép được quỹ đạo**.
Đơn vị mẫu là xe/quỹ đạo, không phải khung hình. Train có 283 mẫu B đã xác nhận từ ba clip và
184 ô tô UA-DETRAC có nhãn phân xử. Các video test tách khỏi train nhưng đã được đánh giá nhiều lần;
thay đổi áo cuối được giữ sau khi xem điểm test, nên đây không phải holdout mới.

## Có gì trong gói?

| Tệp | Mục đích |
|---|---|
| `train.json`, `test.json`, `split.json` | Bản nhãn và split gốc, giữ nguyên byte/hash của lượt cuối. |
| `samples.csv` | 576 mẫu với split và nhãn để xem nhanh. |
| `videos.json`, `provenance.json` | Nguồn batch/video, checksum nguồn khi có và giới hạn phép đo. |
| `observations.csv` | Nối sample → ảnh/frame/box; tách `model_observation` khỏi `label_reference`. |
| `image-index.json` | Từng ảnh và SHA-256, đường dẫn tương đối từ gốc repo. |
| `images.zip` | **3548 ảnh JPG nguyên bản**, gồm 3.435 frame đã dùng trích đặc trưng và ảnh tham chiếu nhãn bổ sung. |
| `support.zip`, `support-index.json` | Batch, nhãn A/B/phân xử, geometry, features, model/config/CV, dự đoán, báo cáo và snapshot mã đánh giá. |
| `evidence/segmented/` | Điểm bộ phân đoạn: màu xe 71/107, áo 30/54, mũ 31/50. |
| `evidence/shirt-only/` | Bản được giữ: màu xe 71/107, áo **31/54**, mũ 31/50. |
| `runtime-manifest.json` | Phiên bản và hash trọng số đã đóng gói vào ứng dụng. |
| `manifest.json` | Hash/kích thước tất cả tệp phát hành, kể cả hai ZIP. |

Hai ZIP dùng Git LFS. JSON/CSV/Markdown nằm trong Git thường để xem và review trên GitHub.
Nhãn tham chiếu test, kể cả chín mẫu không ghép được, chỉ dùng đối chiếu/chấm; không dùng box GT
thay box dự đoán để trích đặc trưng kiểm thử. Một ảnh toàn cảnh có thể chứa nhiều xe; membership
train/test xác định theo sample và video. Mỗi ảnh chỉ lưu một lần trong ZIP.

`support.zip` giữ đường dẫn thí nghiệm gốc. Các file JSON/CSV gốc có thể tham chiếu đầu vào khác;
đọc manifest và phạm vi gói trước khi chạy một script lịch sử. Không đóng gói video nguồn,
mọi frame video, SQLite đang làm việc, môi trường Python hay Docker volume. Các bản export 326 mẫu
cũ trong ZIP dùng truy nguồn nhãn; gói ảnh này tập trung vào 467/109, không đủ chấm lại mọi benchmark cũ.

## Tải và kiểm tra

Chạy tại gốc repo sau khi pull code và cài Git LFS:

```powershell
git lfs pull --include="datasets/attributes-467-109/images.zip,datasets/attributes-467-109/support.zip"
python backend/scripts/attribute_eval/package_dataset.py verify --archives
```

Chỉ cần Python 3.10+ standard library để xác minh. Lệnh kiểm tra hash, ranh giới train/test,
đủ 576 mẫu/567 quỹ đạo có quan sát và tính lại toàn bộ bảng thuộc tính từ nhãn + dự đoán đã lưu,
kể cả mẫu thiếu dự đoán. `--archives` kiểm tra thêm hash từng file bên trong ZIP.
Đây là chấm lại dự đoán có sẵn, không chạy lại detector, chọn cấu hình hoặc huấn luyện.

Để khôi phục ảnh và đầu vào thí nghiệm vào đúng đường dẫn tương đối của repo:

```powershell
python backend/scripts/attribute_eval/package_dataset.py restore
```

Lệnh kiểm tra gói trước khi ghi; từ chối ghi đè file đang có nội dung khác. Sau khi khôi phục,
có thể học lại từ đặc trưng đã lưu và mã được bàn giao. Ví dụ lệnh dưới **ghi lại** model/report
của thư mục thí nghiệm đã khôi phục, vì vậy hãy dùng bản sao repo riêng nếu cần giữ nguyên bằng chứng:

```powershell
.\backend\.venv\Scripts\python.exe -X utf8 backend/scripts/attribute_eval/fit_segmented.py performance_logs/segmented-colors-467-test109
```

Khả năng tái lập học lại phụ thuộc phiên bản NumPy/OpenCV/môi trường. Để chạy lại từ video nguồn
cần thêm video, checkpoint detector và môi trường như các README đánh giá; không xem gói này là
bản sao toàn bộ máy làm việc. Ảnh UA-DETRAC giữ nguồn dataset đã dùng trong dự án;
xem `tools/annotation/README.md` về nguồn và trích dẫn. Khi chia sẻ tiếp, giữ thông tin nguồn đó.
