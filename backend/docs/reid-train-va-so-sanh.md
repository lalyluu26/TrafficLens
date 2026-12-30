# Quá trình train và so sánh các mô hình tìm lại xe (ReID)

Bài toán: cho một ảnh xe chụp ở camera A, tìm lại đúng chiếc xe đó trong các ảnh chụp ở camera B.

Tài liệu gồm hai phần. Phần 1 mô tả từng mô hình được train thế nào và bằng chứng nằm ở đâu. Phần 2 so sánh các mô hình trên cùng một tập test.

## Phần 1. Quá trình train

### 1.1. Tổng quan

| Mô hình | Ai train | Dữ liệu train | Bằng chứng trong repo |
|---|---|---|---|
| ResNet50 | Mạnh, trên Kaggle | MoRe, 7.032 ảnh của 1.913 xe máy | Đầy đủ: notebook, log 240 epoch, checkpoint, kết quả |
| OSNet x1.0 | Nhóm đồ án DS200 (Phat Ma Kim và cộng sự) | VeRi-776, sau đó dữ liệu tự quay ở TP.HCM | Một phần: báo cáo và checkpoint, không có mã train và log |
| MobileNetV2 x1.0 | Nhóm đồ án DS200 | Như OSNet | Một phần, như OSNet |
| YOLOv5n (phát hiện xe) | Nhóm đồ án DS200 | Dữ liệu tự quay ở TP.HCM, 2 lớp | Gần đủ: cấu hình và log 50 epoch nằm trong checkpoint |
| CLIP ViT-B/32 | OpenAI | Cặp ảnh và chữ thu thập từ Internet | Dùng nguyên bản, nhóm không train thêm |
| Color Histogram, HOG | Không train | Không cần | Công thức tính trực tiếp từ ảnh |

**Về nguồn gốc các mô hình trong nhánh của Tài.** OSNet, MobileNetV2 và YOLOv5n được lấy từ `another project/master` (nhánh `experiment`). README và báo cáo ở đó ghi tác giả là Phat Ma Kim, Nguyen Dang Chi và Mong Thuy Duong Thi. Khi viết báo cáo nên trích dẫn nhóm này và mô tả phần việc của mình là tích hợp và đánh giá, không ghi là tự train.

### 1.2. ResNet50 của Mạnh (train trên MoRe)

Nguồn: `MoRe_Kaggle_Reproduce.ipynb` và `another project/MoRe/Results_MoRe_Kaggle_Reproduce/` trên nhánh `experiment`. Cách train làm lại theo bài báo MoRe (Figueiredo và cộng sự, WACV 2021).

**Dữ liệu.** MoRe là bộ ảnh xe máy từ 6 cặp camera giao thông. Danh sách train và test có sẵn trong bộ dữ liệu.

| | Số ảnh | Số xe |
|---|---:|---:|
| Train | 7.032 | 1.913 |
| Test | 7.109 | 1.914 |
| Xe có mặt ở cả hai tập | | 0 |

Không có xe nào vừa ở train vừa ở test, nên điểm test phản ánh khả năng nhận ra xe mô hình chưa từng thấy.

**Kiến trúc.**

1. ResNet50 khởi tạo từ trọng số ImageNet (`IMAGENET1K_V1`), bỏ lớp phân loại cũ.
2. Bước nhảy ở khối cuối giảm từ 2 xuống 1 (*last stride = 1*) để giữ nhiều chi tiết ảnh hơn.
3. Đặc trưng 2.048 số đi qua một lớp BatchNorm (*BNNeck*).
4. Lớp phân loại 1.913 lớp, mỗi xe một lớp. Lớp này chỉ dùng khi train. Khi tìm kiếm, hệ thống lấy đặc trưng sau BNNeck và so bằng độ tương đồng cosine.

**Tiền xử lý và tăng cường dữ liệu.** Ảnh được đưa về 256×256 và chuẩn hóa theo ImageNet. Mỗi phép sau được áp dụng với xác suất 50%:

- che ngẫu nhiên tối đa 3 ô 30×30 pixel
- đổi độ sáng từ 0,5 đến 1,5 lần
- lật ngang
- phóng nhẹ bằng cách cắt viền
- xoay tối đa 15°
- dịch tối đa 20%

**Giai đoạn 1, epoch 1–120: học phân biệt từng xe.**

- Mỗi batch có 16 xe × 2 ảnh. Mỗi epoch có 119 batch.
- Hàm mất mát là Cross-Entropy với *label smoothing* 0,1.

**Giai đoạn 2, thêm 120 epoch: kéo ảnh cùng xe lại gần, đẩy ảnh khác xe ra xa.**

- Mỗi batch có 6 xe, mỗi xe tối đa 2 ảnh camera A và 2 ảnh camera B. Mỗi epoch có 318 batch.
- Tổng mất mát = Cross-Entropy + 1,0 × Quadruplet (biên 0,3) + 0,001 × Center Loss.

**Tối ưu.** Adam, độ chính xác hỗn hợp 16 bit, seed 42. Cả hai giai đoạn dùng cùng một lịch tốc độ học:

| Epoch | Tốc độ học |
|---|---|
| 1–10 | tăng dần từ 3,5e-5 lên 3,5e-4 |
| 11–40 | 3,5e-4 |
| 41–70 | 3,5e-5 |
| 71–120 | 3,5e-6 |

**Diễn biến train** (trích từ `paper_quadruplet_center_history.json`):

| Giai đoạn | Epoch | Tổng mất mát | Cross-Entropy | Quadruplet | Độ chính xác trên tập train |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 7,525 | 7,525 | | 1,05% |
| 1 | 10 | 1,957 | 1,957 | | 86,84% |
| 1 | 40 | 1,448 | 1,448 | | 98,74% |
| 1 | 70 | 1,175 | 1,175 | | 100% |
| 1 | 120 | 1,156 | 1,156 | | 100% |
| 2 | 1 | 4,519 | 1,303 | 1,109 | 99,95% |
| 2 | 10 | 4,167 | 1,568 | 0,632 | 95,45% |
| 2 | 40 | 3,268 | 1,322 | 0,450 | 99,93% |
| 2 | 70 | 2,961 | 1,141 | 0,373 | 100% |
| 2 | 120 | 2,934 | 1,131 | 0,365 | 100% |

- Tổng mất mát hai giai đoạn không so trực tiếp được, vì giai đoạn 2 cộng thêm hai thành phần.
- Độ chính xác 100% là trên tập train. Con số để đánh giá mô hình là điểm trên tập test ở Phần 2.
- Giai đoạn 2 mất 98 phút. Log không ghi thời gian giai đoạn 1 và loại GPU.
- Trọng số được lưu ở epoch cuối, không chọn epoch theo điểm test.

### 1.3. OSNet và MobileNetV2 (nhóm DS200)

Nguồn: `another project/master/Ds200_report.pdf`, mục 4.1 và 4.3.

| Bước | Dữ liệu | Số epoch |
|---|---|---:|
| 1. Fine-tune | VeRi-776, bộ ảnh ô tô từ nhiều camera | 60 |
| 2. Học chuyển tiếp | Hai video tự quay ở ga An Phú và Thảo Điền, mỗi video 5–6 phút, có ô tô và xe máy | 12 |

- Tối ưu bằng Adam. Lịch tốc độ học theo Rong và cộng sự (2021).
- Hàm mất mát: Triplet Loss, biên 0,3.
- Báo cáo ghi dữ liệu tự quay chia 70% train, 20% test, 10% validation, do 3 người gán nhãn.

Kết quả nhóm DS200 tự công bố trên VeRi-776 (đo trên ô tô, không so được với Phần 2):

| Mô hình | mAP | Rank-1 |
|---|---:|---:|
| OSNet x1.0 | 60,2% | 88,2% |
| MobileNetV2 x1.0 | 62,2% | 88,4% |

**Đối chiếu với checkpoint.** Lớp phân loại của cả hai file có 62 lớp, trong khi tập train của VeRi-776 có 576 xe. Điều này phù hợp với việc file lưu lại là bản sau bước 2, học trên khoảng 62 xe tự quay.

**Chưa xác minh được:** tốc độ học cụ thể, kích thước batch, phép tăng cường dữ liệu, log mất mát, danh sách 62 xe. Repo không có mã train và log của hai mô hình này.

### 1.4. YOLOv5n (nhóm DS200)

Mô hình này phát hiện xe trong khung hình, không tham gia so sánh ReID ở Phần 2. Thông tin dưới đây đọc trực tiếp từ `backend/models/yolo_weight.pt`.

| Mục | Giá trị |
|---|---|
| Khởi tạo | `yolov5n.pt` |
| Lớp | `xe_may`, `o_to` |
| Epoch, batch, cỡ ảnh | 50, 16, 640 |
| Thư viện, ngày lưu file | Ultralytics 8.3.156, 18/06/2025 |
| Tối ưu | `auto`. Báo cáo ghi AdamW, tốc độ học 0,001667, momentum 0,9 |
| Thời gian train | khoảng 5 phút 20 giây |
| Epoch được giữ lại | 29 (điểm validation cao nhất) |

| Epoch | Mất mát khung | Mất mát lớp | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,317 | 3,363 | 0,011 | 0,859 | 0,467 | 0,288 |
| 10 | 1,143 | 0,866 | 0,902 | 0,847 | 0,896 | 0,517 |
| 20 | 1,100 | 0,723 | 0,907 | 0,920 | 0,969 | 0,601 |
| **29** | **1,048** | **0,632** | **0,904** | **0,919** | **0,972** | **0,621** |
| 40 | 1,006 | 0,587 | 0,921 | 0,892 | 0,966 | 0,612 |
| 50 | 0,962 | 0,527 | 0,914 | 0,889 | 0,965 | 0,591 |

Số ở epoch 29 gần như trùng với dòng YOLOv5 trong báo cáo DS200, nên có thể tin đây đúng là file của báo cáo đó. Các điểm này đo trên tập validation cùng nguồn với tập train, chưa cho biết mô hình chạy thế nào trên camera khác.

## Phần 2. So sánh trên cùng một tập test

### 2.1. Cách kiểm tra

Mọi phương pháp dùng chung ảnh, chung kho tìm kiếm và chung cách tính điểm:

1. Lấy một ảnh xe ở camera A làm truy vấn. Có 3.659 ảnh truy vấn.
2. So ảnh đó với toàn bộ 3.450 ảnh ở camera B, gộp cả 6 cặp camera.
3. Trả về 10 ảnh giống nhất theo độ tương đồng cosine.
4. Kiểm tra ảnh nào trong 10 ảnh đó đúng là chiếc xe cần tìm.

Tập test là `test_files.txt` của MoRe. Không mô hình nào được train trên các xe trong tập này.

### 2.2. Ý nghĩa các chỉ số

- **Rank-1:** tỷ lệ truy vấn có ảnh *đầu tiên* là đúng xe.
- **Rank-10:** tỷ lệ truy vấn có *ít nhất một* ảnh đúng trong 10 ảnh trả về.
- **Precision@k:** số ảnh đúng trong k ảnh đầu, chia cho k.
- **AP@10 của một truy vấn:** trung bình các Precision@k, *chỉ lấy tại những vị trí k có ảnh đúng*, chia cho số ảnh đúng có thể tìm được (tối đa 10).
- **mAP@10:** trung bình AP@10 của mọi truy vấn.
- **mAP toàn bộ:** tính như trên nhưng trên cả 3.450 ảnh thay vì 10. Đây là số các bài báo ReID thường công bố.

Ví dụ: xe có 2 ảnh đúng trong kho, mô hình trả về ảnh đúng ở vị trí 1 và 3.

- Precision@1 = 1/1 và Precision@3 = 2/3.
- AP@10 = (1 + 2/3) / 2 = 0,833.
- Rank-1 của truy vấn này là đúng.

**Vì sao không lấy trung bình Precision@k ở cả 10 vị trí.** Hơn một nửa số xe chỉ có 1 ảnh ở camera B. Với những xe đó, dù mô hình tìm đúng ngay ảnh đầu thì Precision@10 cũng chỉ là 1/10. Nếu lấy trung bình cả 10 vị trí, mô hình hoàn hảo trên tập này chỉ đạt 47,22%. AP chuẩn không có hạn chế đó: xếp hạng hoàn hảo thì đạt 100%.

### 2.3. Kết quả

| Phương pháp | Đã train trên | Rank-1 | Rank-5 | Rank-10 | mAP@10 | mAP toàn bộ |
|---|---|---:|---:|---:|---:|---:|
| **ResNet50** (Mạnh) | MoRe (xe máy) | **78,00%** | **91,99%** | **94,78%** | **81,15%** | **81,81%** |
| CLIP ViT-B/32 | Ảnh và chữ trên Internet | 2,95% | 6,89% | 9,48% | 3,33% | 4,36% |
| Color Histogram (HSV) | Không train | 1,97% | 5,22% | 7,00% | 2,65% | 3,43% |
| OSNet x1.0 | VeRi-776 và dữ liệu tự quay | 0,93% | 2,00% | 3,58% | 1,15% | 1,74% |
| HOG | Không train | 0,71% | 1,50% | 2,30% | 0,84% | 1,17% |
| MobileNetV2 x1.0 | VeRi-776 và dữ liệu tự quay | 0,60% | 1,78% | 2,73% | 0,87% | 1,42% |

Khoảng tin cậy 95% của Rank-1 (lấy mẫu lại theo xe, 2.000 lần):

| ResNet50 | CLIP | Color Histogram | OSNet | HOG | MobileNetV2 |
|---|---|---|---|---|---|
| 76,02–79,73 | 2,24–3,73 | 1,39–2,57 | 0,57–1,39 | 0,38–1,12 | 0,34–0,92 |

ResNet50 đứng đầu với khoảng cách rất lớn. OSNet, HOG và MobileNetV2 có khoảng tin cậy chồng lên nhau, nên không xếp hạng chắc chắn được ba phương pháp này.

Nếu lấy trung bình Precision@k ở cả 10 vị trí: ResNet50 39,59%, CLIP 1,94%, Color Histogram 1,37%, OSNet 0,59%, HOG 0,49%, MobileNetV2 0,49%. Mức cao nhất có thể là 47,22%. Thứ hạng gần như không đổi.

**Rank-1 theo từng cặp camera** (chỉ tìm trong camera B của cùng cặp):

| Cặp | Số truy vấn | Số ảnh trong kho | ResNet50 | CLIP | Histogram | OSNet | HOG | MobileNetV2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 137 | 139 | 94,9% | 11,7% | 3,6% | 14,6% | 19,7% | 11,7% |
| 02 | 55 | 63 | 83,6% | 14,5% | 16,4% | 16,4% | 1,8% | 7,3% |
| 03 | 84 | 81 | 98,8% | 33,3% | 7,1% | 4,8% | 19,0% | 22,6% |
| 04 | 1.251 | 1.152 | 80,5% | 2,5% | 3,9% | 1,4% | 0,5% | 1,0% |
| 05 | 1.394 | 1.292 | 76,1% | 2,4% | 1,4% | 1,0% | 0,3% | 0,9% |
| 06 | 738 | 723 | 82,1% | 2,6% | 3,3% | 1,2% | 0,5% | 0,9% |

Cặp 01–03 có kho ảnh nhỏ nên dễ tìm hơn. Ba cặp này cũng ít truy vấn nên số dao động nhiều.

### 2.4. Vì sao chênh lệch lớn như vậy

**Hai camera nhìn xe từ hai hướng khác nhau.** Ở cả 6 truy vấn minh họa, một camera thấy đầu xe còn camera kia thấy đuôi xe. Các phương pháp khác hay trả về xe *cùng góc nhìn, cùng nền đường* thay vì cùng chiếc xe. ResNet50 được train trên đúng loại cặp ảnh này nên học được cách nối hai góc nhìn.

**OSNet và MobileNetV2 học trên dữ liệu khác.** Chúng học chủ yếu từ ô tô trong VeRi-776, rồi thêm khoảng 62 xe tự quay. Bài báo MoRe cũng gặp hiện tượng này: cùng mô hình ResNet50 nhưng train trên bộ xe máy BPReID thì Rank-1 trên MoRe chỉ đạt 16,94%, so với 83,41% khi train trên MoRe.

Vì điểm của hai mô hình thấp bất thường, đã kiểm tra khả năng lỗi kỹ thuật:

- Toàn bộ 567 tensor của OSNet và 320 tensor của MobileNetV2 được nạp đúng, không thiếu.
- Tiền xử lý dùng nguyên lớp `ReIDEmbedder` mà TrafficLens đang chạy.
- Khi tìm xe *trong cùng camera A*, OSNet đạt Rank-1 27,9% và MobileNetV2 19,2%, cao hơn chọn ngẫu nhiên rất nhiều. ResNet50 đạt 92,7%.
- Đã thử đổi tiền xử lý trên hai cặp camera nhỏ nhất (cặp 02 và 03 gộp lại, 139 truy vấn, 144 ảnh trong kho):

| Cách xử lý ảnh đầu vào | OSNet Rank-1 | MobileNetV2 Rank-1 |
|---|---:|---:|
| RGB, 256×128 (TrafficLens đang dùng, dùng cho bảng 2.3) | 5,0% | 11,5% |
| Đảo thứ tự màu (BGR) | 5,8% | 7,2% |
| Bỏ chuẩn hóa ImageNet | 5,8% | 0,0% |
| RGB, 256×256 | 18,7% | 18,7% |

Trên cùng số ảnh này, ResNet50 đạt 90,6%, CLIP 20,9%, HOG 9,4% và Color Histogram 8,6%. Đầu vào 256×256 giúp OSNet và MobileNetV2 khá hơn nhưng vẫn rất xa ResNet50. Cách này chưa được đo trên cả tập test. Mẫu thử chỉ có 139 truy vấn nên các số dao động nhiều.

### 2.5. Kết luận rút ra được và chưa rút ra được

**Rút ra được:**

- Với câu hỏi "học trọng số để liên kết xe hay so đặc trưng màu": mô hình học trên đúng loại dữ liệu bỏ xa so màu (Rank-1 78,00% so với 1,97%).
- Có học thôi thì chưa đủ. OSNet và MobileNetV2 học trên dữ liệu khác, và với cấu hình TrafficLens đang dùng thì không hơn được histogram màu trên tập này.

**Chưa rút ra được:**

- Chưa thể nói kiến trúc ResNet50 tốt hơn OSNet hay MobileNetV2. ResNet50 được train trên MoRe còn hai mô hình kia thì không. Muốn so kiến trúc, cần train cả ba trên cùng `train_files.txt` với cùng cách train.
- Chưa biết ResNet50 chạy thế nào trên camera Việt Nam. MoRe quay ở Brazil, và điểm thường giảm mạnh khi đổi nguồn dữ liệu.
- OSNet và MobileNetV2 có thể cho điểm khác trên ô tô hoặc trên camera An Phú, Thảo Điền. Tập test này chỉ có xe máy ở Brazil.

### 2.6. Đối chiếu với kết quả trước đó của ResNet50

| Nguồn | Rank-1 | mAP |
|---|---:|---:|
| Bài báo MoRe | 83,41% | 86,38% |
| Mạnh đo trên Kaggle | 78,03% | 82,18% |
| Đo lại trong tài liệu này | 78,00% | 81,81% |

- Rank-1 lệch đúng 1 truy vấn trong 3.659. Kaggle tính bằng số thực 16 bit, lần đo này dùng 32 bit.
- mAP lệch 0,37 điểm do cách xử lý ảnh trùng. Kho camera B có 635 ảnh là bản sao y hệt của ảnh khác cùng xe. Hàm `average_precision_score` trong notebook gộp các ảnh bằng điểm thành một mức, còn ở đây Precision được tính ở từng vị trí. Dùng hàm của notebook trên đặc trưng đo lại thì ra 82,16%.
- Kết quả làm lại thấp hơn bài báo khoảng 5 điểm Rank-1. Chưa xác định được nguyên nhân.
- Có 4 truy vấn mà ảnh y hệt nằm sẵn trong kho camera B, và 2 ảnh test trùng với ảnh trong tập train. Số lượng quá nhỏ để ảnh hưởng tới kết luận.

### 2.7. Chạy lại

Chạy từ thư mục gốc repo. Cần PyTorch, torchvision, OpenCV, và `transformers` cho CLIP. Không cần GPU. Trên CPU i5-12450H, bốn mạng nơ-ron mất khoảng 50 phút.

```bash
# Lấy dữ liệu MoRe và trọng số ResNet50 từ nhánh experiment (khoảng 800 MB)
mkdir -p backend/data/eval/reid_more/src backend/data/eval/reid_more/ckpt
git -c core.autocrlf=false archive origin/experiment "another project/MoRe/MoRe - Final Version" | tar -x -C backend/data/eval/reid_more/src
git -c core.autocrlf=false archive origin/experiment "another project/MoRe/Results_MoRe_Kaggle_Reproduce/checkpoints/best_model" | tar -x -C backend/data/eval/reid_more/ckpt

python -X utf8 backend/scripts/eval/eval_reid_more.py pack-resnet
for m in hist hog clip osnet mobilenetv2 resnet50; do
  python -X utf8 backend/scripts/eval/eval_reid_more.py extract --method $m
done
python -X utf8 backend/scripts/eval/eval_reid_more.py score
python -X utf8 backend/scripts/eval/eval_reid_more.py demo --count 6
```

Xem 10 ảnh trả về cho một ảnh cụ thể ở camera A:

```bash
python -X utf8 backend/scripts/eval/eval_reid_more.py demo --probe "pair06/camA/camA_id_03417_num_007.png"
```

- Kết quả: `backend/data/eval/reid_more/results.json` và `results.csv`.
- Ảnh minh họa: `backend/data/eval/reid_more/demo/`. Viền xanh lá là đúng xe, viền đỏ là sai. Sáu truy vấn được chọn ngẫu nhiên với seed 363.
- Đo ngày 29/12/2026 trên commit `15b10dc1`, cộng với `eval_reid_more.py` chưa commit.
- Thư mục `backend/data/` nằm ngoài Git nên ảnh và kết quả chỉ có trên máy đã chạy.
