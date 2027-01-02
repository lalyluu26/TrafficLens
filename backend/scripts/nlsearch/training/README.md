# Cách train phần tìm xe tải và mô tả tự do

Tài liệu này ghi lại lượt train ngày 31/12/2026: dữ liệu, cách train, kết quả và lệnh chạy lại. Mọi số đều do các script trong thư mục này in ra (`types_report.json`, `text_report.json`).

## Kết quả

| Phần train | Đo trên dữ liệu không dùng để train | Trước | Sau | Trạng thái |
|---|---|---:|---:|---|
| **Mô tả tự do** | Loại và màu, 24 câu, 275 ảnh, nhãn của người gán A (mAP) | 0,241 | **0,300** | Bật mặc định |
| | Kiểu thùng xe tải, 7 câu, 140 ảnh, nhãn Claude (mAP) | 0,230 | **0,269** | |
| **Loại xe** | Xe tải tìm được, 4 bộ, 332 lượt xe | 306 | **321** | Tắt mặc định, vì mất xe buýt |
| | Xe buýt tìm được, 4 bộ, 125 lượt xe | 97 | 79 | |

- Kiểu thùng xe tải: cả 7 câu đều tăng, khoảng tin cậy 95% của mức tăng là 0,017 đến 0,064. Xếp bừa đạt khoảng 0,20, nên phần này vẫn còn yếu.
- Loại và màu: khoảng tin cậy 95% là −0,004 đến 0,135, nên chưa chắc chắn là tăng. 7 trong 24 câu giảm, nặng nhất là "xe buýt màu đen" (0,646 xuống 0,410).
- Chưa chạy hai lớp mới trong Docker. Đã chạy test tự động và đo trên vector có sẵn.

## Ý tưởng

Máy dùng để train không có GPU dùng được, nên không train lại cả mạng CLIP. Các mô hình lớn giữ nguyên, chỉ train một lớp nhỏ đặt sau chúng:

| | Đầu vào | Lớp được train | Số tham số |
|---|---|---|---:|
| Mô tả tự do | Vector của câu tiếng Việt, 512 số | Ma trận M: `q' = chuẩn hoá(q + q·M)` | 262.144 |
| Loại xe | Vector CLIP của ảnh xe, 512 số | 14 câu mẫu đang dùng (sedan, box truck, coach…), được phép lệch nhẹ | 7.182 |

Vector ảnh đã lưu không đổi. Vì vậy phần mô tả tự do có tác dụng ngay với video cũ, không phải "Xử lý lại". Phần loại xe thì phải xử lý lại, vì loại xe được ghi lúc xử lý video.

## Dữ liệu train

| Nguồn | Ảnh | Nhãn | Giấy phép |
|---|---|---|---|
| [MIO-TCD, bản rút gọn 24k](https://www.kaggle.com/datasets/marinadelara/mio-tcd-24k-curated-vehicle-classification-subset), camera giao thông | 3.000: 500 mỗi loại trong 6 loại | Người gán | CC BY-NC-SA 4.0 |
| [UA-DETRAC](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig), 88 video không có trong bộ của người gán A | 848: 300 ô tô, 300 van, 195 xe buýt, 53 xe tải | Người gán | Trang Kaggle ghi "Unknown" |
| [Bộ của Khoa](https://github.com/Khoa-Nguyen-Truong/Vehicle-Re-ID-Dataset), phần `train` | 620: 250 ô tô, 250 xe máy, 112 xe tải, 8 xe buýt | Người gán, ghi trong tên file | Apache-2.0 |
| Câu mô tả (`phrases.py`) | 3.890 câu tiếng Việt ứng với 475 cụm tiếng Anh | Viết bằng mẫu câu: loại xe × màu × chi tiết | Của nhóm |

- UA-DETRAC gọi xe tải là `others`. Cả 53 ảnh đã được xem lại và đều là xe tải.
- Vì MIO-TCD cấm dùng thương mại, file `types.npz` cũng chỉ nên dùng cho học tập. `text.npz` không học từ ảnh nào.

**Dữ liệu kiểm tra, không dùng để train hay chọn cấu hình:** ba camera có xe tải (nhãn Claude), phần `test` của bộ Khoa (nhãn người), Ga An Phú và Thảo Điền (nhãn Claude), 275 mẫu của người gán A. Nhãn của Claude cần người duyệt lại.

## Cách train

### 1. Mô tả tự do (`train_text.py`)

Ứng dụng so câu tiếng Việt với ảnh bằng bộ mã hoá chữ đa ngữ. Bộ này hiểu tiếng Việt về xe chưa sát. Ma trận M kéo câu tiếng Việt về gần chỗ mà bộ mã hoá chữ gốc của CLIP đặt bản dịch tiếng Anh.

- **Hàm mất mát, mục tiêu "nghĩa":** cross-entropy khi chọn đúng bản dịch trong 475 cụm (hệ số nhân độ giống 50) + 5 × (1 − độ giống với bản dịch đúng).
- **Hàm mất mát, mục tiêu "ảnh":** câu "xe tải" phải xếp ảnh xe tải lên trên ảnh khác (hệ số nhân độ giống 100).
- **Chống học thuộc:** cộng thêm λ × tổng bình phương của M, kéo M về 0, tức là về cách cũ.
- **Tối ưu:** Adam, tốc độ học 0,001, 300 bước, mỗi bước 512 câu, seed 363.

**Chọn cấu hình:** train trên hai nguồn ảnh, chấm trên nguồn thứ ba với những tên xe chưa gặp. Lấy cấu hình có tổng "mAP ảnh + tỷ lệ đúng nghĩa" cao nhất.

| Cấu hình (λ tốt nhất của mỗi loại) | mAP ảnh, nguồn chưa thấy | Đúng nghĩa, tên xe chưa gặp |
|---|---:|---:|
| Chưa train | 0,597 | 12,4% |
| Chỉ "ảnh", λ = 0,1 | 0,624 | 12,4% |
| **Chỉ "nghĩa", λ = 0,01 (được chọn)** | 0,601 | **74,6%** |
| Cả hai, λ = 0,003 | 0,612 | 69,9% |

Bản cuối train lại với toàn bộ câu. Những câu dùng để kiểm tra không có trong tập train, nhưng có câu gần giống (ví dụ "tìm xe tải thùng kín"). Vì vậy điểm kiểm tra cho biết mô hình chạy thế nào với **ảnh** mới, còn cột "đúng nghĩa" ở trên cho biết với **tên xe** mới.

**Kiểm tra thêm** (`check_text.py`):

- Ngưỡng 0,18 của ứng dụng vẫn giữ 271/272 ảnh đúng về loại và màu, 194/194 về kiểu thùng.
- 20 câu không nói về loại xe và không có trong tập train ("người đội nón lá", "đèn giao thông"…): tìm đúng bản dịch 17/20 câu, trước là 12/20.

### 2. Loại xe (`train_types.py`)

Đã thử bốn lượt. Hai lượt đầu hỏng và được giữ lại ở đây vì chúng cho thấy vì sao phải chọn cấu hình trên camera lạ.

| Lượt | Cách train | Cách chọn cấu hình | Kết quả |
|---|---|---|---|
| 1 | Hồi quy logistic tự do, MIO-TCD + UA-DETRAC | Ảnh giữ lại của cùng nguồn | Xe tải ở hai ga giảm từ 68 xuống 61 trên 77 |
| 2 | Như trên, thêm bộ Khoa | Như trên | Giảm tiếp: hai ga 58/77, bộ Khoa 21/26 (trước 26/26) |
| 3 | Như lượt 2 | Bỏ hẳn một nguồn ra để chấm | Không cấu hình nào hơn cách cũ (0,887) |
| **4** | Xuất phát từ câu mẫu đang dùng, chỉ cho lệch nhẹ | Như lượt 3 | 0,894, hơn cách cũ rất ít. Được lưu lại |

Lượt 4: cross-entropy trên ba nhóm ô tô / xe tải / xe buýt + λ × bình phương độ lệch so với câu mẫu, λ = 0,0001, tối ưu bằng L-BFGS tối đa 150 bước. Các loại có trọng số bằng nhau. Xe van và bán tải không tham gia train, vì không thuộc hẳn nhóm nào.

Kết quả lượt 4, mỗi xe tính một lần ở mỗi camera, gộp bốn bộ kiểm tra:

| | Tìm được, trước | Tìm được, sau | Gọi đúng, trước | Gọi đúng, sau |
|---|---:|---:|---:|---:|
| Xe tải | 306/332 (92%) | **321/332 (97%)** | 306/364 (84%) | 321/405 (79%) |
| Xe buýt | 97/125 (78%) | 79/125 (63%) | 97/159 (61%) | **79/84 (94%)** |
| Ô tô | 506/581 (87%) | **528/581 (91%)** | 506/515 (98%) | 528/549 (96%) |

- "Gọi đúng" là tỷ lệ đúng trong số xe được gọi bằng loại đó, không tính xe van.
- Xe van bị gọi là xe tải nhiều hơn: 82/112, trước là 55/112.
- **Vì đây là đánh đổi chứ không phải tiến bộ rõ ràng, phần này tắt mặc định.** Nên bật khi mục tiêu là không bỏ sót xe tải.

## Bật và tắt

Chỉ áp dụng cho stack có `docker-compose.nlsearch.yml`. `npm run dev:offline` không đổi.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TL_NLSEARCH_TRAINED_TEXT` | `true` | Dùng ma trận M cho câu mô tả |
| `TL_NLSEARCH_TRAINED_TYPES` | `false` | Dùng câu mẫu đã chỉnh cho loại xe. Cần "Xử lý lại" video |

Hai file đã train nằm trong `../nlsearch_overlay/trained/` (khoảng 0,5 MB). Xoá file nào thì phần đó trở về cách cũ.

## Chạy lại

Cần Python có `torch`, `transformers`, `scikit-learn`, `opencv-python`. Chạy từ thư mục gốc repo. Không cần GPU: máy i5-12450H mất khoảng 20–25 phút tính vector và 10 phút train.

```bash
mkdir -p backend/data/train/nlsearch/miotcd
curl -L -o backend/data/train/nlsearch/miotcd/mio24k.zip https://www.kaggle.com/api/v1/datasets/download/marinadelara/mio-tcd-24k-curated-vehicle-classification-subset
git clone https://github.com/Khoa-Nguyen-Truong/Vehicle-Re-ID-Dataset backend/data/eval/khoa_reid/src

T=backend/scripts/nlsearch/training
python -X utf8 $T/detrac_crops.py                    # chỉ tải các khung hình cần dùng
python -X utf8 $T/embed.py miotcd --per-class 500    # dừng giữa chừng thì chạy lại lệnh cũ để tiếp tục
python -X utf8 $T/embed.py detrac
python -X utf8 $T/embed.py khoa
python -X utf8 $T/phrases.py                         # tải mô hình chữ đa ngữ ở lần đầu, khoảng 540 MB
python -X utf8 $T/train_text.py
python -X utf8 $T/check_text.py
python -X utf8 $T/train_types.py
```

`train_types.py` đã được chạy hai lần và cho đúng cùng một file. Bước đo cuối cần các bộ kiểm tra trong `backend/data/eval/`, chỉ có trên máy đã đo; cách tạo xem [README của overlay](../README.md).

## Muốn tốt hơn thì làm gì

1. **Gán nhãn kiểu thùng xe tải trên camera Việt Nam** (thùng kín, mui bạt, lửng, ben, bồn, container, đầu kéo). Hiện chưa có ảnh nào có nhãn này do người gán, nên mô hình chỉ học được từ chữ. Đây là chỗ thiếu lớn nhất.
2. **Thêm ảnh xe buýt nhỏ và xe van ở Việt Nam.** Bộ Khoa chỉ có 8 ảnh xe buýt để train, và nhầm lẫn nhiều nhất nằm giữa van, xe buýt nhỏ và xe tải.
3. **Fine-tune cả mạng CLIP bằng GPU** khi đã có hai loại nhãn trên. Làm trước khi có nhãn thì dễ lặp lại lỗi của lượt 1 và 2.
