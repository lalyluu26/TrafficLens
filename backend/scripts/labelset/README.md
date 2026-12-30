# Dựng lại tập nhãn từ CSV (`labelset`)

Dành cho máy có file CSV xuất từ [tools/annotation](../../../tools/annotation/README.md) nhưng không có gói `data/` đi kèm. CSV đã ghi video, frame, khung và nhãn của từng mẫu, nên chỉ cần thêm ảnh gốc UA-DETRAC là dựng lại được. Không sửa file nào của `tools/annotation`.

```bash
python -X utf8 backend/scripts/labelset/fetch_detrac.py        # một lần: tải các chuỗi còn thiếu (khoảng 530 MB nếu thiếu 7 chuỗi)
backend/.venv/Scripts/python -X utf8 backend/scripts/labelset/rebuild.py --labels annotations_A.csv
```

Ảnh tải từ bản lưu Kaggle mà README của công cụ đã nêu. Khi dùng cho nghiên cứu, trích dẫn UA-DETRAC như README đó ghi.

## Kết quả

Nằm trong `tools/annotation/work/nhan_A/` (git bỏ qua):

| | |
|---|---|
| `labels.csv` | Mỗi mẫu đã hoàn thành một dòng, đủ thuộc tính, kèm tên ảnh cắt |
| `crops/` | Ảnh cắt theo khung, nới 6 % như TrafficLens |
| `data/`, `labels.sqlite` | Gói mở được bằng công cụ gán nhãn |
| `report.json` | Đã dựng gì, khác gì, thiếu gì |

Mở bằng công cụ, trong PowerShell tại `tools\annotation`:

```powershell
.\run.cmd --data work\nhan_A\data --db work\nhan_A\labels.sqlite
```

## Lượt ngày 30/12/2026 với `annotations_A (1).csv`

- Dựng được **279/329 mẫu**: 275 mẫu hoàn thành (238 ô tô, 22 xe buýt, 10 xe máy, 3 xe tải, 1 xe đạp, 1 loại khác) và 4 mẫu bị loại.
- **Kiểm tra:** script chọn lại ảnh đại diện bằng chính hàm của công cụ. 267 mẫu có trong XML đều ra đúng frame và đúng khung ghi trong CSV; 12 xe máy không có trong XML thì lấy thẳng từ CSV. Không nhãn nào bị đổi.
- **Thiếu 50 mẫu xe máy** của `camera1_offline_1` (30) và `camera2_offline_1` (20) vì không có video. Đặt hai file MP4 vào `tools/annotation/work/offline/`, đổi tên thư mục `nhan_A` cũ rồi chạy lại `rebuild.py`.

## Lưu ý

- **Mã lô khác bản gốc** (`8d551eb77a010cbabc64` thay cho `a8c95b3a104cddba37a1`), vì mã được tính từ toàn bộ nội dung `batch.json`. CSV của người B làm trên gói gốc không nhập thẳng vào gói này được. Khi có gói gốc thì nên dùng gói gốc.
- Người B còn trống. Chỉ số đồng thuận cần một người thứ hai gán độc lập, không xem nhãn của A.
- Tập này gần như toàn ô tô ở Trung Quốc; 3 xe tải và 10 xe máy là quá ít để đánh giá hai loại đó.

Test: `cd backend && .venv/Scripts/python.exe -m pytest scripts/labelset/tests -q`
