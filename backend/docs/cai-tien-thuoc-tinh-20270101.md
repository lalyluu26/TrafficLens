# Cải tiến thuộc tính ngày 01/01/2027

Nhãn người dùng đã duyệt được giữ làm chuẩn. Cấu hình xử lý ảnh tiếp tục dùng YOLOv8n 960, ByteTrack vòng 4, 5 FPS và ngưỡng detector 0,10.

Phần hướng đi dùng trung vị của các nhóm tâm xe ở đầu và cuối quỹ đạo để giảm ảnh hưởng của một box lệch. Ngưỡng dịch chuyển tối thiểu đổi từ 12% xuống 2% kích thước ảnh và kết hợp mức rung ước lượng từ các quan sát liên tiếp. Quy tắc chọn hướng vẫn so sánh dịch chuyển ngang chia chiều rộng với dịch chuyển dọc chia chiều cao.

Phần màu giữ mặt nạ GrabCut để loại nền tô xám khỏi phép đo HSV. Khi CLIP chưa xác định được màu, nhánh màu “khác” dùng pixel thuộc mặt nạ. Đầu ra trắng, bạc và xám tiếp tục được phân biệt riêng. Thử nghiệm dùng HSV ghi đè màu trung tính đã làm giảm số mẫu đúng nên đã được loại bỏ.

Tập phát triển cố định gồm MVI_20011, MVI_39821, MVI_40711 và camera1_offline_1. Có 615 trong 2.185 khung lấy mẫu, tương đương 28,15% khối lượng khung hình, và 119 trong 326 mẫu có nhãn.

Kết quả đối chiếu đúng cùng bốn video, cùng thứ tự xử lý và cùng cấu hình như sau.

| Thuộc tính | Bản đối chứng | Bản được giữ |
|---|---:|---:|
| Loại xe đúng | 111/119 | 111/119 |
| Màu xe đúng | 30/115 | 30/115 |
| Có màu dự đoán | 81/115 | 81/115 |
| Hướng đúng | 55/119 | 58/119 |
| Có hướng dự đoán | 101/119 | 113/119 |

Tỷ lệ đúng hướng tăng từ 46,22% lên 48,74%. Tỷ lệ có dự đoán hướng tăng từ 84,87% lên 94,96%. Trong phần đã có hướng dự đoán, tỷ lệ đúng đổi từ 54,46% xuống 51,33%. Bản sửa tăng số hướng đúng trên toàn bộ nhãn và cũng đưa ra thêm một số hướng sai. Màu chưa tăng điểm trên tập này.

GrabCut có yếu tố ngẫu nhiên. Việc lấy dự đoán đã lưu từ lượt 12 video để đối chiếu một lượt chỉ chạy bốn video làm thay đổi chuỗi trạng thái ngẫu nhiên, khiến điểm màu có thể khác dù chưa thay đổi quy tắc màu. Vì vậy lượt đối chứng đã được chạy lại đúng cùng bốn video. Các báo cáo phát triển ban đầu dùng dự đoán toàn lô làm đối chứng được giữ để truy vết, còn quyết định chấp nhận dùng báo cáo đối chiếu cùng tập bên dưới.

105 bài kiểm tra đã qua, gồm xử lý mặt nạ màu, hướng di chuyển nhỏ, box lệch, box rung, tổng hợp thuộc tính và tích hợp thuộc tính người đi xe.

[Kết quả tập phát triển đã đối chiếu cùng đầu vào](../../performance_logs/attributes-dev-20270101-r2/paired-development-report/report.json) và [kết quả từng mẫu](../../performance_logs/attributes-dev-20270101-r2/paired-development-report/samples.csv) lưu bằng chứng cho quyết định giữ bản sửa.

Lượt xử lý đủ 12 video đã hoàn tất với 2.185 khung hình. Kiểm tra độc lập xác nhận 112 file mã AI/overlay khớp bản đã khóa, công thức tỷ lệ khớp đầu ra và ghép được 310/326 mẫu.

| Thuộc tính toàn lô | Đúng / nhãn hợp lệ | Tỷ lệ đúng | Tỷ lệ có dự đoán |
|---|---:|---:|---:|
| Loại xe | 303/326 | 92,94% | 95,09% |
| Màu xe | 100/320 | 31,25% | 72,81% |
| Hướng đi | 207/325 | 63,69% | 94,77% |

### Thuộc tính người đi xe trên cùng 12 video

| Thuộc tính | Nhãn hợp lệ | Có dự đoán | Đúng | Tỷ lệ đúng | Tỷ lệ có dự đoán |
|---|---:|---:|---:|---:|---:|
| Số người trên xe | 61 xe | 24 | 24 | 39,34% | 39,34% |
| Màu áo | 67 người | 7 | 6 | 8,96% | 10,45% |
| Có đội mũ bảo hiểm hay không | 66 người | 0 | 0 | 0,00% | 0,00% |
| Màu mũ bảo hiểm | 51 người | 0 | 0 | 0,00% | 0,00% |

Số người được chấm trên 59 xe máy và 2 xe đạp, tính cả người lái. Có 6 xe chưa ghép được quỹ đạo và 31 xe đã ghép nhưng chưa xác định được số người. Trong đó, 27 xe có dưới hai khung hình quan sát người hợp lệ. Cả 24 xe có dự đoán đều được đếm đúng, gồm 23 xe một người và 1 xe hai người.

Màu áo và mũ được đối chiếu theo từng vị trí người trên xe. Trong 66 người có nhãn về đội mũ, 15 người không đội mũ nên chỉ 51 người được chấm màu mũ. Hệ thống chưa đưa ra kết luận về mũ cho các vị trí được chấm. Vì vậy không thể tính tỷ lệ đúng trong phần có dự đoán mũ. [Bảng số liệu đầy đủ](../../performance_logs/attributes-final-20270101/official-report/attributes.csv) tách riêng người lái và người ngồi sau.

### Nhận xét về hướng đi, màu xe và tìm kiếm

Hướng đúng tăng thêm 11 mẫu so với bản trước. Khi chỉ xét phần có dự đoán hướng, tỷ lệ đúng là 67,21%, thấp hơn 70,50% trước đó. Việc giảm ngưỡng làm xuất hiện thêm cả hướng đúng lẫn hướng sai. Ba mẫu có nhãn đứng yên vẫn chưa được nhận đúng.

Nếu chấp nhận trắng và bạc thay thế nhau, màu đúng là 117/320, tương đương 36,56%. Quy tắc này không thay đổi thuật toán nhận diện. Chưa giải quyết được việc phân biệt bạc với trắng và xám trên lô này.

Tìm kiếm có Precision@5 là 22,22%, Recall@5 là 20,22% và MRR là 0,5000. Hai chỉ số đầu giữ nguyên, còn MRR giảm từ 0,5556. Riêng Q12 “Xe máy đi xuống”, xe đúng đầu tiên chuyển từ vị trí 1 sang vị trí 2 trong danh sách kết quả đã đủ nhãn để chấm. Số xe đúng trong năm kết quả đầu vẫn là 4. Không thể kết luận bản sửa tốt hơn trên mọi chỉ số.

[Báo cáo toàn lô](../../performance_logs/attributes-final-20270101/official-report/bao-cao-ket-qua.md), [kết quả từng câu tìm kiếm](../../performance_logs/attributes-final-20270101/official-report/search-queries.csv) và [phép tính trắng–bạc](../../performance_logs/attributes-final-20270101/white-silver-analysis/summary.json) cung cấp số liệu cuối.

Các thay đổi đã nằm trong mã nguồn làm việc. Dịch vụ AI đang chạy chưa được khởi động lại hoặc đổi cấu hình trong lượt công việc này.
