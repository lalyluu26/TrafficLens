# Căn cứ yêu cầu SE363

Nguồn do người dùng cung cấp trong project Big Data, đối chiếu ngày 14/12/2026:

1. **Hướng dẫn đồ án môn SE363 – Phát triển ứng dụng trên nền tảng dữ liệu lớn**, 15 trang. [Google Docs](https://docs.google.com/document/d/1PjFNtfU4iyfyI7CbhjuFX_82EpXwBqTF4ISxdh17KQI)
2. **SE363_Project_Guidance_Deck.pptx**, 18 slide.

## Các yêu cầu được nêu trực tiếp

- Hướng dẫn trang 1–2: bài toán streaming, near-real-time hoặc dữ liệu liên tục cập nhật; pipeline sử dụng hợp lý Kafka, Spark Structured Streaming, storage, AI inference/service; AI workload đủ sâu; đánh giá chất lượng AI, hiệu năng (latency, throughput, processing time ở mức phù hợp) và tính hợp lý khi scale-up. Không lấy bài toán offline rồi gắn Kafka/Spark hình thức.
- Hướng dẫn trang 1 và slide 3: không đòi hạ tầng Big Data thật; demo nhỏ được chấp nhận nếu thiết kế và giải thích khả năng mở rộng khi có volume, velocity hoặc variety lớn.
- Slide 4: kiến trúc tham chiếu DATA SOURCES -> Kafka -> Spark Streaming -> AI Processing -> DATABASE -> APPLICATION; có nhánh offline training và Airflow orchestration. Đây là kiến trúc tham chiếu, không phải danh sách mọi công nghệ bắt buộc.
- Slide 5–6: AI không dừng ở classification đơn giản, YOLO đơn thuần, chatbot gọi LLM API hoặc RAG tĩnh; tăng chiều sâu bằng kỹ thuật phù hợp.
- Slide 7 và hướng dẫn trang 1: Embedded AI, Served AI hoặc kết hợp; slide giới thiệu thêm Decoupled AI cho nhóm mạnh. Không bắt buộc triển khai tất cả.
- Slide 8: AI quality (Accuracy/F1/mAP, retrieval metrics tùy bài toán), baseline/ablation, phân tích lỗi; system performance (latency, throughput, lag, stability, scale-up). Chọn metric có ý nghĩa, không áp đặt tất cả metric cho mọi đề tài.
- Slide 16: nguồn streaming có thể giả lập hợp lý; giải thích vai trò Kafka, Spark, storage và AI inference/service.
- Slide 17: proposal, data plan, architecture diagram, final demo end-to-end + model/system evaluation + discussion of scale-up.
- Hướng dẫn trang 15: AI workload đủ sâu -> streaming/Big Data pipeline hợp lý -> kiến trúc có khả năng mở rộng.

## Phân biệt yêu cầu và quyết định bảo vệ dự án

Tài liệu không ghi rõ cấm tất cả công nghệ thay Kafka/Spark, nhưng nhấn mạnh hai thành phần này xuyên suốt. Skill đặt mặc định giữ cả hai trên đường dữ liệu chính; thay thế cần xác nhận giảng viên trước. Đây là quy tắc thận trọng của skill.

Không tìm thấy quy định chung bắt buộc model cụ thể, tự training/fine-tune, database cụ thể, vector database, Airflow, Docker, framework frontend/backend, cloud, GPU hoặc số lượng nguồn tối thiểu. Thu thập/làm sạch/gán nhãn dữ liệu sớm được khuyến khích; đánh giá AI vẫn cần phương pháp đáng tin cậy.

Skill không ràng buộc tên đề tài hay chức năng nghiệp vụ cụ thể. Không thay thế các yêu cầu riêng của giảng viên, đề tài đã duyệt hoặc rubric mới nếu có.
