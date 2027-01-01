"""Format the verified single-configuration result without recalculating predictions."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--report-folder", default="official-report")
    args = parser.parse_args()
    folder = args.session / args.report_folder
    report = json.loads((folder / "report.json").read_bytes())
    audit = json.loads((folder / "verification.json").read_bytes())
    assert audit["passed"] and report["configurationCount"] == 1
    def pct(value):
        return "—" if value is None else f"{value*100:.2f}%"
    names = dict(vehicle_type="Loại xe", color="Màu xe", direction="Hướng đi")
    run = report["run"]
    env = run["inferenceEnvironment"]
    detector = Path(env["TL_DETECTOR_WEIGHTS"]).stem
    size = env["TL_AIFIX_DETECTOR_IMGSZ"]
    confidence = env["TL_DETECTOR_CONFIDENCE"].replace(".", ",")
    profile = report.get("profile")
    lines = ["# Kết quả kiểm thử phiên bản hiện tại", "",
             "Đánh giá một cấu hình duy nhất; không so sánh mô hình hoặc phiên bản.", "",
             "## Dữ liệu và cấu hình", "",
             f"- Lô gốc: 329 mẫu từ 12 video. Sau người dùng phân xử hết 241 bất đồng: giữ {report['samples']} mẫu, loại {329-report['samples']} mẫu.",
             f"- Dùng {detector} với kích thước đầu vào {size}, lấy mẫu {run['fps']} FPS, ngưỡng phát hiện {confidence} và bộ mã hóa {run['encoder']}.",
             f"- Dự đoán đủ 12/12 video: {report['run']['frames']} khung lấy mẫu, {report['run']['tracks']} track đầu ra; một video có thể chứa nhiều xe/người và một xe có thể bị tách track.",
             f"- Ghép được {report['matched']}/{report['samples']} mẫu ({pct(report['matched']/report['samples'])}) theo video, thời gian và IoU ≥ 0,5, ghép một–một. Không dùng nhãn màu/loại thật để chọn track.", "",
             "## Nhận diện thuộc tính", "",
             "| Thuộc tính | Nhãn hợp lệ | Đúng | Có dự đoán | Tỷ lệ đúng | Tỷ lệ có dự đoán | Đúng trong phần có dự đoán |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    summary = []
    for key, title in names.items():
        value = report["attributes"][key]
        correct = sum(counts.get(label, 0) for label, counts in value["confusion"].items())
        predicted = sum(count for counts in value["confusion"].values() for label, count in counts.items() if label not in ("missed", "unknown"))
        summary.append(dict(attribute=title, valid=value["valid"], correct=correct, predicted=predicted,
                            accuracy=value["accuracy"], coverage=value["coverage"], accuracyCovered=value["accuracyCovered"]))
        lines.append(f"| {title} | {value['valid']} | {correct} | {predicted} | {pct(value['accuracy'])} | {pct(value['coverage'])} | {pct(value['accuracyCovered'])} |")
    lines.extend(["", "Tỷ lệ đúng = số đúng / số nhãn hợp lệ. Tỷ lệ có dự đoán = số có dự đoán / số nhãn hợp lệ. "
                  "Nhãn trống hoặc không xác định không nằm trong mẫu số của thuộc tính. Mẫu chưa ghép hoặc dự đoán unknown không được tính là đúng. "
                  "Cột cuối chỉ mô tả chất lượng trên phần đã có dự đoán, không thay thế tỷ lệ đúng trên toàn bộ nhãn hợp lệ.", "",
                  "## Tìm kiếm", ""])
    search = report["search"]
    lines.extend([f"Có {search['summary']['validQueries']}/{search['summary']['totalQueries']} câu có ít nhất một đáp án chuẩn để tính trung bình.", "",
                  "| Chỉ số | Kết quả |", "|---|---:|",
                  f"| Precision@5 | {pct(search['summary']['Precision@5'])} |",
                  f"| Recall@5 | {pct(search['summary']['Recall@5'])} |",
                  f"| MRR | {search['summary']['MRR']:.4f} |", "",
                  "| Mã | Câu hỏi | Đáp án chuẩn | P@5 | R@5 | RR | Kết quả chưa có nhãn bị bỏ khi chấm |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    query_rows = []
    for qid, value in search["queries"].items():
        rr = "—" if value["rr"] is None else f"{value['rr']:.4f}"
        lines.append(f"| {qid} | {value['text']} | {value['relevant']} | {pct(value['p@5'])} | {pct(value['r@5'])} | {rr} | {value['unjudged']} |")
        query_rows.append(dict(query_id=qid, text=value["text"], relevant=value["relevant"], judgedReturned=value["returned"],
                               found=value["found"], precisionAt5=value["p@5"], recallAt5=value["r@5"], reciprocalRank=value["rr"],
                               unjudged=value["unjudged"], incompleteLabels=value["incompleteLabels"]))
    semantic = sum(bool(p.get("semanticText")) for p in report["parsedQueries"].values())
    lines.extend(["", "P@5 chia cho 5 kể cả khi trả thiếu. R@5 chia cho toàn bộ xe liên quan trong nhãn cuối, kể cả xe không ghép được với dự đoán. "
                  "RR = 1/vị trí xe đúng đầu tiên; câu có đáp án nhưng không tìm thấy xe đúng nhận 0. MRR là trung bình RR trên các câu có đáp án. "
                  "Q04, Q06 và Q07 không có đáp án chuẩn trong nhãn cuối nên không đưa vào trung bình.", "",
                  "Phạm vi: tìm kiếm ngoại tuyến trên tập mẫu có nhãn. Track chưa có nhãn hoặc chưa đủ nhãn liên quan được loại **sau** xếp hạng; "
                  "số bị loại được ghi riêng. Đây không phải Precision@5 của toàn bộ thư viện đang chạy. Tắt gộp kết quả; dùng mã lọc, ngưỡng và xếp hạng hiện tại, "
                  "SQLite và cosine chính xác cục bộ. Không đo hiệu năng PostgreSQL, ANN/Qdrant, API hoặc giao diện.", "",
                  f"Trong {len(report['parsedQueries'])} câu đã khóa, có {semantic} câu còn mô tả mở sau parser. "
                  "Bộ câu hỏi hiện tại đánh giá truy vấn thuộc tính và xếp hạng theo điểm chất lượng; chưa chứng minh chất lượng xếp hạng CLIP cho mô tả mở.", "",
                  "## Kiểm tra tính nhất quán và giới hạn ghép mẫu", "",
                  f"Kiểm tra độc lập đã qua: {audit['checkedFrozenCodeFiles']} file mã AI/overlay trùng hash đã khóa, không trùng ID dự đoán, "
                  "tọa độ chuẩn hóa trong [0,1], mốc khung dự đoán nằm trong video, nhãn đúng mốc thời gian, các cặp đã ghép đạt IoU ≥ 0,5, "
                  "công thức tỷ lệ thuộc tính và trung bình tìm kiếm khớp JSON đầu ra.", "",
                  f"Còn {report['samples']-report['matched']} mẫu chưa ghép: {audit['unmatchedReasons'].get('no_overlap_at_frozen_reference_times',0)} mẫu không đạt IoU 0,5 tại các mốc tham chiếu theo cửa sổ thời gian đã khóa; "
                  f"{audit['unmatchedReasons'].get('one_to_one_conflict',0)} mẫu có ứng viên đạt IoU nhưng không được gán do ràng buộc một–một. "
                  "Mẫu chưa ghép làm giảm tỷ lệ đúng trên toàn lô. **Chưa thể kết luận tất cả đều là xe bị bỏ sót.** "
                  "Các nguyên nhân có thể gồm thiếu vị trí tham chiếu đúng lúc, xe di chuyển giữa các khung, tách hoặc gộp nhầm xe và bỏ sót thực tế. "
                  "Không đổi FPS, ngưỡng ghép hoặc mô hình sau khi nhìn kết quả kiểm thử này.", "",
                  "## Tệp bằng chứng", "",
                  "- `report.json`: số liệu gốc, ánh xạ mẫu–track, ma trận nhầm lẫn, parser và kết quả từng câu.",
                  "- `attributes-summary.csv`, `attributes.csv`, `search-queries.csv`: bảng số liệu; các thuộc tính người đi xe nằm trong bảng đầy đủ.",
                  "- `matching-audit.csv`, `by-video.csv`, `verification.json`: kiểm tra ghép mẫu, thống kê video và hash đầu vào.",
                  "- `reviewed-labels.sqlite`: bản chụp nhãn người dùng đã duyệt tại thời điểm chấm; nhãn CSV tại `../final-export/`.", ""])
    for name, rows in [("attributes-summary.csv", summary), ("search-queries.csv", query_rows)]:
        with (folder / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    path = folder / "bao-cao-ket-qua.md"
    if profile == "bytetrack-v4-accuracy":
        lines[2:2] = ["**ByteTrack vòng 4.** Hệ thống chạy lại trên ảnh của 12 video. Các khung xe có độ tin cậy từ 0,10 đến dưới 0,25 chỉ được dùng để khôi phục xe hai bánh đã có quỹ đạo phù hợp. "
                      "Giữ nguyên bộ nhãn đã duyệt, quỹ đạo tham chiếu từ XML và 12 câu hỏi. Mỗi vị trí dự đoán được đối chiếu với khung tham chiếu gần nhất trong phạm vi nửa chu kỳ lấy mẫu cộng nửa khung hình gốc.", "",
                      "Một số cảnh cũng đã được dùng để phát triển hoặc kiểm tra bộ theo dõi. Kết quả mô tả lô này và chưa chứng minh khả năng tổng quát trên video mới.", ""]
        if report.get("branchEncoders") == []:
            lines[2:2] = ["Thư mục mô hình không có bộ mã hóa riêng cho ô tô và xe máy. Hệ thống dùng CLIP để tạo vector ảnh cho cả hai nhánh.", ""]
    elif "evaluationRepair" in report:
        lines[2:2] = ["**Bản chấm đã sửa bước đối chiếu.** Bảng điểm tại `../official-report/` được thay thế bởi bản này. "
                      "Không đổi phiên bản AI: dùng lại toàn bộ dự đoán, nhãn người dùng, câu hỏi và các ngưỡng cũ. "
                      "Bổ sung vị trí cùng xe từ XML gốc tại đúng các khung dự đoán; chỉ bổ sung cho mẫu có các khung đại diện "
                      "và khung người dùng đã duyệt khớp nguồn XML ở IoU ≥ 0,9. Các mẫu không đủ bằng chứng nguồn giữ nguyên tham chiếu cũ.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
