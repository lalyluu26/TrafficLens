"""Render existing artifacts only; does not execute cases or contact the API."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from metrics import aggregate

ROOT = Path(__file__).resolve().parent
STATUSES = ("PASS", "FAIL", "ERROR", "NOT_RUN", "MISSING_DATA", "NEEDS_MANUAL_VERIFICATION")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def display(value):
    return "N/A" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def metric_table(records):
    return ["| Chỉ số | Giá trị |", "|---|---:|"] + [f"| {key} | {display(value)} |" for key, value in aggregate(records).items()]


def generate(root=ROOT):
    latest = []
    cases = []
    batches = defaultdict(list)
    for folder in sorted(root.glob("test_[0-9][0-9]")):
        case, truth = read(folder / "test_case.json"), read(folder / "ground_truth.json")
        cases.append(case)
        history = [read(path) for path in sorted((folder / "results").glob("run_*.json"))]
        record = history[-1] if history else {"test_id": case["id"], "status": "NOT_RUN", "metrics": {}}
        latest.append(record)
        for item in history:
            batches[item["batch_id"]].append(item)
        lines = [f"# {case['id']} — {case['title']}", "", f"Tập: `{case['split']}` · Nhóm: `{case['group']}`",
                 f"Trạng thái mới nhất: **{record['status']}**", f"Ground Truth: **{truth['status']}**",
                 "", f"Đầu vào: {case['input'].get('query') or case['input'].get('image') or case['input'].get('reference_object_id')}",
                 "", "Tiêu chí: Precision ≥ 0.8 và Recall ≥ 0.8 sau đối chiếu đầy đủ; truy vấn rỗng phải trả 0 đối tượng.", "",
                 "## Chỉ số", ""] + metric_table([record])
        lines += ["", "## Minh chứng và giới hạn", "", truth["verification_notes"], ""]
        for obj in truth["objects"]:
            lines.append(f"- `{obj['object_id']}`: {obj['description']}; {obj['appearance_seconds']}s; [{obj['video']}]({case['scope']['videos'][0]['path']}); [ảnh]({obj['evidence'][0]['image']}).")
        lines += ["", "## Lịch sử chạy", "", "| Lần | Batch | Trạng thái | Thời gian ms | Lý do |", "|---|---|---|---:|---|"]
        for item in history:
            lines.append(f"| [{item['run_id']}](results/{item['run_id']}.json) | {item['batch_id']} | {item['status']} | {display(item.get('response_ms'))} | {item.get('reason', '').replace('|', '/').replace(chr(10), ' ')} |")
        if not history:
            lines.append("| N/A | N/A | NOT_RUN | N/A | Chưa chạy |")
        lines += ["", "## Phân tích lỗi", "", record.get("reason", "N/A — chưa chạy; chưa có lỗi hoặc kết quả thực tế."), "",
                  "Đối chiếu mọi ảnh kết quả với minh chứng gốc; xem raw response và request trong tệp lần chạy. Không suy diễn lỗi AI khi thiếu dữ liệu.", ""]
        (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    counts = Counter(r["status"] for r in latest)
    lines = ["# Báo cáo kiểm thử tra cứu Offline — Giai đoạn 2.3", "", f"Tổng số test: **{len(cases)}**.", "",
             "Bộ dữ liệu được chuẩn bị từ video thực tế. Không có kết quả giả định. Ground Truth chưa hoàn chỉnh không được dùng chấm chất lượng.", "",
             "| Trạng thái | Số test |", "|---|---:|"]
    lines += [f"| {status} | {counts[status]} |" for status in STATUSES]
    manual = [c["id"] for c in cases if read(root / c["id"] / "ground_truth.json")["status"] != "VERIFIED"]
    lines += ["", f"Ground Truth cần xác minh: **{len(manual)}** test: {', '.join(manual) or 'Không có'}. Đây là trạng thái đáp án, độc lập với trạng thái chạy NOT_RUN.", "",
              "## Từng test", "", "| Test | Tập | Nhóm | Đầu vào | Camera/video | Trạng thái |", "|---|---|---|---|---|---|"]
    for case, record in zip(cases, latest):
        video = case["scope"]["videos"][0]
        lines.append(f"| [{case['id']}]({case['id']}/report.md) | {case['split']} | {case['group']} | {case['input'].get('query') or case['input'].get('image') or case['input'].get('reference_object_id')} | {video['camera_id']} / {video['name']} | {record['status']} |")
    lines += ["", "## Chỉ số toàn bộ (macro average)", ""] + metric_table(latest)
    for field, title in (("split", "Theo tập"), ("group", "Theo chức năng")):
        lines += ["", f"## {title}", "", "| Nhóm | Tổng | PASS | FAIL | ERROR | NOT_RUN | Thiếu dữ liệu | Cần xác minh | Pass Rate |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in sorted({case[field] for case in cases}):
            selected = [r for c, r in zip(cases, latest) if c[field] == name]
            count = Counter(r["status"] for r in selected)
            lines.append(f"| {name} | {len(selected)} | " + " | ".join(str(count[s]) for s in STATUSES) + f" | {display(aggregate(selected)['pass_rate'])} |")
    for split in ("baseline", "extended"):
        lines += ["", f"### Chỉ số {split}", ""] + metric_table([r for c, r in zip(cases, latest) if c["split"] == split])
    lines += ["", "## So sánh các lần chạy", "", "Chỉ so sánh batch có cùng suite SHA-256, cùng danh sách test và cùng tập test đủ điều kiện chấm. Batch dở dang không so sánh ngang với batch đầy đủ.", "",
              "| Batch | Suite | Test đã lưu | Test được chấm | Pass Rate | F1 | Response Avg ms |", "|---|---|---|---:|---:|---:|"]
    for batch, records in sorted(batches.items()):
        metrics = aggregate(records)
        lines.append(f"| {batch} | {records[0]['suite_sha256'][:12]} | {', '.join(r['test_id'] for r in records)} | {', '.join(r['test_id'] for r in records if r['status'] in ('PASS', 'FAIL')) or 'N/A'} | {display(metrics['pass_rate'])} | {display(metrics['f1'])} | {display(metrics['response_avg_ms'])} |")
    if not batches:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines += ["", "### Chênh lệch trên cùng tập đủ điều kiện", "", "| Batch trước → sau | Δ Pass Rate | Δ F1 | Δ Response Avg ms |", "|---|---:|---:|---:|"]
    comparable = {}
    comparisons = 0
    for batch, records in sorted(batches.items()):
        selected = tuple(sorted(records[0].get("selected_test_ids", [])))
        actual = tuple(sorted(r["test_id"] for r in records))
        eligible = tuple(sorted(r["test_id"] for r in records if r["status"] in ("PASS", "FAIL")))
        timed = tuple(sorted(r["test_id"] for r in records if r.get("search_completed") and r.get("response_ms") is not None))
        if not selected or actual != selected or not eligible:
            continue
        key = (records[0]["suite_sha256"], selected, eligible, timed)
        current = aggregate(records)
        if key in comparable:
            old_batch, old = comparable[key]
            delta = lambda name: display(current[name] - old[name]) if current[name] is not None and old[name] is not None else "N/A"
            lines.append(f"| {old_batch} → {batch} | {delta('pass_rate')} | {delta('f1')} | {delta('response_avg_ms')} |")
            comparisons += 1
        comparable[key] = (batch, current)
    if not comparisons:
        lines.append("| N/A — chưa có hai batch tương thích đầy đủ | N/A | N/A | N/A |")
    lines += ["", "## Lỗi và minh chứng", ""]
    issues = [r for r in latest if r["status"] not in ("PASS", "NOT_RUN")]
    lines += [f"- [{r['test_id']}]({r['test_id']}/report.md): {r['status']} — {r.get('reason', '')}" for r in issues] or ["N/A — chưa chạy."]
    lines += ["", "## Checklist nghiệm thu", "", "- [x] 20 test, chia 10 Baseline / 10 mở rộng; đủ phân bố 10 nhóm.",
              "- [x] Cả 6 video gốc có manifest SHA-256 và ảnh trích thực tế.",
              "- [x] Đáp án độc lập; ảnh tải lên và tiêu chí tương tự xác định trước.",
              "- [x] Script API thực, lịch sử riêng, kiểm tra phạm vi và thiếu dữ liệu.",
              "- [ ] Xác minh đầy đủ danh sách đối tượng và trường hợp không có kết quả.",
              "- [ ] Ánh xạ nguồn/run đúng video và kiểm tra SHA-256 của media API.",
              "- [ ] Đủ dữ liệu đã phân tích, môi trường độc lập và AI/vector/store sẵn sàng.",
              "- [ ] Chạy Eval và đối chiếu thumbnail (ngoài phạm vi chuẩn bị hiện tại).", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    generate()
