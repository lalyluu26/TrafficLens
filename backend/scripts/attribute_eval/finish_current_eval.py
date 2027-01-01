"""Export reviewed labels and score exactly one frozen current configuration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[3]


def validate_reference_batch(original, reference):
    """A scoring repair may only supply additional same-vehicle frame boxes."""
    if original["videos"] != reference["videos"] or len(original["samples"]) != len(reference["samples"]):
        raise ValueError("Reference repair changed the corpus")
    for before, after in zip(original["samples"], reference["samples"], strict=True):
        if {k: v for k, v in before.items() if k != "track_frames"} != {k: v for k, v in after.items() if k != "track_frames"}:
            raise ValueError("Reference repair changed sample identity, metadata or representative boxes")


def score_search(ev, rows, mapping, queries, rankings):
    aligned = {tid: sid for sid, tid in mapping.items()}
    details = {}
    for query in queries:
        relevant = {r["sample_id"] for r in rows if ev.relevance(r, query["expected"])}
        uncertain = {r["sample_id"] for r in rows if r["sample_id"] not in relevant
                     and ev.relevance(r, query["expected"], possible=True)}
        ranking = rankings[query["id"]]
        judged = [aligned[tid] if aligned[tid] in relevant else None for tid in ranking
                  if tid in aligned and aligned[tid] not in uncertain]
        result = ev.retrieval_metrics(judged, len(relevant), ks=(5,))
        result.update(text=query["text"], relevant_ids=sorted(relevant),
                      returnedTrackIds=ranking, unjudged=len(ranking)-len(judged), incompleteLabels=len(uncertain))
        details[query["id"]] = result
    valid = [s for s in details.values() if s["relevant"]]
    summary = dict(validQueries=len(valid), totalQueries=len(queries))
    for key, title in [("p@5", "Precision@5"), ("r@5", "Recall@5"), ("rr", "MRR")]:
        summary[title] = mean(s[key] for s in valid) if valid else None
    return dict(summary=summary, queries=details,
                scope="Judged sample pool: unjudged tracks removed after ranking; not full-library precision. "
                      "Recall includes labelled relevant vehicles missed by the pipeline. Grouping off. "
                      "No query with zero relevant labels enters the averages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=ROOT / "performance_logs/current-eval-20261231")
    parser.add_argument("--data", type=Path, default=ROOT / "tools/annotation/data")
    parser.add_argument("--matching-batch", type=Path, help="Validated reference trajectory repair; original labels/predictions unchanged")
    parser.add_argument("--output-name", default="official-report")
    parser.add_argument("--tracking-accuracy", action="store_true", help="Require the 5 FPS ByteTrack v4 inference profile")
    args = parser.parse_args()
    session_root = args.session.resolve()
    sys.path.insert(0, str(ROOT / "tools/annotation"))
    from storage import Store
    store = Store(args.data, session_root / "review.sqlite")
    unresolved = [item for item in store.comparisons(store.read()) if item["diff"] and not item["final"]]
    if unresolved:
        parser.error(f"Còn {len(unresolved)} mẫu chưa phân xử. Duyệt tại http://127.0.0.1:8766 trước.")
    frozen_batch = session_root / "inputs/batch.json"
    if hashlib.sha256(frozen_batch.read_bytes()).hexdigest()[:20] != store.batch_id:
        parser.error("Lô đã đổi sau khi khóa bộ kiểm thử")
    predictions = session_root / "predictions"
    run_path = predictions / "run.json"
    if not run_path.exists() or json.loads(run_path.read_bytes()).get("status") != "complete":
        parser.error(f"Dự đoán chưa hoàn tất. Xem {run_path}")
    snapshot = session_root / "snapshot"
    sys.path[:0] = [str(snapshot), str(snapshot / "scripts/aifix"), str(snapshot / "scripts/dualbranch"),
                    str(snapshot / "scripts/attribute_eval"), str(snapshot / "scripts/eval")]
    import evaluate as ev
    import yaml
    from current_search import rank_current
    if Path(args.output_name).name != args.output_name:
        parser.error("Output name must be a directory name inside the session")
    output = session_root / args.output_name
    if output.exists():
        parser.error("Báo cáo chính thức đã tồn tại; không ghi đè")
    export = session_root / "final-export"
    export.mkdir(exist_ok=True)
    exported = store.exports()
    if args.matching_batch and any((export / name).exists() and (export / name).read_bytes() != payload
                                  for name, payload in exported.items()):
        parser.error("Nhãn đã đổi sau lượt chấm trước; cần ghi nhận đây là lần duyệt nhãn mới")
    for name, payload in exported.items():
        (export / name).write_bytes(payload)
    batch = json.loads(frozen_batch.read_bytes())
    rows = ev.labels(export, batch)
    matching_batch = batch
    if args.matching_batch:
        matching_batch = json.loads(args.matching_batch.read_bytes())
        validate_reference_batch(batch, matching_batch)
    run = json.loads(run_path.read_bytes())
    if set(run["videos"]) != {v["video_id"] for v in batch["videos"]}:
        raise ValueError("Incomplete prediction corpus")
    if args.tracking_accuracy:
        import math
        expected = dict(TL_SAMPLE_FPS="5", TL_DETECTOR_CONFIDENCE="0.10", TL_DETECTOR_WEIGHTS="/models/yolov8n.pt",
                        TL_AIFIX_TRACKER_FIX="true", TL_AIFIX_DETECTOR_IMGSZ="960",
                        TL_AIFIX_TRACKER_ACTIVATION="0.25", TL_AIFIX_TRACKER_HIGH_CONF="0.3")
        if run["fps"] != 5 or any(run["inferenceEnvironment"].get(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected inference settings")
        expected_frames = sum(math.ceil(v["frames"] * 5 / (v.get("fps") or 25)) for v in batch["videos"])
        if run["frames"] != expected_frames or run["videos"] != run["completedVideos"] or len(run["trials"]) != 1:
            raise ValueError("Expected one complete 5 FPS run")
    tracks = json.loads((predictions / "tracks.json").read_bytes())
    by_id = {t["id"]: t for t in tracks}
    if len(by_id) != len(tracks):
        raise ValueError("Duplicate prediction IDs")
    mapping = ev.match(rows, matching_batch, tracks, run["fps"])
    queries = yaml.safe_load((session_root / "queries.yaml").read_text(encoding="utf-8"))["queries"]
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate query IDs")
    texts = json.loads((predictions / "texts.json").read_bytes())
    config = json.loads((session_root / "search-settings.json").read_bytes())
    rankings, parsed = rank_current(tracks, queries, texts, config)
    attributes = ev.attributes(rows, by_id, mapping, False)
    search = score_search(ev, rows, mapping, queries, rankings)
    report = dict(configuration="current", configurationCount=1, run=run, samples=len(rows),
                  matched=len(mapping), mapping=mapping, attributes=attributes, search=search, parsedQueries=parsed)
    if args.tracking_accuracy:
        report["profile"] = "bytetrack-v4-accuracy"
        preparation = json.loads((session_root / "preparation.json").read_bytes())
        report["branchEncoders"] = preparation.get("branchEncoders")
    if args.matching_batch:
        report["evaluationRepair"] = dict(reason="Use original same-vehicle XML boxes at prediction frame times instead of only three representative views",
                                          matchingBatch=str(args.matching_batch.resolve()),
                                          matchingBatchSha256=hashlib.sha256(args.matching_batch.read_bytes()).hexdigest(),
                                          scope="Reference geometry only, within this inference run",
                                          labelsChanged=False, matchingThresholdsChanged=False, queriesChanged=False)
    output.mkdir(exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "attributes.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["attribute", "valid", "correct", "accuracy", "coverage", "accuracyCovered", "missed"])
        writer.writeheader()
        for key, value in attributes.items():
            writer.writerow(dict(attribute=key, correct=sum(counts.get(label, 0) for label, counts in value["confusion"].items()),
                                 **{k: value[k] for k in ("valid", "accuracy", "coverage", "accuracyCovered", "missed")}))
    def pct(value):
        return "—" if value is None else f"{100*value:.2f}%"
    lines = ["# Kiểm thử phiên bản hiện tại", "", f"Cấu hình: 1. Nhãn cuối hợp lệ: {len(rows)} / 329 mẫu. Ghép được: {len(mapping)}.", "",
             "| Thuộc tính | Nhãn hợp lệ | Tỷ lệ đúng | Tỷ lệ có dự đoán |", "|---|---:|---:|---:|"]
    for key in ("vehicle_type", "color", "direction"):
        value = attributes[key]
        lines.append(f"| {key} | {value['valid']} | {pct(value['accuracy'])} | {pct(value['coverage'])} |")
    lines.extend(["", f"Tìm kiếm: {search['summary']['validQueries']}/{len(queries)} câu có đáp án chuẩn.", ""])
    for key in ("Precision@5", "Recall@5", "MRR"):
        lines.append(f"- {key}: {search['summary'][key]}")
    lines.extend(["", "Accuracy = số đúng / số nhãn hợp lệ; coverage = số có dự đoán / số nhãn hợp lệ. Bỏ sót và unknown không tính là đúng.", "",
                  "Tìm kiếm được chấm trên tập mẫu có nhãn sau xếp hạng; không đại diện precision của toàn thư viện. "
                  "Giữ xe liên quan bị bỏ sót trong mẫu số recall. P@5 chia cho 5 kể cả trả thiếu. "
                  "Dùng mã lọc, ngưỡng và xếp hạng hiện tại; SQL SQLite và cosine chính xác chạy cục bộ, tắt gộp kết quả. "
                  "Không đo độ trễ API, PostgreSQL, ANN/Qdrant hoặc giao diện.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "report.md")


if __name__ == "__main__":
    main()
