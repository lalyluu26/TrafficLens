"""Markdown summary of one evaluation experiment, built only from the result files already written by the other
scripts (nothing is recomputed, nothing is typed by hand). A missing file gives "chưa đo" with the reason.

Usage:
  python backend/scripts/eval/make_report.py --experiment <id> [--perf performance_logs/<id>]
Writes backend/data/eval/<id>/summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import REPO, experiment_dir, git_head, log_command, percentile  # noqa: E402


def fmt(v, digits=3) -> str:
    if v in (None, ""):
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() and abs(f) >= 1 and digits != 3 else f"{f:.{digits}f}"


def table(rows: list[dict], cols: list[str], digits: dict | None = None) -> str:
    digits = digits or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c), digits.get(c, 3)) if c in digits or _num(r.get(c)) or r.get(c) is None
                                       else str(r.get(c))
                                       for c in cols) + " |")
    return "\n".join(lines)


def _num(v) -> bool:
    try:
        float(v)
        return not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def missing(name: str, how: str) -> str:
    return f"_chưa đo_ — thiếu `{name}` ({how}).\n"


def reid_section(out: Path) -> str:
    head = "## Re-ID trong một camera (đặc trưng ảnh của hệ thống)\n"
    if not (out / "reid.json").exists():
        return head + missing("reid.json", "eval_reid.py chưa chạy, hoặc export_tracks_mot.py chưa ghi reid_crops.jsonl")
    r = json.loads((out / "reid.json").read_text(encoding="utf-8"))
    text = [head]
    rows, thresholds = [], []
    for level, part in r["levels"].items():
        if "retrieval" not in part:
            rows.append({"level": level, "samples": part.get("note", "")})
            continue
        rows.append({"level": level, "samples": part["samples"], "labelled": part["labelled"], "identities": part["identities"],
                     **part["retrieval"], **{k: v for k, v in part["verification"].items() if not isinstance(v, list)}})
        thresholds += [{"level": level, **t} for t in part["verification"]["thresholds"]]
    text.append(f"Cổng thời gian ±{fmt(r['gate_seconds'], 0)} s; truy vấn không có mẫu dương trong cổng bị bỏ và được đếm.\n\n"
                + table(rows, ["level", "samples", "labelled", "identities", "queries", "queries_without_positive", "mAP",
                               "rank1", "rank5", "rank10", "pairs", "positive_pairs", "roc_auc", "pr_ap",
                               "positive_sim_mean", "negative_sim_mean"],
                        {k: 0 for k in ("samples", "labelled", "identities", "queries", "queries_without_positive",
                                        "pairs", "positive_pairs")}) + "\n")
    if thresholds:
        text.append("Bảng ngưỡng: cặp mẫu (cùng camera, khác ID cục bộ, trong cổng thời gian) có cosine ≥ ngưỡng được coi là "
                    "cùng xe (pass@ của bài báo 0,65/0,75/0,85; 0,62 = TL_TRACE_THRESHOLD, 0,72 = TL_LINK_THRESHOLD):\n\n"
                    + table(thresholds, ["level", "threshold", "tpr", "fpr", "precision"]) + "\n")
    links = r.get("system_links")
    if links:
        text.append(f"Liên kết của hệ thống (chỉ để chẩn đoán): {links['tracks']} track, {links['global_ids']} global id, "
                    f"{links['global_ids_spanning_cameras']} global id nối > 1 camera.\n")
    return "\n".join(text)


def diagnose_section(out: Path) -> str:
    head = "## Chẩn đoán lớp × giai đoạn của pipeline Re-ID (Việc 2)\n"
    if not (out / "diagnose_classes.csv").exists():
        return head + missing("diagnose_classes.csv", "diagnose_classes.py chưa chạy trong ảnh ai")
    rows = [r for r in read_csv(out / "diagnose_classes.csv") if r["seq"] == "ALL"]
    d = json.loads((out / "diagnose.json").read_text(encoding="utf-8")) if (out / "diagnose.json").exists() else {}
    stages = [s for s in ("S1", "S2", "S3", "S4", "S5", "S6") if any(r["stage_id"] == s for r in rows)]
    classes = list(dict.fromkeys(r["cls"] for r in rows if r["stage_id"] != "S0"))
    cell = {(r["stage_id"], r["cls"]): r for r in rows}

    def pivot(field: str, keep) -> list[dict]:
        return [{"cls": c, **{s: cell[(s, c)][field] for s in keep if (s, c) in cell}} for c in classes]

    text = [head, "S1 YOLO thô (mọi lớp COCO, conf ≥ " + fmt(d.get("raw_conf"), 2) + ") → S2 bộ phát hiện của hệ thống → "
            "S3 lọc người lái → S4 ID cục bộ ByteTrack → S5 track có đặc trưng Re-ID (≥ TL_TRACK_MIN_FRAMES khung và có "
            "embedding) → S6 chỉ mục (PostgreSQL + Qdrant). Cài đặt: `" + json.dumps(d.get("settings", {}), ensure_ascii=False)
            + "`, overlay `" + json.dumps(d.get("eval_overlay", {})) + "`.\n"]
    text.append("Số box:\n\n" + table(pivot("boxes", stages), ["cls", *stages], {s: 0 for s in stages}) + "\n")
    track_stages = [s for s in stages if s in ("S4", "S5", "S6")]
    if track_stages:
        text.append("Số track (loại = bỏ phiếu theo độ tin cậy):\n\n"
                    + table(pivot("tracks", track_stages), ["cls", *track_stages], {s: 0 for s in track_stages}) + "\n")
    text.append("Xe UA-DETRAC được phủ (IoU ≥ 0,5, một-một, không xét lớp; vùng bỏ qua loại trừ), box GT / xe GT:\n\n"
                + table([{"stage": s, "gt_boxes_covered": cell[(s, "all")]["gt_boxes_covered"],
                          "gt_boxes_total": cell[(s, "all")]["gt_boxes_total"],
                          "gt_vehicles_covered": cell[(s, "all")]["gt_vehicles_covered"],
                          "gt_vehicles_total": cell[(s, "all")]["gt_vehicles_total"],
                          "qdrant_vectors": cell[(s, "all")]["qdrant_vectors"]} for s in stages if (s, "all") in cell],
                        ["stage", "gt_boxes_covered", "gt_boxes_total", "gt_vehicles_covered", "gt_vehicles_total",
                         "qdrant_vectors"], {k: 0 for k in ("gt_boxes_covered", "gt_boxes_total", "gt_vehicles_covered",
                                                            "gt_vehicles_total", "qdrant_vectors")}) + "\n")
    if (out / "diagnose_vanothers.csv").exists():
        vo = [r for r in read_csv(out / "diagnose_vanothers.csv") if r["seq"] == "ALL"]
        names = list(dict.fromkeys(r["yolo_class"] for r in vo))
        pivot_vo = {}
        for r in vo:
            pivot_vo.setdefault((r["raw_type"], r["threshold"]), {"raw_type": r["raw_type"], "threshold": r["threshold"]})[
                r["yolo_class"]] = int(r["gt_boxes"])
        text.append("YOLO gán lớp COCO nào cho box GT theo loại gốc UA-DETRAC (`raw` = conf ≥ ngưỡng thô, `system` = "
                    "TL_DETECTOR_CONFIDENCE):\n\n" + table(list(pivot_vo.values()), ["raw_type", "threshold", *names],
                                                            {n: 0 for n in names}) + "\n")
    if (out / "diagnose_manual.csv").exists():
        m = [r for r in read_csv(out / "diagnose_manual.csv") if r["seq"] == "ALL"]
        if m:
            stage_cols = [c for c in m[0] if c.endswith("_outside") and c != "manual_outside"]
            who = ", ".join(d.get("manual_labels", {}).get("labeller", [])) or "?"
            text.append(f"Đếm tay trên cùng các khung (người gán: {who}) và số box từng giai đoạn ngoài vùng bỏ qua — "
                        "so số lượng, không phải recall theo box (`S1sys` = YOLO thô ở ngưỡng hệ thống, mọi lớp):\n\n"
                        + table(m, ["cls", "frames", "manual_all", "manual_outside", *stage_cols],
                                {c: 0 for c in ("frames", "manual_all", "manual_outside", *stage_cols)}) + "\n")
    checks = d.get("checks", {})
    if checks:
        text.append("Kiểm tra: " + "; ".join(f"{s}: S4 = replay {c.get('s4_matches_replay')}, S5 = S6 {c.get('s5_equals_s6')}"
                                            for s, c in checks.items()) + ".\n")
    return "\n".join(text)


def build(exp: str, perf_dir: Path | None) -> str:
    out = experiment_dir(exp)
    parts = [f"# Kết quả đánh giá `{exp}`\n",
             f"Sinh bởi `make_report.py` lúc tạo báo cáo, HEAD hiện tại `{git_head()}`. "
             "Lệnh và commit của từng bước: `commands.log` trong cùng thư mục.\n"]

    agreement = out / "agreement.json"
    parts.append("## Đối chiếu dữ liệu\n")
    if agreement.exists():
        a = json.loads(agreement.read_text(encoding="utf-8"))
        rows = [{"seq": s, **{k: v for k, v in d.items() if not isinstance(v, (list, dict))}} for s, d in a.items() if isinstance(d, dict)]
        cols = [c for c in ("seq", "run_id", "frames_resampled", "frames_delivered_db", "frames_equal", "db_tracks",
                            "replay_tracks", "exact_track_matches") if any(c in r for r in rows)]
        parts.append(table(rows, cols, {c: 0 for c in cols if c not in ("seq", "run_id", "frames_equal")}) + "\n")
    else:
        parts.append(missing("agreement.json", "export_tracks_mot.py chưa chạy"))

    parts.append("## Phát hiện (IoU ≥ 0,5)\n")
    if (out / "detection.csv").exists():
        rows = read_csv(out / "detection.csv")
        for ignore in ("symmetric", "none"):
            sub = [r for r in rows if r["ignore"] == ignore]
            if sub:
                parts.append(f"Vùng bỏ qua: **{ignore}**\n\n" + table(sub, ["level", "class", "gt_boxes", "pred_boxes", "tp", "fp", "fn",
                                                                        "precision", "recall", "ap50"],
                                                                 {"gt_boxes": 0, "pred_boxes": 0, "tp": 0, "fp": 0, "fn": 0}) + "\n")
        parts.append("`tracker` = mọi box ByteTrack trả về (đã có ID); `persisted` = box của các track được lưu vào "
                     "PostgreSQL. AP tính trên đầu ra đã lọc ngưỡng của hệ thống, nên là đường PR bị cắt.\n")
    else:
        parts.append(missing("detection.csv", "eval_detection.py chưa chạy"))

    parts.append("## Theo dõi (TrackEval)\n")
    if (out / "tracking.csv").exists():
        rows = read_csv(out / "tracking.csv")
        parts.append(table(rows, ["ignore", "level", "sequence", "HOTA", "MOTA", "IDF1", "IDSW", "Frag", "MT", "ML",
                                  "CLR_FP", "CLR_FN", "IDs", "GT_IDs"],
                           {k: 0 for k in ("IDSW", "Frag", "MT", "ML", "CLR_FP", "CLR_FN", "IDs", "GT_IDs")}) + "\n")
    else:
        parts.append(missing("tracking.csv", "eval_tracking.py chưa chạy"))

    parts.append(reid_section(out))
    parts.append(diagnose_section(out))

    parts.append("## Tra cứu và hiểu câu hỏi\n")
    if (out / "search.json").exists():
        s = json.loads((out / "search.json").read_text(encoding="utf-8"))
        for group, part in s["by_group"].items():
            rows = [{"lang": lang, **m} for lang, m in part["by_lang"].items()]
            parts.append(f"**{group}** — độ trễ server p50 {fmt(part['server_latency_ms']['p50'], 0)} ms, "
                         f"p95 {fmt(part['server_latency_ms']['p95'], 0)} ms (n={part['server_latency_ms']['n']})\n\n"
                         + table(rows, ["lang", "queries", "scored_retrieval", "p@5", "p@10", "p@20", "r@5", "r@10", "r@20",
                                        "ap", "rr", "intent_acc", "all_slots_acc"], {"queries": 0, "scored_retrieval": 0}) + "\n")
        set_rows = [{"group": g, "set": name, **block["all"]} for g, part in s["by_group"].items()
                    for name, block in part.get("by_set", {}).items()]
        if set_rows:
            parts.append("Theo tập câu (`core` = N01–N10, so được với baseline; `semantic` = mô tả tự do, đi qua xếp hạng "
                         "ngữ nghĩa):\n\n" + table(set_rows, ["group", "set", "queries", "scored_retrieval", "p@5", "p@10",
                                                               "r@10", "ap", "rr", "intent_acc", "all_slots_acc"],
                                                    {"queries": 0, "scored_retrieval": 0}) + "\n")
        parts.append("`ap`/`rr` trung bình trên các câu có nhãn truy hồi = mAP / MRR. Chi tiết từng câu: `search_queries.csv`.\n")
    else:
        parts.append(missing("search.json", "eval_search.py chưa chạy"))

    parts.append("## Hiệu năng\n")
    runs = out / "offline_runs.json"
    if runs.exists():
        r = json.loads(runs.read_text(encoding="utf-8"))
        rows = [{"seq": k, "duration_s": v.get("duration"), "wall_seconds": v.get("wall_seconds"), "run_id": v.get("run_id")}
                for k, v in r["runs"].items()]
        parts.append(table(rows, ["seq", "run_id", "duration_s", "wall_seconds"], {"duration_s": 0, "wall_seconds": 1})
                     + "\n\n`wall_seconds`: từ lúc gửi lệnh tới khi lượt ở trạng thái played và indexed ≥ duration "
                       "(gồm thời gian Airflow xếp lịch).\n")
    else:
        parts.append(missing("offline_runs.json", "run_offline.py chưa chạy"))
    if runs.exists():
        r = json.loads(runs.read_text(encoding="utf-8"))
        done = [v for v in r["runs"].values() if v.get("completed_utc")]
        if done:
            from datetime import datetime
            span = (max(datetime.fromisoformat(v["completed_utc"]) for v in done)
                    - min(datetime.fromisoformat(v["submitted_utc"]) for v in done)).total_seconds()
            video = sum(v["duration"] for v in done)
            parts.append(f"Thông lượng đầu-cuối: {video} giây video ({len(done)} lượt chạy đồng thời) xong trong {span:.0f} s "
                         f"= {video / span:.2f} × thời gian thực (độ phân giải đo: chu kỳ hỏi trạng thái của run_offline.py).\n")
    if perf_dir and any(perf_dir.glob("*.jsonl")):
        keep = {("ai", "batch"), ("detection", "detect"), ("tracking", "update"), ("image_embedding", "embed"),
                ("vector_database", "index"), ("vector_database", "search"), ("search", "query_total"),
                ("text_embedding", "embed"), ("spark", "micro_batch"), ("pipeline", "worker_request"),
                ("pipeline", "produced_to_spark_dispatch"), ("pipeline", "produced_to_worker_ack")}
        pooled: dict = {}
        for path in perf_dir.glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                # run ids "eval-*" are the /v1/detect replays of export_tracks_mot.py, not the system's own processing
                if str(e.get("run_id", "")).startswith("eval-") or e.get("status") != "ok" or e.get("duration_ms") is None:
                    continue
                k = (e["service"], e.get("component"), e.get("operation"))
                if (k[1], k[2]) in keep:
                    pooled.setdefault(k, []).append(e)
        table_rows = []
        for (svc, comp, op), es in sorted(pooled.items()):
            d = [e["duration_ms"] for e in es]
            n_in = sum(e.get("input_count") or 0 for e in es)
            table_rows.append({"service": svc, "operation": f"{comp}/{op}", "events": len(es), "inputs": n_in or "",
                               "p50_ms": percentile(d, .5), "p95_ms": percentile(d, .95),
                               "ms_per_input": sum(d) / n_in if n_in and comp in ("ai", "spark", "image_embedding") else ""})
        parts.append(f"Độ trễ từng bước, gộp mọi sự kiện `ok` trong `{perf_dir.name}/*.jsonl` (bỏ replay `eval-*`). "
                     "`produced_to_*` là đồng hồ tường giữa hai tiến trình; `ai/vector_database/search` là liên kết liên camera "
                     "lúc ghi chỉ mục, không phải tra cứu của người dùng:\n\n"
                     + table(table_rows, ["service", "operation", "events", "inputs", "p50_ms", "p95_ms", "ms_per_input"],
                             {"events": 0, "inputs": 0, "p50_ms": 1, "p95_ms": 1, "ms_per_input": 1}) + "\n")
        check = perf_dir / "check.json"
        if check.exists():
            c = json.loads(check.read_text(encoding="utf-8"))
            parts.append(f"Kiểm tra log (`check_perf_logs.py`): {len(c['errors'])} lỗi, {len(c['warnings'])} cảnh báo.\n"
                         + "".join(f"- LỖI: {e}\n" for e in c["errors"]) + "".join(f"- cảnh báo: {w}\n" for w in c["warnings"]))
    else:
        parts.append(missing("performance_logs/<id>/summary.csv", "chưa chạy performance.py summarize hoặc không truyền --perf"))
    for name in ("resources_offline_summary.json", "resources_search_summary.json"):
        p = out / name
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            rows = [{"service": k, **v} for k, v in r["per_service"].items()]
            parts.append(f"Tài nguyên `{name}` (docker stats, cửa sổ {r['window_utc']}), RAM cả stack tối đa "
                         f"{fmt(r['stack_mem_mib_max'], 0)} MiB:\n\n"
                         + table(rows, ["service", "samples", "cpu_pct_mean", "cpu_pct_p95", "cpu_pct_max", "mem_mib_mean",
                                        "mem_mib_max", "mem_limit_mib"], {k: 0 for k in ("samples", "cpu_pct_mean", "cpu_pct_p95",
                                                                                         "cpu_pct_max", "mem_mib_mean", "mem_mib_max",
                                                                                         "mem_limit_mib")}) + "\n")
        else:
            parts.append(missing(name, "sample_resources.py chưa chạy cho giai đoạn này"))
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--perf", type=Path, help="performance_logs/<id> (default: same id under the repo)")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)
    perf = args.perf or REPO / "performance_logs" / args.experiment
    text = build(args.experiment, perf if perf.exists() else None)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
