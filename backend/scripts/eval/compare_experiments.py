"""Side-by-side table of several evaluation experiments (Việc 2), read only from the result files each experiment
already wrote in backend/data/eval/<id>/ and performance_logs/<id>/ (nothing is recomputed, nothing typed by hand;
a missing file gives an empty cell "—").

Rows follow the streaming Re-ID pipeline: ingestion → detection → local tracking → Re-ID feature → index → query →
performance. The class × stage counts come from diagnose_classes.csv (S2 system detector, S4 ByteTrack local IDs,
S6 index) and the manual comparison from diagnose_manual.csv (outside ignored regions).

Usage (repository root):
  python backend/scripts/eval/compare_experiments.py --baseline <id> [--experiments-tsv backend/data/eval/experiments.tsv]
         [--only label1,label2] [--name viec2_compare]
Writes backend/data/eval/<name>.csv and <name>.md (git-ignored data folder).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import EVAL_ROOT, REPO, git_head, log_command  # noqa: E402

FOCUS = ("car", "person", "bicycle", "motorcycle", "bus", "truck", "other")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def metrics(exp: str) -> dict:
    """One flat row of metrics for experiment ``exp`` (keys are stable column names)."""
    out = EVAL_ROOT / exp
    perf = REPO / "performance_logs" / exp
    row: dict = {"experiment": exp}

    d = _json(out / "diagnose.json") or {}
    s = d.get("settings", {})
    row.update({"sample_fps": s.get("sample_fps"), "confidence": s.get("detector_confidence"),
                "weights": Path(str(s.get("detector_weights", ""))).name or None, "min_frames": s.get("track_min_frames"),
                "imgsz": (d.get("eval_overlay") or {}).get("detector_imgsz"),
                "high_conf": (d.get("eval_overlay") or {}).get("track_high_conf")})
    frames = _json(out / "frames.json") or {}
    row["frames_sampled"] = sum(len(v) for v in frames.values()) or None
    agreement = _json(out / "agreement.json") or {}
    seqs = [v for v in agreement.values() if isinstance(v, dict)]
    if seqs:
        # replay_tracks also counts tracker tracks that aggregation did not keep; every DB track must match one exactly
        row["replay_exact"] = all(v.get("frames_equal") and v.get("exact_track_matches") == v.get("db_tracks") for v in seqs)

    for r in _csv(out / "detection.csv"):
        if r["ignore"] == "symmetric" and r["class"] == "vehicle":
            p = "det_" + r["level"][:4]  # det_trac / det_pers
            row.update({f"{p}_P": _f(r["precision"]), f"{p}_R": _f(r["recall"]), f"{p}_AP50": _f(r["ap50"])})

    for r in _csv(out / "tracking.csv"):
        if r["ignore"] == "symmetric" and r["sequence"] == "ALL":
            p = "trk_" + r["level"][:4]
            row.update({f"{p}_HOTA": _f(r["HOTA"]), f"{p}_MOTA": _f(r["MOTA"]), f"{p}_IDF1": _f(r["IDF1"]),
                        f"{p}_IDSW": _f(r["IDSW"])})

    reid = _json(out / "reid.json") or {}
    crop = reid.get("levels", {}).get("crop", {})
    if "retrieval" in crop:
        rr, ver = crop["retrieval"], crop["verification"]
        row.update({"reid_queries": rr["queries"], "reid_mAP": rr["mAP"], "reid_R1": rr["rank1"], "reid_R5": rr["rank5"],
                    "reid_R10": rr["rank10"], "reid_auc": ver["roc_auc"], "reid_pos_sim": ver["positive_sim_mean"],
                    "reid_neg_sim": ver["negative_sim_mean"]})
        for t in ver["thresholds"]:
            if t["threshold"] == 0.85:
                row.update({"reid_tpr@0.85": t["tpr"], "reid_fpr@0.85": t["fpr"]})

    cells = {(r["stage_id"], r["cls"]): r for r in _csv(out / "diagnose_classes.csv") if r["seq"] == "ALL"}
    for stage in ("S2", "S4", "S6"):
        if (stage, "all") in cells:
            row[f"{stage}_gt_veh"] = _f(cells[(stage, "all")]["gt_vehicles_covered"])
            row[f"{stage}_gt_box"] = _f(cells[(stage, "all")]["gt_boxes_covered"])
    if ("S2", "all") in cells:
        row["gt_veh_total"] = _f(cells[("S2", "all")]["gt_vehicles_total"])
        row["gt_box_total"] = _f(cells[("S2", "all")]["gt_boxes_total"])
    for cls in FOCUS:
        if ("S2", cls) in cells:
            row[f"S2_box_{cls}"] = _f(cells[("S2", cls)]["boxes"])
        if ("S6", cls) in cells:
            row[f"S6_trk_{cls}"] = _f(cells[("S6", cls)]["tracks"])
    if ("S6", "all") in cells:
        row["S6_trk_all"] = _f(cells[("S6", "all")]["tracks"])
        row["qdrant_vectors"] = _f(cells[("S6", "all")]["qdrant_vectors"])
    for r in _csv(out / "diagnose_manual.csv"):
        if r["seq"] == "ALL" and r["cls"] in ("motorcycle", "bicycle", "person"):
            row[f"man_{r['cls']}"] = _f(r["manual_outside"])
            row[f"man_{r['cls']}_S2"] = _f(r["S2_outside"])
            row[f"man_{r['cls']}_S6"] = _f(r["S6_outside"])

    search = _json(out / "search.json") or {}
    part = search.get("by_group", {}).get("group=false", {})
    for name, block in part.get("by_set", {}).items():
        a = block.get("all", {})
        row.update({f"q_{name}_P@10": a.get("p@10"), f"q_{name}_R@10": a.get("r@10"), f"q_{name}_mAP": a.get("ap"),
                    f"q_{name}_MRR": a.get("rr")})
    if part.get("by_lang", {}).get("all"):
        row["intent_acc"] = part["by_lang"]["all"].get("intent_acc")
        row["slots_acc"] = part["by_lang"]["all"].get("all_slots_acc")
    if part.get("server_latency_ms"):
        row["q_p50_ms"] = part["server_latency_ms"]["p50"]
        row["q_p95_ms"] = part["server_latency_ms"]["p95"]

    runs = (_json(out / "offline_runs.json") or {}).get("runs", {})
    done = [v for v in runs.values() if v.get("completed_utc")]
    if done:
        span = (max(datetime.fromisoformat(v["completed_utc"]) for v in done)
                - min(datetime.fromisoformat(v["submitted_utc"]) for v in done)).total_seconds()
        row["e2e_x_realtime"] = sum(v["duration"] for v in done) / span if span else None
        row["offline_wall_s"] = span
    ai = [r for r in _csv(perf / "summary.csv")
          if r["service"] == "ai" and r["operation"] == "batch" and r["mode"] == "offline" and r["status"] == "ok"]
    if ai:
        frames_in = sum(_f(r["input_count"]) or 0 for r in ai)
        total_ms = sum((_f(r["mean_processing_ms_per_frame"]) or 0) * (_f(r["input_count"]) or 0) for r in ai)
        row["ai_ms_per_frame"] = total_ms / frames_in if frames_in else None
    res = _json(out / "resources_offline_summary.json") or {}
    if res.get("per_service", {}).get("ai"):
        row["ai_cpu_mean"] = res["per_service"]["ai"]["cpu_pct_mean"]
        row["ai_mem_max_mib"] = res["per_service"]["ai"]["mem_mib_max"]
        row["stack_mem_max_mib"] = res.get("stack_mem_mib_max")
    check = _json(perf / "check.json")
    if check is not None:
        row["perf_check"] = f"{len(check['errors'])}E/{len(check['warnings'])}W"
    return row


# Markdown blocks: (title, [(column, header, digits)])
BLOCKS = [
    ("Cấu hình và dữ liệu vào", [("sample_fps", "fps", 0), ("confidence", "conf", 2), ("weights", "weights", None),
                                 ("imgsz", "imgsz", 0), ("min_frames", "min_frames", 0), ("high_conf", "high_conf", 2),
                                 ("frames_sampled", "khung", 0), ("replay_exact", "replay = DB", None)]),
    ("Phát hiện xe UA-DETRAC (IoU ≥ 0,5, vùng bỏ qua symmetric, lớp `vehicle`)",
     [("det_trac_P", "P tracker", 3), ("det_trac_R", "R tracker", 3), ("det_trac_AP50", "AP50 tracker", 3),
      ("det_pers_P", "P persisted", 3), ("det_pers_R", "R persisted", 3), ("det_pers_AP50", "AP50 persisted", 3)]),
    ("Theo dõi cục bộ (TrackEval, ALL, symmetric)",
     [("trk_trac_HOTA", "HOTA tr", 3), ("trk_trac_MOTA", "MOTA tr", 3), ("trk_trac_IDF1", "IDF1 tr", 3),
      ("trk_trac_IDSW", "IDSW tr", 0), ("trk_pers_HOTA", "HOTA ps", 3), ("trk_pers_MOTA", "MOTA ps", 3),
      ("trk_pers_IDF1", "IDF1 ps", 3), ("trk_pers_IDSW", "IDSW ps", 0)]),
    ("Re-ID trong camera (crop, cổng ±30 s)",
     [("reid_queries", "queries", 0), ("reid_mAP", "mAP", 3), ("reid_R1", "R1", 3), ("reid_R5", "R5", 3),
      ("reid_R10", "R10", 3), ("reid_auc", "AUC", 3), ("reid_pos_sim", "cos dương", 3), ("reid_neg_sim", "cos âm", 3),
      ("reid_tpr@0.85", "TPR@.85", 3), ("reid_fpr@0.85", "FPR@.85", 3)]),
    ("Lớp × giai đoạn: xe GT được phủ và số track trong chỉ mục",
     [("S2_gt_veh", "xe GT S2", 0), ("S4_gt_veh", "xe GT S4", 0), ("S6_gt_veh", "xe GT S6", 0), ("gt_veh_total", "/ tổng", 0),
      ("S6_gt_box", "box GT S6", 0), ("gt_box_total", "/ tổng", 0), ("S6_trk_all", "track S6", 0),
      ("S6_trk_car", "car", 0), ("S6_trk_person", "person", 0), ("S6_trk_bicycle", "bicycle", 0),
      ("S6_trk_motorcycle", "motorcycle", 0), ("S6_trk_bus", "bus", 0), ("S6_trk_truck", "truck", 0),
      ("S6_trk_other", "other", 0)]),
    ("Đếm tay (khung đã gán, ngoài vùng bỏ qua) so với box S2 / S6",
     [("man_motorcycle", "xe máy tay", 0), ("man_motorcycle_S2", "S2", 0), ("man_motorcycle_S6", "S6", 0),
      ("man_bicycle", "xe đạp tay", 0), ("man_bicycle_S2", "S2", 0), ("man_bicycle_S6", "S6", 0),
      ("man_person", "người tay", 0), ("man_person_S2", "S2", 0), ("man_person_S6", "S6", 0)]),
    ("Tra cứu (group=false; `core` = N01–N10, `semantic` = mô tả tự do)",
     [("q_core_P@10", "core P@10", 3), ("q_core_R@10", "core R@10", 3), ("q_core_mAP", "core mAP", 3),
      ("q_core_MRR", "core MRR", 3), ("q_semantic_P@10", "sem P@10", 3), ("q_semantic_mAP", "sem mAP", 3),
      ("q_semantic_MRR", "sem MRR", 3), ("intent_acc", "intent", 3), ("slots_acc", "slots", 3),
      ("q_p50_ms", "p50 ms", 0), ("q_p95_ms", "p95 ms", 0)]),
    ("Hiệu năng xử lý Offline",
     [("e2e_x_realtime", "× thời gian thực", 2), ("offline_wall_s", "wall s", 0), ("ai_ms_per_frame", "ai ms/khung", 0),
      ("ai_cpu_mean", "ai CPU % TB", 0), ("ai_mem_max_mib", "ai RAM max MiB", 0), ("stack_mem_max_mib", "stack RAM max MiB", 0),
      ("perf_check", "check log", None)]),
]


def _cell(v, digits) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, bool) or digits is None:
        return str(v)
    f = _f(v)
    return str(v) if f is None else (f"{f:.{digits}f}" if digits else str(round(f)))


def markdown(rows: list[dict], labels: list[str]) -> str:
    parts = [f"# So sánh thí nghiệm Việc 2\n\nSinh bởi `compare_experiments.py`, HEAD `{git_head()}`. Mỗi ô lấy từ file kết quả "
             "của thí nghiệm tương ứng (`backend/data/eval/<id>/`, `performance_logs/<id>/`); lệnh từng bước trong "
             "`commands.log` của thí nghiệm.\n"]
    parts.append("| nhãn | experiment id |\n|---|---|\n" + "\n".join(f"| {l} | `{r['experiment']}` |" for l, r in zip(labels, rows)) + "\n")
    for title, cols in BLOCKS:
        head = "| nhãn | " + " | ".join(h for _, h, _ in cols) + " |"
        lines = [f"## {title}\n", head, "|" + "---|" * (len(cols) + 1)]
        for label, r in zip(labels, rows):
            lines.append(f"| {label} | " + " | ".join(_cell(r.get(c), dg) for c, _, dg in cols) + " |")
        parts.append("\n".join(lines) + "\n")
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="experiment id of the baseline (first row)")
    ap.add_argument("--experiments-tsv", type=Path, default=EVAL_ROOT / "experiments.tsv")
    ap.add_argument("--only", default="", help="comma-separated labels to keep (default: all, last run of each label)")
    ap.add_argument("--name", default="viec2_compare")
    args = ap.parse_args(argv)
    log_command(EVAL_ROOT)

    chosen: dict[str, str] = {}
    if args.experiments_tsv.exists():
        for line in args.experiments_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and (EVAL_ROOT / parts[1] / "summary.md").exists():
                chosen[parts[0]] = parts[1]  # last complete run of a label wins
    keep = [x for x in args.only.split(",") if x]
    labels = ["baseline"] + [l for l in chosen if not keep or l in keep]
    ids = [args.baseline] + [chosen[l] for l in labels[1:]]
    rows = [metrics(e) for e in ids]

    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (EVAL_ROOT / f"{args.name}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", *columns])
        w.writeheader()
        for label, r in zip(labels, rows):
            w.writerow({"label": label, **r})
    (EVAL_ROOT / f"{args.name}.md").write_text(markdown(rows, labels), encoding="utf-8")
    print(EVAL_ROOT / f"{args.name}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
