"""Việc 2 (C): where are motorbikes, pedestrians and "other" vehicles lost? Class × stage table of the Re-ID
streaming pipeline, READ-ONLY (no database, no running stack needed for S1–S4).

Stages, in the order of the vehicle Re-ID streaming pipeline (ingestion → detection → tracking → Re-ID feature →
index), each computed with the ORIGINAL TrafficLens objects:

  S0 ingestion          frames the virtual camera delivered: frames_<SEQ>.jsonl of dump_frames.py (= PostgreSQL
                        producer_deliveries, checked by export_tracks_mot.py → agreement.json)
  S1 detection_raw      the ORIGINAL YoloDetector's model, ALL 80 COCO classes, conf ≥ --raw-conf (0.05)
  S2 detection_system   YoloDetector.detect: the 6 classes of COCO_VEHICLES, conf ≥ TL_DETECTOR_CONFIDENCE
  S3 rider_filter       without_riders(S2) (riders/passengers removed)
  S4 tracking_local_id  TrackerFactory(TL_SAMPLE_FPS, TL_TRACK_TIMEOUT_SECONDS).create() + update_tracker: confirmed
                        local IDs only (ByteTrack drops a first sighting, and new IDs need high_conf_det_threshold)
  S5 reid_feature       the running worker's replay (replay_<SEQ>.json of export_tracks_mot.py): tracks with
                        ≥ TL_TRACK_MIN_FRAMES frames AND ≥ 1 embedded crop, type = confidence-weighted vote — the rule
                        of pipeline/aggregation.py (_build), i.e. the tracks that get a Re-ID feature
  S6 index              PostgreSQL tracks (db_tracks.csv, boxes pred_persisted.csv) + Qdrant vectors (reid_tracks.jsonl)

Per stage and class: boxes, boxes in UA-DETRAC ignored regions, local tracks (S4+, voted type), GT boxes / GT
vehicles covered one-to-one at IoU ≥ 0.5 (class-agnostic: UA-DETRAC only labels car/van/bus/others, so for
motorcycle/bicycle/person the boxes are the only count; part B gives manual counts).

Also: what YOLO assigns to each UA-DETRAC raw type (car/van/bus/others) at --raw-conf and at the system confidence
(diagnose_vanothers.csv), and the confidence / size distribution of motorcycle, bicycle and person boxes at S1
(diagnose_conf_bins.csv: the evidence for E2 confidence and E4 imgsz).

With --manual (default backend/data/eval/manual_labels/manual_counts.csv of label_sheet.py, part B) the boxes of
motorcycle / bicycle / person at every stage are counted on the manually labelled frames next to the manual counts
(diagnose_manual.csv): counts, not a box-level recall (the manual labels have no boxes).

S4 is checked against the replay of the running worker (same frames, same settings → same boxes per class);
S5 against S6 (persistence loses nothing when equal). Both checks are in diagnose.json.

The TL_EVAL_* overrides of reid_overlay (E4 imgsz, E6 high_conf_det_threshold) are applied exactly as in the
worker. Runs INSIDE the ai image (original classes, same ultralytics/trackers versions), repository root:

  MSYS_NO_PATHCONV=1 $C run --rm --no-deps -e TL_PERF_ENABLED=false -e TL_EVAL_GIT_HEAD=$(git rev-parse HEAD) \
      -v $PWD/backend/scripts/eval:/opt/backend/scripts/eval:ro -v $PWD/backend/data:/opt/backend/data:ro \
      -v $PWD/backend/data/eval:/opt/backend/data/eval --entrypoint python ai \
      /opt/backend/scripts/eval/diagnose_classes.py --experiment <id>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_APP = Path(os.environ.get("TL_APP_DIR", "/app"))
if (_APP / "trafficlens").is_dir() and str(_APP) not in sys.path:
    sys.path.insert(1, str(_APP))  # the ai image: WORKDIR /app holds the original package

from eval_common import (  # noqa: E402
    EVAL_ROOT,
    SEQUENCES,
    GtBox,
    Pred,
    experiment_dir,
    in_ignored,
    iou,
    load_gt,
    log_command,
    match_frame,
    write_json,
)

STAGES = [("S0", "ingestion"), ("S1", "detection_raw"), ("S2", "detection_system"), ("S3", "rider_filter"),
          ("S4", "tracking_local_id"), ("S5", "reid_feature"), ("S6", "index")]
SYSTEM_CLASSES = ("car", "bus", "truck", "motorcycle", "bicycle", "person")  # COCO_VEHICLES values
TRACK_TYPES = (*SYSTEM_CLASSES, "other")  # persisted tracks: + "other" (aifix overlay, lỗi 3)
OTHER = "other_coco"
FOCUS = ("motorcycle", "bicycle", "person")
CONF_BINS = (0.05, 0.15, 0.25, 0.35, 0.5, 1.01)
RAW_TYPES = ("car", "van", "bus", "others")
MANUAL = EVAL_ROOT / "manual_labels" / "manual_counts.csv"
MANUAL_PENDING = "chưa gán"
FIELDS = ["seq", "stage_id", "stage", "cls", "frames", "boxes", "boxes_in_ignored", "tracks", "gt_boxes_covered",
          "gt_vehicles_covered", "gt_boxes_total", "gt_vehicles_total", "qdrant_vectors"]


# ------------------------------------------------------------------------------------------ pure helpers (tested)
def box_record(seq: str, k: int, gt_frame: int, cls: str, conf: float, box, track=None, coco=None) -> dict:
    return {"seq": seq, "k": k, "gt_frame": gt_frame, "cls": cls, "conf": float(conf),
            "box": tuple(float(v) for v in box), "track": track, "coco": coco}


def voted_types(boxes: list[dict]) -> dict:
    """(seq, track) → type, confidence-weighted vote over its boxes (aggregation.py: type_votes[cls] += conf)."""
    votes: dict = defaultdict(Counter)
    for b in boxes:
        if b["track"] is not None:
            votes[(b["seq"], b["track"])][b["cls"]] += b["conf"]
    return {key: c.most_common(1)[0][0] for key, c in votes.items()}


def reid_stage_from_replay(seq: str, frames: list[dict], replay_frames: list[dict], min_frames: int) -> tuple[list[dict], list[dict]]:
    """S4 as the worker answered (all confirmed boxes) and S5 (tracks kept by the aggregation rule)."""
    tracker, per_track = [], defaultdict(list)
    for k, answer in enumerate(replay_frames):
        for det in answer["detections"]:
            record = box_record(seq, k + 1, frames[k]["gt_frame"], det["cls"], det["conf"], det["bbox"], det["trackNo"])
            record["embedded"] = bool(det.get("embedded"))
            tracker.append(record)
            per_track[det["trackNo"]].append(record)
    kept = [b for boxes in per_track.values() if len(boxes) >= min_frames and any(x["embedded"] for x in boxes)
            for b in boxes]
    return tracker, kept


def coverage(boxes: list[dict], gt_frames: dict[int, list[GtBox]], ignored, frames: list[dict]) -> tuple[Counter, dict]:
    """One-to-one class-agnostic matching per frame (greedy by confidence, IoU ≥ 0.5); boxes ≥ 50 % inside an
    ignored region are left out, GT boxes inside one too (symmetric, as eval_detection.py). Returns
    {cls: GT boxes covered} and {cls: set of covered GT ids}."""
    by_frame = defaultdict(list)
    for b in boxes:
        if not in_ignored(b["box"], ignored):
            by_frame[b["gt_frame"]].append(b)
    covered_boxes, covered_ids = Counter(), defaultdict(set)
    for f in frames:
        gts = [g for g in gt_frames.get(f["gt_frame"], []) if not in_ignored(g.box, ignored)]
        candidates = by_frame.get(f["gt_frame"], [])
        preds = [Pred(f["gt_frame"], b["cls"], b["conf"], b["box"]) for b in candidates]
        matches, _ = match_frame(preds, gts, by_class=False)
        for pred, g in matches:
            if g is not None:
                covered_boxes[pred.cls] += 1
                covered_ids[pred.cls].add(g.gt_id)
    return covered_boxes, covered_ids


def gt_totals(gt_frames: dict[int, list[GtBox]], ignored, frames: list[dict]) -> tuple[int, int]:
    boxes = [g for f in frames for g in gt_frames.get(f["gt_frame"], []) if not in_ignored(g.box, ignored)]
    return len(boxes), len({g.gt_id for g in boxes})


def stage_rows(seq: str, stage_id: str, stage: str, boxes: list[dict], gt, frames: list[dict], classes,
               with_tracks: bool, qdrant: Counter | None = None) -> list[dict]:
    covered_boxes, covered_ids = coverage(boxes, gt.frames, gt.ignored, frames)
    total_boxes, total_vehicles = gt_totals(gt.frames, gt.ignored, frames)
    track_type = voted_types(boxes) if with_tracks else {}
    tracks = Counter(track_type.values())
    rows = []
    for cls in classes:
        mine = [b for b in boxes if b["cls"] == cls]
        rows.append({"seq": seq, "stage_id": stage_id, "stage": stage, "cls": cls, "frames": len(frames),
                     "boxes": len(mine), "boxes_in_ignored": sum(in_ignored(b["box"], gt.ignored) for b in mine),
                     "tracks": tracks.get(cls, 0) if with_tracks else "",
                     "gt_boxes_covered": covered_boxes.get(cls, 0), "gt_vehicles_covered": len(covered_ids.get(cls, ())),
                     "gt_boxes_total": total_boxes, "gt_vehicles_total": total_vehicles,
                     "qdrant_vectors": qdrant.get(cls, 0) if qdrant is not None else ""})
    all_ids = set().union(*covered_ids.values()) if covered_ids else set()
    rows.append({"seq": seq, "stage_id": stage_id, "stage": stage, "cls": "all", "frames": len(frames),
                 "boxes": len(boxes), "boxes_in_ignored": sum(in_ignored(b["box"], gt.ignored) for b in boxes),
                 "tracks": len(track_type) if with_tracks else "",
                 "gt_boxes_covered": sum(covered_boxes.values()), "gt_vehicles_covered": len(all_ids),
                 "gt_boxes_total": total_boxes, "gt_vehicles_total": total_vehicles,
                 "qdrant_vectors": sum(qdrant.values()) if qdrant is not None else ""})
    return rows


def pooled_rows(rows: list[dict]) -> list[dict]:
    """ALL = sum over sequences (local tracks and GT vehicles are per sequence, so sums are exact)."""
    out = {}
    numeric = [f for f in FIELDS if f not in ("seq", "stage_id", "stage", "cls")]
    for r in rows:
        key = (r["stage_id"], r["stage"], r["cls"])
        acc = out.setdefault(key, {"seq": "ALL", "stage_id": r["stage_id"], "stage": r["stage"], "cls": r["cls"],
                                   **{f: ("" if r[f] == "" else 0) for f in numeric}})
        for f in numeric:
            if r[f] != "":
                acc[f] = (acc[f] or 0) + r[f]
    return list(out.values())


def assigned_class(gt_box: GtBox, boxes: list[dict], min_conf: float) -> tuple[str, float | None]:
    """COCO class YOLO gives a UA-DETRAC box: the highest-IoU box (IoU ≥ 0.5) among boxes with conf ≥ min_conf."""
    best, best_iou = None, 0.5
    for b in boxes:
        if b["conf"] < min_conf:
            continue
        value = iou(b["box"], gt_box.box)
        if value >= best_iou:
            best, best_iou = b, value
    return (best["coco"] or best["cls"], best["conf"]) if best else ("missed", None)


def manual_rows(seq: str, labels: list[dict], stage_boxes: dict[str, list[dict]], ignored) -> list[dict]:
    """Per class: manual counts on the labelled frames of this sequence that the experiment sampled, and the boxes of
    each stage on the same frames (all / outside the ignored regions)."""
    sampled = stage_boxes["_frames"]  # gt frames this experiment sampled (E1 changes the sampling)
    mine = [r for r in labels if r["seq"] == seq and r.get("labeller") != MANUAL_PENDING and int(r["gt_frame"]) in sampled]
    frames = {int(r["gt_frame"]) for r in mine}
    out = []
    for cls in FOCUS:
        row = {"seq": seq, "cls": cls, "frames": len(frames),
               "manual_all": sum(int(r[f"{cls}_all"] or 0) for r in mine),
               "manual_outside": sum(int(r[f"{cls}_outside"] or 0) for r in mine)}
        for stage, boxes in stage_boxes.items():
            if stage.startswith("_"):
                continue
            here = [b for b in boxes if b["gt_frame"] in frames and b["cls"] == cls]
            row[f"{stage}_all"] = len(here)
            row[f"{stage}_outside"] = sum(not in_ignored(b["box"], ignored) for b in here)
        out.append(row)
    return out


def conf_bin(conf: float) -> str:
    for low, high in zip(CONF_BINS, CONF_BINS[1:]):
        if low <= conf < high:
            return f"[{low:.2f},{min(high, 1.0):.2f})"
    return f"<{CONF_BINS[0]:.2f}"


# ------------------------------------------------------------------------------------------ model stages (ai image)
def apply_aifix(factory):
    """docker-compose.aifix.yml (TL_AIFIX_AI_BASE set): the worker tracks with LowFpsTrackerFactory, so does S4."""
    if not os.environ.get("TL_AIFIX_AI_BASE"):
        return factory, {}
    from aifix_overlay.config import AifixSettings
    from aifix_overlay.patches import CURRENT_FRAME, LowFpsTrackerFactory

    a = AifixSettings()
    if a.tracker_fix:
        factory = LowFpsTrackerFactory(factory, a.tracker_iou_buffer, a.tracker_high_conf, a.tracker_activation, a.tracker_split)
    return factory, CURRENT_FRAME


def run_models(seq: str, frames: list[dict], raw_conf: float, overlay: dict):
    from trafficlens.ai.engine import TrackerFactory, decode, update_tracker, without_riders
    from trafficlens.ai.models import YoloDetector
    from trafficlens.core.config import get_settings
    from trafficlens.domain.vocabulary import COCO_VEHICLES

    from reid_overlay import overrides

    s = get_settings()
    detector = run_models.detector = getattr(run_models, "detector", None) or overrides.apply_detector_imgsz(
        YoloDetector(s.detector_weights, s.detector_confidence, s.device), overlay["detector_imgsz"])
    factory = overrides.apply_tracker_high_conf(TrackerFactory(s.sample_fps, s.track_timeout_seconds), overlay["track_high_conf"])
    factory, current = apply_aifix(factory)  # current: the frame being tracked, read by SplittingTracker
    tracker = factory.create()  # one fresh tracker per run, as InferenceEngine._state does
    stages = {"S1": [], "S2": [], "S3": [], "S4": []}
    for k, f in enumerate(frames, start=1):
        image = current["image"] = decode(f["jpeg"])
        raw = detector.model.predict(image, conf=raw_conf, device=s.device, verbose=False)[0]
        for xyxy, conf, cls in zip(raw.boxes.xyxy.tolist(), raw.boxes.conf.tolist(), raw.boxes.cls.tolist()):
            name = detector.names[int(cls)]
            stages["S1"].append(box_record(seq, k, f["gt_frame"], COCO_VEHICLES.get(name, OTHER), conf, xyxy, coco=name))
        found = detector.detect(image)
        stages["S2"] += [box_record(seq, k, f["gt_frame"], c, p, b) for c, p, b in found]
        kept = without_riders(found)
        stages["S3"] += [box_record(seq, k, f["gt_frame"], c, p, b) for c, p, b in kept]
        for track_no, c, p, b in update_tracker(tracker, kept, int(f["offset_ms"]) / 1000.0):
            stages["S4"].append(box_record(seq, k, f["gt_frame"], c, p, b, track=track_no))
    return stages, s


def versions() -> dict:
    from importlib import metadata

    out = {}
    for package in ("ultralytics", "trackers", "supervision", "torch", "opencv-python", "opencv-python-headless"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--raw-conf", type=float, default=0.05, help="S1 confidence (all COCO classes)")
    ap.add_argument("--min-frames", type=int, default=None, help="S5 rule; default TL_TRACK_MIN_FRAMES of this container")
    ap.add_argument("--manual", type=Path, default=MANUAL, help="manual counts of label_sheet.py ('' to skip)")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)

    from reid_overlay import overrides

    overlay = overrides.eval_settings()
    rows, vanothers, bins, checks, ingestion, manual_out = [], Counter(), defaultdict(list), {}, {}, []
    labels = []
    if args.manual and args.manual.is_file():
        with args.manual.open(encoding="utf-8") as fh:
            labels = list(csv.DictReader(fh))
    settings = None
    for seq in SEQUENCES:
        dumped = out / f"frames_{seq}.jsonl"
        if not dumped.exists():
            raise SystemExit(f"thiếu {dumped.name}: chạy dump_frames.py trong ảnh simulator trước")
        frames = read_jsonl(dumped)
        gt = load_gt(seq)
        stages, settings = run_models(seq, frames, args.raw_conf, overlay)
        min_frames = args.min_frames if args.min_frames is not None else settings.track_min_frames

        agreement = json.loads((out / "agreement.json").read_text(encoding="utf-8")) if (out / "agreement.json").exists() else {}
        delivered = agreement.get(seq, {}).get("frames_delivered_db")
        ingestion[seq] = {"frames_sampled": len(frames), "frames_delivered_db": delivered,
                          "equal": None if delivered is None else delivered == len(frames)}
        rows.append({"seq": seq, "stage_id": "S0", "stage": "ingestion", "cls": "all", "frames": len(frames),
                     **{f: "" for f in FIELDS[5:]}})
        rows += stage_rows(seq, "S1", "detection_raw", stages["S1"], gt, frames, (*SYSTEM_CLASSES, OTHER), False)
        rows += stage_rows(seq, "S2", "detection_system", stages["S2"], gt, frames, SYSTEM_CLASSES, False)
        rows += stage_rows(seq, "S3", "rider_filter", stages["S3"], gt, frames, SYSTEM_CLASSES, False)
        rows += stage_rows(seq, "S4", "tracking_local_id", stages["S4"], gt, frames, SYSTEM_CLASSES, True)

        check = {"min_frames": min_frames}
        replay_path = out / f"replay_{seq}.json"
        if replay_path.exists():
            replay = json.loads(replay_path.read_text(encoding="utf-8"))["frames"]
            replay_s4, s5 = reid_stage_from_replay(seq, frames, replay, min_frames)
            mine = Counter(b["cls"] for b in stages["S4"])
            theirs = Counter(b["cls"] for b in replay_s4)
            check["s4_boxes_per_class"] = dict(mine)
            check["replay_boxes_per_class"] = dict(theirs)
            check["s4_matches_replay"] = mine == theirs
            rows += stage_rows(seq, "S5", "reid_feature", s5, gt, frames, TRACK_TYPES, True)
        else:
            check["s4_matches_replay"] = None
            check["note"] = "chưa có replay_<seq>.json (export_tracks_mot.py): S5 chưa đo"
            s5 = None
        s6 = None

        persisted_path, db_path = out / "pred_persisted.csv", out / "db_tracks.csv"
        if persisted_path.exists() and db_path.exists():
            db = [r for r in read_csv(db_path) if r["seq"] == seq]
            types = {r["id"]: r["vehicle_type"] for r in db}
            s6 = [box_record(seq, int(r["k"]), int(r["gt_frame"]), r["cls"], float(r["conf"]),
                             (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])), track=r["track"])
                  for r in read_csv(persisted_path) if r["seq"] == seq]
            qdrant = None
            vectors_path = out / "reid_tracks.jsonl"
            if vectors_path.exists():
                run_id = agreement.get(seq, {}).get("run_id")
                qdrant = Counter(v.get("vehicle_type") for v in read_jsonl(vectors_path) if v.get("run_id") == run_id)
            s6_rows = stage_rows(seq, "S6", "index", s6, gt, frames, TRACK_TYPES, True, qdrant)
            db_count = Counter(types.values())
            for r in s6_rows:  # tracks of S6 = PostgreSQL rows (a track with no replayed box would be missed otherwise)
                r["tracks"] = sum(db_count.values()) if r["cls"] == "all" else db_count.get(r["cls"], 0)
            rows += s6_rows
            if s5 is not None:
                s5_tracks = Counter(voted_types(s5).values())
                check["s5_tracks_per_class"] = dict(s5_tracks)
                check["s6_tracks_per_class"] = dict(db_count)
                check["s5_equals_s6"] = s5_tracks == db_count
        checks[seq] = check

        sys_conf = settings.detector_confidence
        if labels:
            per_stage = {"S1": stages["S1"], "S1sys": [b for b in stages["S1"] if b["conf"] >= sys_conf],
                         "S2": stages["S2"], "S3": stages["S3"], "S4": stages["S4"],
                         "_frames": {f["gt_frame"] for f in frames}}
            if s5 is not None:
                per_stage["S5"] = s5
            if s6 is not None:
                per_stage["S6"] = s6
            manual_out += manual_rows(seq, labels, per_stage, gt.ignored)
        for f in frames:
            s1 = [b for b in stages["S1"] if b["gt_frame"] == f["gt_frame"]]
            for g in gt.frames.get(f["gt_frame"], []):
                if in_ignored(g.box, gt.ignored):
                    continue
                for label, threshold in (("raw", args.raw_conf), ("system", sys_conf)):
                    name, _conf = assigned_class(g, s1, threshold)
                    vanothers[(seq, g.raw_type or g.cls, label, name)] += 1
        for b in stages["S1"]:
            if b["coco"] in FOCUS:
                bins[(seq, b["coco"], conf_bin(b["conf"]))].append(b["box"][3] - b["box"][1])

    rows += pooled_rows([r for r in rows if r["stage_id"] != "S0"])
    rows.append({"seq": "ALL", "stage_id": "S0", "stage": "ingestion", "cls": "all",
                 "frames": sum(v["frames_sampled"] for v in ingestion.values()), **{f: "" for f in FIELDS[5:]}})
    write_csv(out / "diagnose_classes.csv", rows, FIELDS)

    vo_rows = [{"seq": seq, "raw_type": raw, "threshold": label, "yolo_class": name, "gt_boxes": n}
               for (seq, raw, label, name), n in sorted(vanothers.items())]
    totals = Counter()
    for (seq, raw, label, name), n in vanothers.items():
        totals[("ALL", raw, label, name)] += n
    vo_rows += [{"seq": seq, "raw_type": raw, "threshold": label, "yolo_class": name, "gt_boxes": n}
                for (seq, raw, label, name), n in sorted(totals.items())]
    write_csv(out / "diagnose_vanothers.csv", vo_rows, ["seq", "raw_type", "threshold", "yolo_class", "gt_boxes"])

    bin_rows = [{"seq": seq, "coco": coco, "conf_bin": b, "boxes": len(h), "median_height_px": round(median(h), 1)}
                for (seq, coco, b), h in sorted(bins.items())]
    write_csv(out / "diagnose_conf_bins.csv", bin_rows, ["seq", "coco", "conf_bin", "boxes", "median_height_px"])

    if manual_out:
        totals_m: dict = {}
        for r in manual_out:
            acc = totals_m.setdefault(r["cls"], {"seq": "ALL", "cls": r["cls"]})
            for k, v in r.items():
                if k not in ("seq", "cls"):
                    acc[k] = acc.get(k, 0) + v
        manual_out += list(totals_m.values())
        fields = list(dict.fromkeys(k for r in manual_out for k in r))
        write_csv(out / "diagnose_manual.csv", manual_out, fields)

    write_json(out / "diagnose.json", {
        "stages": [{"id": i, "name": n} for i, n in STAGES],
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in {
            "detector_weights": settings.detector_weights, "detector_confidence": settings.detector_confidence,
            "device": settings.device, "sample_fps": settings.sample_fps,
            "track_timeout_seconds": settings.track_timeout_seconds, "track_min_frames": settings.track_min_frames,
        }.items()},
        "raw_conf": args.raw_conf, "eval_overlay": overlay, "versions": versions(),
        "manual_labels": {"file": str(args.manual) if labels else None,
                          "labeller": sorted({r.get("labeller", "") for r in labels}),
                          "note": "counts on the same frames, not a box-level recall"},
        "ingestion": ingestion, "checks": checks,
        "files": ["diagnose_classes.csv", "diagnose_vanothers.csv", "diagnose_conf_bins.csv"]
                 + (["diagnose_manual.csv"] if manual_out else []),
    })
    for seq, check in checks.items():
        print(f"[{seq}] S4 = replay: {check.get('s4_matches_replay')}  S5 = S6: {check.get('s5_equals_s6')}")
    bad = [seq for seq, c in checks.items() if c.get("s4_matches_replay") is False]
    if bad:
        print(f"[CẢNH BÁO] S4 khác replay của worker ở {bad}: cấu hình container khác lượt đã chạy? (xem diagnose.json)")
    return 2 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
