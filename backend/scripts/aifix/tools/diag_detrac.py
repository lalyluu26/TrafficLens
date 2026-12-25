"""Offline tracker variants on the exact UA-DETRAC frames of an experiment (frames_<SEQ>.jsonl), written as
pseudo-experiments for eval_tracking.py: <eval>/_trk_<name>/{frames.json, pred_tracker.csv, pred_persisted.csv}.
Detector + without_riders + update_tracker are the AI worker's own functions; only the ByteTrack arguments change."""
from __future__ import annotations
import argparse, base64, csv, json, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np
from trafficlens.ai.engine import update_tracker, without_riders
from trafficlens.domain.vocabulary import COCO_VEHICLES
from trackers import ByteTrackTracker
from trackers.utils.iou import BIoU, IoU

VARIANTS = {
    "orig": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5, iou=IoU()),
    "high03": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.3, iou=IoU()),
    "biou03": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5, iou=BIoU(0.3)),
    "biou03_high03": dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3, iou=BIoU(0.3)),
    "biou05_high03": dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3, iou=BIoU(0.5)),
}
SPLIT = {f"biou05_high03_split{round(t * 100)}": t for t in (0.6, 0.7, 0.8, 0.9)}  # + SplittingTracker of the overlay (-v backend/scripts/aifix:/aifix)
VARIANTS |= {name: VARIANTS["biou05_high03"] for name in SPLIT}
FIELDS = ["seq", "k", "gt_frame", "offset_ms", "track", "cls", "conf", "x1", "y1", "x2", "y2"]

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--eval-root", required=True)
ap.add_argument("--conf", default="0.35,0.15"); ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--fps", type=float, default=2)
ap.add_argument("--only", default="", help="comma-separated variant names")
a = ap.parse_args()
src, root = Path(a.src), Path(a.eval_root)
from ultralytics import YOLO
model = YOLO("/models/yolov8n.pt"); names = model.names; keep = [i for i, n in names.items() if n in COCO_VEHICLES]
seqs = {}
for f in sorted(src.glob("frames_*.jsonl")):
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    seqs[f.stem[len("frames_"):]] = rows
for conf in [float(c) for c in a.conf.split(",")]:
    raw, images = {}, {}
    for seq, rows in seqs.items():
        raw[seq], images[seq] = [], []
        for r in rows:
            img = cv2.imdecode(np.frombuffer(base64.b64decode(r["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
            images[seq].append(img)
            p = model.predict(img, conf=conf, classes=keep, imgsz=a.imgsz, verbose=False)[0]
            raw[seq].append(without_riders([(COCO_VEHICLES[names[int(c)]], float(s), tuple(float(v) for v in b))
                                           for b, s, c in zip(p.boxes.xyxy.tolist(), p.boxes.conf.tolist(), p.boxes.cls.tolist())]))
    for name, kw in VARIANTS.items():
        if a.only and name not in a.only.split(","):
            continue
        out = root / (f"_trk_c{round(conf*100):02d}_{name}" + (f"_i{a.imgsz}" if a.imgsz != 640 else ""))
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy(src / "frames.json", out / "frames.json")
        tracker_rows, persisted_rows, stats = [], [], Counter()
        for seq, rows in seqs.items():
            tr = ByteTrackTracker(lost_track_buffer=90, frame_rate=a.fps, minimum_consecutive_frames=1, **kw)
            current = {}
            if name in SPLIT:
                sys.path.insert(0, "/aifix")
                from aifix_overlay.patches import CURRENT_FRAME as current, SplittingTracker
                tr = SplittingTracker(tr, SPLIT[name])
            obs = defaultdict(list)
            for k, (r, dets) in enumerate(zip(rows, raw[seq])):
                current["image"] = images[seq][k]
                for tid, cls, p, box in update_tracker(tr, dets, r["offset_ms"] / 1000.0):
                    row = {"seq": seq, "k": k + 1, "gt_frame": r["gt_frame"], "offset_ms": r["offset_ms"], "track": tid,
                           "cls": cls, "conf": round(p, 4), **dict(zip(("x1", "y1", "x2", "y2"), [round(v, 1) for v in box]))}
                    tracker_rows.append(row); obs[tid].append(row)
            for tid, items in obs.items():
                if len(items) < 2:  # TL_TRACK_MIN_FRAMES
                    stats["dropped_1frame"] += 1; continue
                votes = Counter(); [votes.update({i["cls"]: i["conf"]}) for i in items]
                cls = votes.most_common(1)[0][0]; stats[f"tracks_{cls}"] += 1
                persisted_rows += [{**i, "track": f"{seq}_{tid}", "cls": cls} for i in items]
        for level, rows in (("tracker", tracker_rows), ("persisted", persisted_rows)):
            with (out / f"pred_{level}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
        (out / "variant.json").write_text(json.dumps({"conf": conf, "imgsz": a.imgsz, "fps": a.fps, "tracker": name,
            "kwargs": {k: (type(v).__name__ + (f"({v.buffer_ratio})" if hasattr(v, "buffer_ratio") else "") if k == "iou" else v) for k, v in kw.items()},
            "stats": dict(stats), "source_frames": src.name}, indent=1))
        print(out.name, dict(stats), flush=True)
