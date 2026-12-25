"""Tracker variants on the same detections (low fps association). Same container command as diag_detect.py."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/w")
from diag_detect import frames_of
from trafficlens.ai.engine import update_tracker, without_riders
from trafficlens.domain.vocabulary import COCO_VEHICLES
from trackers import ByteTrackTracker
from trackers.utils.iou import BIoU, IoU

VARIANTS = {
    "orig(act.3,high.5,IoU)": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5, iou=IoU()),
    "high.3": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.3, iou=IoU()),
    "BIoU.3": dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5, iou=BIoU(0.3)),
    "BIoU.3+high.3+act.25": dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3, iou=BIoU(0.3)),
    "BIoU.5+high.3+act.25": dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3, iou=BIoU(0.5)),
}

ap = argparse.ArgumentParser(); ap.add_argument("videos", nargs="+"); ap.add_argument("--fps", default="2,4")
ap.add_argument("--imgsz", default="640,960"); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", required=True)
a = ap.parse_args()
from ultralytics import YOLO
model = YOLO("/models/yolov8n.pt"); names = model.names; keep = [i for i, n in names.items() if n in COCO_VEHICLES]
res = []
for video in a.videos:
    for fps in [float(x) for x in a.fps.split(",")]:
        frames = frames_of(video, fps)
        for imgsz in [int(x) for x in a.imgsz.split(",")]:
            raw = []
            for off, img in frames:
                r = model.predict(img, conf=a.conf, classes=keep, imgsz=imgsz, verbose=False)[0]
                raw.append(without_riders([(COCO_VEHICLES[names[int(c)]], float(p), tuple(float(v) for v in b))
                            for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]))
            for name, kw in VARIANTS.items():
                tr = ByteTrackTracker(lost_track_buffer=90, frame_rate=fps, minimum_consecutive_frames=1, **kw)
                cls_votes = defaultdict(Counter); seen = Counter()
                for (off, _), dets in zip(frames, raw):
                    for tid, cls, p, box in update_tracker(tr, dets, off / 1000.0):
                        cls_votes[tid][cls] += p; seen[tid] += 1
                kept = Counter(c.most_common(1)[0][0] for t, c in cls_votes.items() if seen[t] >= 2)
                single = Counter(c.most_common(1)[0][0] for t, c in cls_votes.items() if seen[t] < 2)
                res.append({"video": video.rsplit("/", 1)[-1], "fps": fps, "imgsz": imgsz, "conf": a.conf, "tracker": name,
                            "tracks>=2": dict(sorted(kept.items())), "1-frame": dict(sorted(single.items()))})
                print(json.dumps(res[-1]), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
