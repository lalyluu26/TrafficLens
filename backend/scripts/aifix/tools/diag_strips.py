"""Ảnh cắt theo thời gian của từng track (một hàng = một track), để xem một track có gộp nhiều xe khác nhau không.
Cùng cách chạy trong container như diag_detect.py. Ghi <out>/<video>_<biến thể>_<trang>.jpg và in thống kê khoảng trống."""
from __future__ import annotations
import argparse, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/w")
from diag_detect import frames_of
from trafficlens.ai.engine import update_tracker, without_riders
from trafficlens.domain.vocabulary import COCO_VEHICLES
from trackers import ByteTrackTracker
from trackers.utils.iou import BIoU, IoU

LOW = dict(track_activation_threshold=0.25, high_conf_det_threshold=0.3)
VARIANTS = {  # name: (lost seconds, ByteTrack arguments)
    "orig": (3.0, dict(track_activation_threshold=0.3, high_conf_det_threshold=0.5, iou=IoU())),
    "low_iou": (3.0, dict(**LOW, iou=IoU())),
    "biou03": (3.0, dict(**LOW, iou=BIoU(0.3))),
    "biou05": (3.0, dict(**LOW, iou=BIoU(0.5))),
    "biou05_lost1": (1.0, dict(**LOW, iou=BIoU(0.5))),
    "biou03_lost1": (1.0, dict(**LOW, iou=BIoU(0.3))),
}
ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--fps", type=float, default=2)
ap.add_argument("--imgsz", type=int, default=960); ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--variants", default=",".join(VARIANTS)); ap.add_argument("--sheets", default="orig,biou05"); ap.add_argument("--out", required=True)
a = ap.parse_args()
from ultralytics import YOLO
model = YOLO("/models/yolov8n.pt"); names = model.names; keep = [i for i, n in names.items() if n in COCO_VEHICLES]
frames, raw = frames_of(a.video, a.fps), []
for _, img in frames:
    r = model.predict(img, conf=a.conf, classes=keep, imgsz=a.imgsz, verbose=False)[0]
    raw.append(without_riders([(COCO_VEHICLES[names[int(c)]], float(p), tuple(float(v) for v in b))
               for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]))
print("detections", dict(Counter(d[0] for ds in raw for d in ds)))
for name in a.variants.split(","):
    lost, kw = VARIANTS[name]
    tr = ByteTrackTracker(lost_track_buffer=int(lost * 30), frame_rate=a.fps, minimum_consecutive_frames=1, **kw)
    obs = defaultdict(list)
    for k, ((off, _), dets) in enumerate(zip(frames, raw)):
        for tid, cls, p, box in update_tracker(tr, dets, off / 1000.0):
            obs[tid].append((k, off, cls, p, box))
    kept = {t: o for t, o in obs.items() if len(o) >= 2}
    gaps = [(b[1] - c[1]) / 1000 for o in kept.values() for c, b in zip(o, o[1:])]
    print(f"{name:14} tracks>=2={len(kept)} 1-frame={len(obs) - len(kept)} {dict(Counter(Counter(x[2] for x in o).most_common(1)[0][0] for o in kept.values()))}"
          f" links={len(gaps)} gap>0.5s={sum(g > 0.75 for g in gaps)} span>=8s={sum(o[-1][1] - o[0][1] >= 8000 for o in kept.values())}", flush=True)
    if name not in a.sheets.split(","):
        continue
    H, W, PER = 84, 96, 14; rows = []
    for tid, o in sorted(kept.items(), key=lambda x: -len(x[1])):
        pick = o if len(o) <= PER else [o[int(i)] for i in np.linspace(0, len(o) - 1, PER)]
        row = np.full((H + 14, 70 + PER * W, 3), 255, np.uint8)
        cv2.putText(row, f"#{tid}", (2, 30), 0, 0.5, (0, 0, 0), 1); cv2.putText(row, f"n={len(o)}", (2, 55), 0, 0.45, (0, 0, 0), 1)
        for i, (k, off, cls, p, (x1, y1, x2, y2)) in enumerate(pick):
            c = frames[k][1][max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if c.size:
                s = min((W - 4) / c.shape[1], (H - 2) / c.shape[0]); c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
                row[1:1 + c.shape[0], 70 + i * W:70 + i * W + c.shape[1]] = c
            cv2.putText(row, f"{off / 1000:.1f} {cls[:3]}", (70 + i * W, H + 11), 0, 0.38, (0, 0, 180), 1)
        rows.append(row)
    for n in range(0, len(rows), 14):
        cv2.imwrite(str(Path(a.out) / f"{Path(a.video).stem[-5:]}_{name}_{n // 14 + 1}.jpg"), np.vstack(rows[n:n + 14]), [cv2.IMWRITE_JPEG_QUALITY, 85])
