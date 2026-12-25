"""Bước 1 của phép chấm "nối đúng / nối nhầm" trên video không có nhãn: chạy bộ phát hiện của AI worker ở ~30 ảnh/giây và lưu
mọi phát hiện (<out>/<video>.dets.json). Khung của lượt 2 ảnh/giây (đúng công thức của simulator) được đánh dấu "s": 1.
Cùng cách chạy trong container như diag_detect.py; chấm bằng pseudo_gt_eval.py."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
from trafficlens.ai.engine import without_riders
from trafficlens.domain.vocabulary import COCO_VEHICLES

ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--fps", type=float, default=2); ap.add_argument("--dense", type=float, default=30)
ap.add_argument("--imgsz", type=int, default=960); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", required=True)
a = ap.parse_args()
from ultralytics import YOLO
model = YOLO("/models/yolov8n.pt"); names = model.names; keep = [i for i, n in names.items() if n in COCO_VEHICLES]
cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
sparse = {int(round(k * vfps / a.fps)) for k in range(int(n / vfps * a.fps))}
step = max(1, round(vfps / a.dense)); rows = []; idx = -1
while cap.grab():
    idx += 1
    if idx % step and idx not in sparse:
        continue
    ok, img = cap.retrieve()
    if not ok:
        break
    if img.shape[1] > 960:
        img = cv2.resize(img, (960, round(img.shape[0] * 960 / img.shape[1])), interpolation=cv2.INTER_AREA)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
    r = model.predict(img, conf=a.conf, classes=keep, imgsz=a.imgsz, verbose=False)[0]
    dets = without_riders([(COCO_VEHICLES[names[int(c)]], float(p), tuple(float(v) for v in b))
                           for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())])
    rows.append({"idx": idx, "t": idx / vfps, "s": int(idx in sparse), "dets": [[c, round(p, 4), [round(v, 1) for v in b]] for c, p, b in dets]})
    if idx in sparse:
        cv2.imwrite(str(Path(a.out) / f"{Path(a.video).stem}_{idx:05d}.jpg"), img)
(Path(a.out) / f"{Path(a.video).stem}.dets.json").write_text(json.dumps({"video": a.video, "vfps": vfps, "imgsz": a.imgsz, "conf": a.conf, "frames": rows}))
print(a.video, "frames", len(rows), "sparse", sum(r["s"] for r in rows), "dets", sum(len(r["dets"]) for r in rows))
