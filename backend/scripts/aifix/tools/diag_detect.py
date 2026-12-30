"""Why are motorbikes / people missing? Runs the AI worker's own detector + without_riders + ByteTrack on frames
sampled like the simulator (fps, max width 960, JPEG q80), for a grid of imgsz / confidence.

docker run --rm -v trafficlens_object-store:/objects:ro -v trafficlens_model-cache:/models:ro -v <scratch>:/w \
  -e YOLO_CONFIG_DIR=/tmp/yolo trafficlens-ai python /w/diag_detect.py /objects/videos/a.mp4 ... --out /w/diag.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from trafficlens.ai.engine import TrackerFactory, update_tracker, without_riders
from trafficlens.domain.vocabulary import COCO_VEHICLES


def frames_of(path: str, fps: float, max_w: int = 960, quality: int = 80) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in range(int(n / vfps * fps)):
        idx = int(round(k * vfps / fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out.append((int(k * 1000 / fps), cv2.imdecode(buf, cv2.IMREAD_COLOR)))
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--imgsz", default="640,960,1280")
    ap.add_argument("--conf", default="0.35,0.25,0.15")
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO("/models/yolov8n.pt")
    names = model.names
    keep = [i for i, n in names.items() if n in COCO_VEHICLES]
    results = []
    for video in a.videos:
        frames = frames_of(video, a.fps)
        h, w = frames[0][1].shape[:2]
        for imgsz in [int(x) for x in a.imgsz.split(",")]:
            # one pass at the lowest confidence, then filter: same boxes as predict(conf=c) for c >= lowest
            low = min(float(c) for c in a.conf.split(","))
            raw = []
            t0 = time.perf_counter()
            for off, img in frames:
                r = model.predict(img, conf=low, classes=keep, imgsz=imgsz, verbose=False)[0]
                raw.append([(COCO_VEHICLES[names[int(c)]], float(p), tuple(float(v) for v in b))
                            for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())])
            ms = (time.perf_counter() - t0) * 1000 / len(frames)
            for conf in [float(c) for c in a.conf.split(",")]:
                det_count: Counter = Counter()
                tracker = TrackerFactory(int(a.fps), 3.0).create()
                per_track: dict[int, Counter] = defaultdict(Counter)
                seen: Counter = Counter()
                for (off, img), dets in zip(frames, raw):
                    found = without_riders([d for d in dets if d[1] >= conf])
                    det_count.update(d[0] for d in found)
                    for tid, cls, p, box in update_tracker(tracker, found, off / 1000.0):
                        per_track[tid][cls] += p
                        seen[tid] += 1
                kept = Counter(c.most_common(1)[0][0] for tid, c in per_track.items() if seen[tid] >= a.min_frames)
                results.append({
                    "video": video.rsplit("/", 1)[-1], "frame": f"{w}x{h}", "frames": len(frames), "imgsz": imgsz,
                    "conf": conf, "ms_per_frame": round(ms, 1),
                    "detections_per_frame": {k: round(v / len(frames), 2) for k, v in sorted(det_count.items())},
                    "tracks_ge_min_frames": dict(sorted(kept.items())),
                })
                print(json.dumps(results[-1]), flush=True)
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
