"""Revisit small vehicles on the roadside with a fresh ByteTrack per crop."""
import argparse
import json
import os
from pathlib import Path

from common import BACKEND, ROOT, RAW, videos, source, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT/"videos.json")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--regions", type=Path, default=ROOT/"regions.json")
    p.add_argument("--weights", type=Path, default=BACKEND/"data/validation-yolov8n.pt")
    p.add_argument("--out", type=Path, default=ROOT/"work/tracks")
    p.add_argument("--only", nargs="+", help="Repeat selected regions from the batch")
    args = p.parse_args()
    names = videos(args.config)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT/"work/yolo"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(3)
    for video, regions in json.loads(args.regions.read_bytes()).items():
        if video not in names or (args.only and video not in args.only):
            continue
        folder = source(args.raw, video)
        tracks = {}
        for i, (x, y, r, b, first, last) in enumerate(regions):
            model = YOLO(str(args.weights))
            for n in range(first, last+1, 2 if last-first<200 else 5):
                path = folder / f"img{n:05}.jpg"
                image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                result = model.track(image[y:b,x:r], persist=True, tracker="bytetrack.yaml",
                                     classes=[3], conf=.10, imgsz=480, verbose=False,
                                     device="0" if torch.cuda.is_available() else "cpu")[0]
                if result.boxes.is_track:
                    for a, d, c, e, tid, score, _ in result.boxes.data.cpu().tolist():
                        box = [round(a+x), round(d+y), round(c+x), round(e+y)]
                        tracks.setdefault(f"r{i}_{int(tid)}", []).append([n, box, round(score, 4)])
            print(video, i, {k:len(v) for k,v in tracks.items()}, flush=True)
        write_json(args.out/f"{video}.roi.json",tracks)


if __name__ == "__main__":
    main()
