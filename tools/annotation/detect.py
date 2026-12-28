"""One ByteTrack instance per video. Only motorcycle detections enter the tracker."""
import argparse
import os
from pathlib import Path

from common import ROOT, BACKEND, RAW, source, videos, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "videos.json")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=BACKEND / "data/validation-yolov8n.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "work/tracks")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.stride < 1 or not args.weights.is_file():
        parser.error("Kiểm tra --weights và --stride")
    names = videos(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "work/yolo"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    for video in names:
        directory = source(args.raw, video)
        target = args.out / f"{video}.json"
        frames = sorted(directory.glob("img?????.jpg"))
        if not frames or len(frames) != int(frames[-1].stem[3:]):
            raise ValueError(f"Thiếu frame {video}")
        print(video, device, len(frames), flush=True)
        model = YOLO(str(args.weights))
        tracks = {}
        for path in frames[::args.stride]:
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(str(path))
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[3],
                                 conf=.10, imgsz=args.size, device=device, verbose=False)[0]
            if result.boxes.is_track:
                for x1, y1, x2, y2, tid, conf, _ in result.boxes.data.cpu().tolist():
                    box = [round(v) for v in (x1, y1, x2, y2)]
                    tracks.setdefault(str(int(tid)), []).append([int(path.stem[3:]), box, round(conf, 4)])
        write_json(target, dict(video=video, frames=len(frames), stride=args.stride, tracks=tracks))
        print(video, len(tracks), "raw tracks", flush=True)


if __name__ == "__main__":
    main()
