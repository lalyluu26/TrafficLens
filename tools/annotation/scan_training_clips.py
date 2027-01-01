"""Local-only, deduplicated vehicle and person track extraction for draft annotations."""
import argparse
import hashlib
import os
from pathlib import Path

from common import BACKEND, ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("movies", nargs="+", type=Path)
    args = parser.parse_args()
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "work/yolo")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    weights = BACKEND / "data/validation-yolov8n.pt"
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    sources = {}
    for movie in args.movies:
        with movie.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        sources.setdefault(digest, []).append(movie)
    for digest, movies in sources.items():
        name = "clip_" + digest[:8]
        folder = dest / "images" / name
        folder.mkdir(parents=True)
        cap = cv2.VideoCapture(str(movies[0]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise RuntimeError(movies[0])
        n = 0
        model = YOLO(str(weights))
        frames = []
        while cap.grab():
            n += 1
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms <= 0 and n > 1:
                ms = (n - 1) * 1000 / fps
            if ms + 0.01 < len(frames) * 200:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise RuntimeError((name, n))
            height, width = image.shape[:2]
            idx = len(frames) + 1
            (folder / f"img{idx:05d}.jpg").write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes())
            result = model.track(image, persist=True, tracker="bytetrack.yaml", classes=[0,1,2,3,5,7],
                                 conf=.15, imgsz=960, device="cpu", verbose=False)[0]
            detections = []
            if result.boxes.is_track:
                for x,y,r,b,tid,score,cls in result.boxes.data.cpu().tolist():
                    box = [max(0,min(round(v),lim)) for v,lim in zip((x,y,r,b),(width,height,width,height))]
                    if box[0] < box[2] and box[1] < box[3]:
                        detections.append([int(tid), int(cls), round(score,4), box])
            frames.append(dict(frame=idx, sourceFrame=n, ms=round(ms,3), detections=detections))
            if idx % 100 == 0 or idx == 1:
                print(name,idx,n,ms,width,height,len(detections),flush=True)
        cap.release()
        if n < 1 or abs(len(frames)-n*5/fps)>3:
            raise ValueError((name,n,len(frames),fps))
        write_json(dest/(name+".json"),dict(video_id=name, source_sha256=digest, sources=[m.name for m in movies],
                    sourceFrames=n,sourceFps=fps, width=width,height=height,fps=5,
                    weights=weights.name,images=frames))
        print("FINISHED", name, len(frames), flush=True)


if __name__ == "__main__":
    main()
