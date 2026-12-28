"""Prepare motorcycle-only additions from the two local offline camera clips.

Outputs a staging batch. Existing samples and annotations are never rewritten.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from common import ROOT, DATA, write_json
from prepare import rank, unique_motos

NAMES = ("camera1_offline_1", "camera2_offline_1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "work/offline")
    parser.add_argument("--out", type=Path, default=ROOT / "work/offline-additions")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1 or args.out.exists():
        parser.error("Choose a positive sample count and a new output folder")
    for name in NAMES:
        if not (args.source / (name+".mp4")).is_file():
            parser.error(f"Missing {name}.mp4")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "work/yolo"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True)
    batch = dict(videos=[], samples=[])
    for name in NAMES:
        movie = args.source / (name+".mp4")
        cap = cv2.VideoCapture(str(movie))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = (round(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0:
            raise ValueError(f"Cannot read {movie}")
        folder = args.out / "images" / name
        folder.mkdir(parents=True)
        model = YOLO(str(ROOT.parents[1] / "backend/data/validation-yolov8n.pt"))
        tracks = {}
        n = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            n += 1
            (folder / f"img{n:05}.jpg").write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
            if n % 2 == 0:
                continue
            result = model.track(image, persist=True, tracker="bytetrack.yaml", classes=[3],
                                 conf=.10, imgsz=640, device="0" if torch.cuda.is_available() else "cpu",
                                 verbose=False)[0]
            if result.boxes.is_track:
                for x,y,r,b,tid,score,_ in result.boxes.data.cpu().tolist():
                    box = [max(0,min(round(v),lim)) for v,lim in zip((x,y,r,b),(width,height,width,height))]
                    if box[2] > box[0] and box[3] > box[1]:
                        tracks.setdefault(str(int(tid)), []).append([n,box,round(score,4)])
            if n % 100 == 1:
                print(name,n,"frames",len(tracks),"tracks",flush=True)
        cap.release()
        write_json(args.out / (name+".tracks.json"), tracks)
        valid = unique_motos({},tracks)
        shots, _ = rank(folder,valid)
        # Prefer visible, longer tracks, then sample reproducibly.
        eligible = sorted(k for k in shots if len(valid[k]) >= 5 and
                          max((v["bbox"][2]-v["bbox"][0])*(v["bbox"][3]-v["bbox"][1]) for v in shots[k]) >= 400)
        ids = random.Random(f"{args.seed}/{name}").sample(eligible,min(args.count,len(eligible)))
        for tid in ids:
            views = shots[tid]
            batch["samples"].append(dict(sample_id=hashlib.sha256(f"{name}/{tid}".encode()).hexdigest()[:16],
                video_id=name,track_id=tid,**views[0],timestamp=round((views[0]["frame_id"]-1)/fps,3),
                views=views,initial=dict(vehicle_type="motorcycle",color="unknown",direction="unknown",
                shirt_color="unknown",helmet_color="unknown",riders="unknown"),
                track_frames={str(f):box for f,(box,_) in valid[tid].items()}))
        batch["videos"].append(dict(video_id=name,frames=n,fps=fps,width=width,height=height,
            weather="unknown",xml_tracks=0,detected_motos=len(valid),samples=len(ids),cars=0,motos=len(ids),
            source_sha256=hashlib.sha256(movie.read_bytes()).hexdigest()))
        write_json(args.out / "additions.json",batch)
        print(name,"selected",len(ids),flush=True)


if __name__ == "__main__":
    main()
