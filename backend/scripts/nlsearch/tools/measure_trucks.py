"""How well are trucks recognised on the three-camera truck videos, with and without the nlsearch overlay?

Ground truth: boxes and vehicle ids of kaggle thurdayafternoon/vehicle-reid-mtmc-output (label_test_system), and the
vehicle types in truck3cam_types.csv. The dataset has no types: they were assigned by Claude from pictures and still
need a human review. "van" (minibus, panel van) and "pickup" have no clear class, so they are reported but not scored.
Only the 176 vehicles labelled in all three cameras have a type; other vehicles in the videos are ignored.

  detect  --camera N   boxes of both detectors on one of every 20 video frames (frames/, 960 px wide), cached
  types   --camera N   CLIP type scores of the pictures the engine would choose, per labelled vehicle, cached
  score                every labelled vehicle once per camera; the vehicle is followed by its true id, not by a tracker
  engine  --camera N   the real engine (both YOLO, DeepSORT, OSNet, CLIP) on --seconds of video at --fps (default
                       stack: 1), then the vote over a track that TrackAggregator makes

Run from the repository root; detect, types and engine need ultralytics, transformers and pydantic-settings, score runs in backend/.venv:
  python -X utf8 backend/scripts/nlsearch/tools/measure_trucks.py <command> [--camera 1|2|3] [--threads 4] [--fps 2]
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(BACKEND), str(BACKEND / "scripts" / "nlsearch")]
DATA = BACKEND / "data" / "eval" / "truck3cam"
LABELS = {1: "cam1_new.txt", 2: "cam2_new.txt", 3: "cam3.txt"}
VIDEO_FPS, STEP, SCALE = 10, 20, 960 / 1920
BASE, COCO = ("models/yolo_weight.pt", 0.4), ("yolov8n.pt", 0.2)
CLIP = "openai/clip-vit-base-patch32"
SCORED = ("truck", "car", "bus")


class Clip:
    """The CLIP weights of the app through transformers (the app loads the same model with sentence-transformers)."""

    def __init__(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        self.model = CLIPModel.from_pretrained(CLIP).eval()
        self.processor, self.tokenizer = CLIPImageProcessor.from_pretrained(CLIP), CLIPTokenizerFast.from_pretrained(CLIP)

    def embed_images(self, images):
        import torch
        from PIL import Image

        pixels = self.processor(images=[Image.fromarray(i[:, :, ::-1]) for i in images], return_tensors="pt")
        with torch.inference_mode():
            return self._unit(self.model.visual_projection(self.model.vision_model(**pixels).pooler_output))

    def embed_prompts(self, prompts):
        import torch

        tokens = self.tokenizer(prompts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            return self._unit(self.model.text_projection(self.model.text_model(**tokens).pooler_output))

    embed_texts = embed_prompts

    @staticmethod
    def _unit(x):
        return (x / x.norm(dim=-1, keepdim=True)).numpy()


def yolo(weights: str, confidence: float):
    from trafficlens.ai.models import YoloDetector

    return YoloDetector(str(BACKEND / weights), confidence, "cpu")


def vehicle_types() -> dict[int, str]:
    with (Path(__file__).parent / "truck3cam_types.csv").open(encoding="utf-8") as f:
        return {int(r["vehicle_id"]): r["type"] for r in csv.DictReader(f)}


def read_truth(camera: int, known) -> dict[int, list]:
    """video frame (from 1) → [(vehicle, box in 960 px)]"""
    truth = defaultdict(list)
    with (DATA / LABELS[camera]).open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and int(row[1]) in known:
                x, y, w, h = (float(v) * SCALE for v in row[2:6])
                truth[int(row[0])].append((int(row[1]), (x, y, x + w, y + h)))
    return truth


def detect(camera: int) -> None:
    detectors = {"base": yolo(*BASE), "coco": yolo(*COCO)}
    out, start = {}, time.perf_counter()
    for file in sorted((DATA / "frames").glob(f"c{camera}_*.jpg")):
        image = cv2.imread(str(file))
        out[file.stem] = {name: d.detect(image) for name, d in detectors.items()}
    (DATA / f"detections_c{camera}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"camera {camera}: {len(out)} frames in {time.perf_counter() - start:.0f}s", flush=True)


def load(camera: int, known) -> list:
    truth = read_truth(camera, known)
    frames = []
    for stem, found in json.loads((DATA / f"detections_c{camera}.json").read_text(encoding="utf-8")).items():
        number = (int(stem.split("_")[1]) - 1) * STEP + 1
        frames.append((stem, truth.get(number, []), {k: [(c, p, tuple(b)) for c, p, b in v] for k, v in found.items()}))
    return frames


def overlay_boxes(found) -> list:
    from nlsearch_overlay.config import NlsearchSettings
    from nlsearch_overlay.detector import merge

    s = NlsearchSettings()
    return merge(found["base"], [d for d in found["coco"] if d[1] >= s.second_confidence], s.same_iou)


def match(box, boxes):
    from nlsearch_overlay.detector import iou

    best = max(boxes, key=lambda d: iou(d[2], box), default=None)
    return best if best is not None and iou(best[2], box) >= 0.5 else None


def types(camera: int) -> None:
    from nlsearch_overlay.detector import FOUR_WHEELS
    from nlsearch_overlay.vehicle_type import TypePrompts

    from trafficlens.ai.engine import InferenceEngine, _RunState, crop_box, quality
    from trafficlens.core.config import Settings

    fields = Settings.model_fields
    rules = SimpleNamespace(max_embeddings=fields["max_shot_embeddings"].default, improvement=1.15, min_quality_ratio=0.85, min_shot_gap_ms=500)
    state, crops, owner = _RunState(tracker=None), [], []
    for stem, truth, found in load(camera, vehicle_types()):
        boxes, image = overlay_boxes(found), None
        for vehicle, box in truth:
            hit = match(box, boxes)
            if hit is None or hit[0] not in FOUR_WHEELS:
                continue
            image = cv2.imread(str(DATA / "frames" / f"{stem}.jpg")) if image is None else image
            if InferenceEngine._should_embed(rules, state, vehicle, quality(image, hit[2], hit[1]), int(stem.split("_")[1]) * 2000):
                crops.append(crop_box(image, hit[2]).copy())
                owner.append(vehicle)
    clip, start = Clip(), time.perf_counter()
    prompts = TypePrompts(clip)
    sums = defaultdict(lambda: np.zeros(3))
    for i in range(0, len(crops), 32):
        for vehicle, row in zip(owner[i:i + 32], prompts.scores(clip.embed_images(crops[i:i + 32]))):
            sums[vehicle] += row
    (DATA / f"types_c{camera}.json").write_text(json.dumps({v: s.tolist() for v, s in sums.items()}), encoding="utf-8")
    print(f"camera {camera}: {len(crops)} pictures of {len(sums)} vehicles in {time.perf_counter() - start:.0f}s", flush=True)


def summary(table) -> dict:
    trucks, called = sum(table["truck"].values()), sum(table[t]["truck"] for t in SCORED)
    return {"table": {k: dict(v) for k, v in sorted(table.items())}, "trucks": trucks, "trucks_found": table["truck"]["truck"],
            "truck_recall": round(100 * table["truck"]["truck"] / trucks, 1) if trucks else None,
            "truck_precision": round(100 * table["truck"]["truck"] / called, 1) if called else None}


def score() -> None:
    from nlsearch_overlay.vehicle_type import TYPES

    known = vehicle_types()
    cameras = [c for c in LABELS if (DATA / f"types_c{c}.json").is_file()]
    variants = {"default stack": lambda f: f["base"], "COCO YOLOv8n alone (0.4)": lambda f: [d for d in f["coco"] if d[1] >= 0.4],
                "COCO YOLOv8n alone (0.25)": lambda f: [d for d in f["coco"] if d[1] >= 0.25],
                "overlay": overlay_boxes}
    result = {name: {} for name in variants}
    for name, combine in variants.items():
        total = defaultdict(Counter)
        for camera in cameras:
            clip_types = json.loads((DATA / f"types_c{camera}.json").read_text(encoding="utf-8"))
            votes, seen, table = defaultdict(Counter), set(), defaultdict(Counter)
            for _, truth, found in load(camera, known):
                boxes = combine(found)
                for vehicle, box in truth:
                    seen.add(vehicle)
                    hit = match(box, boxes)
                    if hit is not None:
                        votes[vehicle][hit[0]] += hit[1]
            for vehicle in seen:
                answer = votes[vehicle].most_common(1)[0][0] if votes[vehicle] else "missed"
                if name == "overlay" and str(vehicle) in clip_types:
                    answer = TYPES[int(np.argmax(clip_types[str(vehicle)]))]
                table[known[vehicle]][answer] += 1
                total[known[vehicle]][answer] += 1
            result[name][f"camera {camera}"] = summary(table)
        result[name]["all"] = summary(total)
        for part, row in result[name].items():
            print(f"{name:26s}{part:10s} trucks {row['trucks_found']}/{row['trucks']} = {row['truck_recall']} %  precision {row['truck_precision']}  {row['table']}")
    (DATA / "truck_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def judge(tracks: dict, truth: dict, known: dict[int, str], frames: list[int], least: int) -> dict:
    """tracks: number → (type, {video frame: box}); frames: the sampled video frames; least: frames a vehicle must be seen.

    DeepSORT sometimes follows several vehicles as one track. Such a track counts only for the vehicle it covers
    most; the others are "merged": a search shows one result for all of them."""
    seen, hits = Counter(), defaultdict(Counter)
    for frame in frames:
        boxes = [(no, 0, found[frame]) for no, (_, found) in tracks.items() if frame in found]
        for vehicle, box in truth.get(frame, []):
            seen[vehicle] += 1
            hit = match(box, boxes)
            if hit is not None:
                hits[hit[0]][vehicle] += 1
    main = {no: c.most_common(1)[0][0] for no, c in hits.items()}
    table, of_track = defaultdict(Counter), defaultdict(Counter)
    for no, vehicle in main.items():
        of_track[known[vehicle]][tracks[no][0]] += 1
    for vehicle, count in seen.items():
        if count >= least:
            own = [no for no, v in main.items() if v == vehicle]
            merged = any(vehicle in c for c in hits.values())
            answer = tracks[max(own, key=lambda no: hits[no][vehicle])][0] if own else "merged" if merged else "missed"
            table[known[vehicle]][answer] += 1
    row, called = summary(table), {t: of_track[t]["truck"] for t in SCORED}
    row["truck_tracks"], row["truck_tracks_right"] = sum(called.values()), called["truck"]
    row["truck_precision"] = round(100 * called["truck"] / sum(called.values()), 1) if sum(called.values()) else None
    return row


def engine(camera: int, start_s: int, seconds: int, fps: int) -> None:
    import torch
    from nlsearch_overlay import deepsort_fix, vehicle_type
    from nlsearch_overlay.config import NlsearchSettings
    from nlsearch_overlay.detector import TwoDetectors
    from nlsearch_overlay.speed import FastReidEmbedder

    from trafficlens.ai.engine import InferenceEngine, TrackerFactory
    from trafficlens.ai.models import ReIDImageEmbedder
    from trafficlens.core.config import Settings

    default = {k: f.default for k, f in Settings.model_fields.items()}
    s, clip = NlsearchSettings(), Clip()
    made = InferenceEngine(
        TwoDetectors(yolo(*BASE), yolo(COCO[0], s.second_confidence), s.same_iou),
        FastReidEmbedder(ReIDImageEmbedder("osnet_x1_0", "", "cpu")), clip,
        TrackerFactory(fps, default["track_timeout_seconds"], backend="deepsort", max_age=default["deepsort_max_age"],
                       n_init=default["deepsort_n_init"], max_iou_distance=default["deepsort_max_iou_distance"],
                       max_cosine_distance=default["deepsort_max_cosine_distance"]),
        max_embeddings=default["max_shot_embeddings"], color_embedder=clip)
    vehicle_type.install(made)
    deepsort_fix.install()
    known = vehicle_types()
    truth, video = read_truth(camera, known), cv2.VideoCapture(str(DATA / "videos" / f"cam0{camera}.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, start_s * VIDEO_FPS)
    votes, boxes, frames = defaultdict(Counter), defaultdict(dict), []
    begin, step = time.perf_counter(), VIDEO_FPS // fps
    for index in range(seconds * fps):
        ok, image = video.read()
        if not ok:
            break
        for _ in range(step - 1):
            video.grab()
        image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        jpeg = base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()
        out = made.detect([{"runId": "r", "frameNo": index, "offsetMs": index * step * 1000 // VIDEO_FPS, "jpegB64": jpeg}])[0]
        frames.append(start_s * VIDEO_FPS + index * step + 1)
        for det in out["detections"]:
            votes[det["trackNo"]][det["cls"]] += det["conf"]
            boxes[det["trackNo"]][frames[-1]] = tuple(det["bbox"])
    took = time.perf_counter() - begin
    tracks = {no: (votes[no].most_common(1)[0][0], found) for no, found in boxes.items() if len(found) >= default["track_min_frames"]}
    # In view for 3 s: at 1 fps DeepSORT needs that long to confirm a track.
    row = judge(tracks, truth, known, frames, 3 * fps) | {"camera": camera, "from_second": start_s, "seconds": seconds, "fps": fps, "tracks": len(tracks), "took_s": round(took), "torch": torch.__version__}
    (DATA / f"engine_c{camera}_{start_s}s_{fps}fps.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("detect", "types", "score", "engine"))
    parser.add_argument("--camera", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--fps", type=int, choices=(1, 2, 5), default=1, help="the videos have 10 frames per second")
    args = parser.parse_args()
    if args.command == "score":
        score()
    else:
        import torch

        torch.set_num_threads(args.threads)
        engine(args.camera, args.start, args.seconds, args.fps) if args.command == "engine" else {"detect": detect, "types": types}[args.command](args.camera)
