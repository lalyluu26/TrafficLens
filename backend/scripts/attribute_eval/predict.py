"""Replay images without access to annotation CSVs. No DB, Qdrant or API writes."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np


def setup(fps):
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "scripts/aifix"), str(root / "scripts/dualbranch")]
    os.environ["TL_SAMPLE_FPS"] = str(fps)
    os.environ.setdefault("TL_DETECTOR_CONFIDENCE", "0.25")
    os.environ.setdefault("TL_AIFIX_DETECTOR_IMGSZ", "960")
    from dualbranch_overlay import ai
    from trafficlens.core.config import get_settings
    return ai.build_engine(), get_settings()


def frames(folder, rate, fps, settings):
    from trafficlens.pipeline.images import attribute_source
    files = sorted(folder.glob("img?????.jpg"))
    if not files or not 0 < fps <= rate:
        raise ValueError(f"Invalid source or sampling rate: {folder}, {fps}/{rate}")
    next_sample = 0
    for index, path in enumerate(files):
        if int(path.stem[3:]) != index + 1:
            raise ValueError(f"Missing frame before {path}")
        if index * fps < next_sample * rate:
            continue
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        source_jpeg = attribute_source(image, settings)
        h, w = image.shape[:2]
        if w > settings.frame_max_width:
            h, w = int(h * settings.frame_max_width / w), settings.frame_max_width
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, settings.frame_jpeg_quality])[1]
        yield dict(frameNo=next_sample, offsetMs=round(index * 1000 / rate), runId=folder.name,
                   width=w, height=h, jpegB64=base64.b64encode(jpeg).decode(),
                   **({"sourceJpegB64": source_jpeg} if source_jpeg else {}))
        next_sample += 1


def replay(engine, settings, folder, rate, fps, evidence):
    from trafficlens.pipeline import aggregation, processor
    from datetime import datetime, timezone
    agg = aggregation.TrackAggregator(settings.track_timeout_seconds, settings.track_min_frames,
                                      still_speed=settings.motion_still_speed, min_stop_seconds=settings.motion_min_stop_seconds)
    runner = SimpleNamespace(aggregator=agg)
    source = frames(folder, rate, fps, settings)
    count, tracks = 0, []
    from itertools import islice
    while chunk := list(islice(source, settings.ai_batch_size)):
        for item in engine.detect(chunk):
            t = item["offsetMs"]
            for det in item["detections"]:
                view = det.get("riderView")
                if view is not None:
                    evidence["vehicleObservations"] += 1
                    evidence["ambiguous"] += int(view["ambiguous"])
                    for person in view["people"]:
                        evidence["associations"] += 1
                        evidence.update(k for k in person if k.startswith(("shirt", "helmet")))
            frame = SimpleNamespace(run_id=folder.name, camera_id=folder.name, source_id=folder.name,
                                    width=item["width"], height=item["height"], offset_ms=t,
                                    event_time=datetime.fromtimestamp(t / 1000, timezone.utc).isoformat())
            processor.BatchProcessor._observe(runner, frame, item["detections"])
            tracks.extend(agg.expire(folder.name, t))
            count += 1
    tracks.extend(agg.flush(folder.name))
    engine.release(folder.name)
    return tracks, count


def serialize(t):
    return dict(id=t.track_id, video=t.run_id, boxes=t.boxes, embedding=t.embedding, vehicleType=t.vehicle_type,
                color=t.color, colorConf=t.color_conf, direction=t.direction, motion=t.motion, confidence=t.vehicle_conf, quality=t.quality,
                attributes=getattr(t, "attributes", None), colors=getattr(t, "color_trials", {}))


def peak_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        counters = (ctypes.c_size_t * 10)()
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(handle), counters, ctypes.sizeof(counters)):
            raise ctypes.WinError()
        return counters[1] / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=1)
    parser.add_argument("--videos", nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--colors", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    folders = [d for d in sorted(args.images.iterdir()) if d.is_dir() and (not args.videos or d.name in args.videos)]
    if not folders or (args.videos and len(folders) != len(set(args.videos))) or args.repeat < 1:
        parser.error("Check --videos, --images and --repeat")
    engine, settings = setup(args.fps)
    engine.color_trials = args.colors
    # Initial model warmup, never included in timings or observations.
    def rate(d):
        return 30 if d.name.startswith("camera") else 25
    sample = next(frames(folders[0], rate(folders[0]), args.fps, settings))
    engine.detect([dict(sample, runId="warmup")])
    engine.release("warmup")
    meta = dict(fps=args.fps, device=settings.device, encoder=settings.image_embed_model,
                textEncoder=settings.text_embed_model, videos=[d.name for d in folders], colors=args.colors,
                attributes=getattr(engine, "rider_attributes", False), trials=[])
    for _ in range(args.repeat):
        cv2.setRNGSeed(42)
        start, cpu = time.perf_counter(), time.process_time()
        records, count, evidence = [], 0, Counter()
        for folder in folders:
            tracks, n = replay(engine, settings, folder, rate(folder), args.fps, evidence)
            records.extend(map(serialize, tracks))
            count += n
        duration, used = time.perf_counter() - start, time.process_time() - cpu
        stats = dict(seconds=duration, cpuSeconds=used, cpuPercent=100 * used / duration, peakRSSMiB=peak_mb(),
                     frames=count, fps=count / duration, tracks=len(records),
                     riderTracks=sum(bool((r["attributes"] or {}).get("people")) for r in records))
        meta["trials"].append(stats)
        meta["lastFrameEvidence"] = dict(evidence)
        print(json.dumps(stats), flush=True)
        (args.out / "run.json").write_text(json.dumps(meta, indent=2))
    (args.out / "tracks.json").write_text(json.dumps(records, allow_nan=False))
    if args.queries:
        import yaml
        questions = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
        texts = list(dict.fromkeys(q["text"] for q in questions))
        (args.out / "texts.json").write_text(json.dumps(dict(zip(texts, engine.embed_text(texts), strict=True))))


if __name__ == "__main__":
    main()
