"""One frozen configuration, images only; checkpoint every completed video."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fps", type=int, default=1)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--videos", nargs="+", help="Fixed development video IDs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Prediction output must be empty")
    folders = sorted(d for d in args.images.iterdir() if d.is_dir())
    if args.videos:
        if len(args.videos) != len(set(args.videos)) or not set(args.videos) <= {d.name for d in folders}:
            parser.error("Unknown or duplicate video IDs")
        folders = [d for d in folders if d.name in args.videos]
    if not folders:
        parser.error("No image folders")
    meta = dict(status="loading", fps=args.fps, videos=[d.name for d in folders],
                completedVideos=[], colors=False, trials=[],
                scope="Current configuration only; no comparison, no annotation access")
    write_json(args.out / "run.json", meta)
    engine, settings = predict.setup(args.fps)
    engine.color_trials = False
    def rate(folder):
        return 30 if folder.name.startswith("camera") else 25
    sample = next(predict.frames(folders[0], rate(folders[0]), args.fps, settings))
    engine.detect([dict(sample, runId="warmup")])
    engine.release("warmup")
    meta.update(status="running", device=settings.device, encoder=settings.image_embed_model,
                textEncoder=settings.text_embed_model, attributes=getattr(engine, "rider_attributes", False),
                inferenceEnvironment={k: v for k, v in os.environ.items() if k.startswith(("TL_AIFIX_", "TL_DUAL_"))
                                      or k in ("TL_SAMPLE_FPS", "TL_DETECTOR_WEIGHTS", "TL_DETECTOR_CONFIDENCE", "TL_RIDER_ATTRIBUTES")})
    write_json(args.out / "run.json", meta)
    predict.cv2.setRNGSeed(42)
    records, count, evidence = [], 0, Counter()
    start, cpu = time.perf_counter(), time.process_time()
    for folder in folders:
        print(f"START {folder.name}", flush=True)
        tracks, n = predict.replay(engine, settings, folder, rate(folder), args.fps, evidence)
        serialized = []
        for track in tracks:
            record = predict.serialize(track)
            record.update(bestOffsetMs=track.best_offset_ms, firstOffsetMs=track.first_offset_ms,
                          lastOffsetMs=track.last_offset_ms, bestTime=track.best_time.isoformat())
            serialized.append(record)
        records.extend(serialized)
        count += n
        write_json(args.out / f"video-{folder.name}.json", serialized)
        meta["completedVideos"].append(folder.name)
        meta.update(frames=count, tracks=len(records), elapsedSeconds=time.perf_counter()-start)
        write_json(args.out / "run.json", meta)
        print(json.dumps(dict(video=folder.name, frames=n, tracks=len(tracks), completed=len(meta["completedVideos"]),
                              total=len(folders), seconds=meta["elapsedSeconds"])), flush=True)
    seconds, cpu_seconds = time.perf_counter()-start, time.process_time()-cpu
    meta["trials"] = [dict(seconds=seconds, cpuSeconds=cpu_seconds, cpuPercent=100*cpu_seconds/seconds,
                           peakRSSMiB=predict.peak_mb(), frames=count, fps=count/seconds, tracks=len(records),
                           riderTracks=sum(bool((r["attributes"] or {}).get("people")) for r in records))]
    meta["lastFrameEvidence"] = dict(evidence)
    write_json(args.out / "tracks.json", records)
    if args.queries:
        import yaml
        queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
        texts = list(dict.fromkeys(q["text"] for q in queries))
        vectors = engine.embed_text(texts)
        write_json(args.out / "texts.json", dict(zip(texts, vectors, strict=True)))
    meta["status"] = "complete"
    write_json(args.out / "run.json", meta)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
