"""Prepare fixed labelled streams before any live trial. No inference."""
import argparse
import hashlib
import json
from pathlib import Path
from fractions import Fraction

import av
import numpy as np

from trafficlens.retrieval.catalog_builder import build_catalog

ROOT = Path(__file__).resolve().parents[1] / "data"
DATA = ROOT / "retrieval" / "evaluation"
FPS = 10
RATE = 16000
LENGTH = 72
LABELS = {
    "festival": ["a man playing a drum", "a yellow Chinese lion dance", "workers wearing white hard hats indoors"],
    "news": ["chefs preparing food on a kitchen counter", "schoolchildren in white uniforms", "a river flowing under a bridge"],
}


def segment(path, seconds):
    with av.open(str(path)) as video:
        pictures = []
        for frame in video.decode(video=0):
            if frame.time + 1e-5 >= len(pictures) / FPS:
                pictures.append(frame.reformat(width=640, height=360, format="yuv420p").to_ndarray())
            if len(pictures) == seconds * FPS:
                break
    with av.open(str(path)) as audio:
        samples = np.zeros(int(seconds * RATE), dtype=np.int16)
        if audio.streams.audio:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            raw = np.concatenate([x.to_ndarray().ravel() for f in audio.decode(audio=0)
                                  for x in resampler.resample(f)])
            samples[:min(len(raw), len(samples))] = raw[:len(samples)]
    assert len(pictures) == seconds * FPS
    return pictures, samples


def render(path, sources, duration):
    with av.open(str(path), "w") as output:
        v = output.add_stream("libx264", rate=FPS)
        v.width, v.height, v.pix_fmt = 640, 360, "yuv420p"
        v.options = {"crf": "18", "preset": "veryfast", "threads": "2", "g": "60"}
        a = output.add_stream("aac", rate=RATE)
        a.layout = "mono"
        step = RATE // FPS
        for i in range(duration * FPS):
            pictures, sound = sources[(i // (6 * FPS)) % len(sources)]
            frame = av.VideoFrame.from_ndarray(pictures[i % len(pictures)], format="yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            output.mux(v.encode(frame))
            pos = i % len(pictures) * step
            sample = av.AudioFrame.from_ndarray(sound[None, pos:pos+step], format="s16", layout="mono")
            sample.sample_rate = RATE
            sample.pts, sample.time_base = i * step, Fraction(1, RATE)
            output.mux(a.encode(sample))
        output.mux(v.encode())
        output.mux(a.encode())


def prepare(root):
    root = root.resolve()
    work = root / "video-retrieval-work"
    files = [next((root / "vr_dres_bridge_20261117").glob("ab6dfcc8*.mp4")),
             work / "server-cpu-20261125/query-video.mp4",
             work / "practice-query-study-20261118/vkis-12-8fa73c6b/query-clip.mp4",
             work / "eval-20261125-24495e4a/11-VKIS-5f12b322/hint.mp4",
             work / "exam-20261126-d1477751/13-VKIS-bfce84e5/query-clip.mp4"]
    DATA.mkdir(parents=True, exist_ok=True)
    fest = segment(files[0], 12)
    kitchen = segment(files[2], 2)
    render(DATA / "festival.mp4", [fest, fest, segment(files[1], 2)], LENGTH)
    render(DATA / "news.mp4", [kitchen, segment(files[3], 0.5), segment(files[4], 2)], LENGTH)
    render(DATA / "clip.mp4", [fest], 5)
    with av.open(str(files[2])) as f:
        next(f.decode(video=0)).to_image().save(DATA / "kitchen.png")
    # Manual labels on source frames, prior to any retrieval. Only the
    # audible syllable at the end of the 0.5s clip is transcribed.
    records = []
    for sec in range(0, LENGTH, 6):
        phase = sec % 18
        for name in LABELS:
            fields = {}
            if name == "festival" and phase == 6:
                fields = {"ocr": "HTV THỂ THAO", "objects": {"lion costume": 1}}
            if name == "news" and phase == 6:
                fields = {"asr": "xúc"}
            if fields:
                records.append(dict(video_id=name, frame_id=sec * FPS, timestamp=sec,
                                    time_source={"verified": True, "kind": "pts", "source": "render timeline"},
                                    provenance={"source": "manual reference annotations"},
                                    processed=list(fields), **fields))
    catalog = ROOT / "catalog" / "evaluation-v1.sqlite"
    build_catalog(records, catalog)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    plan = {"inputs": {str(f.relative_to(root)): digest(f) for f in files},
            "files": {p.name: digest(p) for p in DATA.iterdir() if p.suffix in (".mp4", ".png")},
            "catalog": digest(catalog), "annotations": records, "labels": LABELS,
            "duration": LENGTH, "fps": FPS, "interval_ms": 6000, "cycle": 18,
            "criteria": {"hit_at_5": 5/6, "pair_at_5": True, "clip_start_tolerance_s": 0.3,
                         "video_top1": True, "camera_count": 2, "indexed_frames": 24,
                         "first_live_query": True, "max_run_seconds": 2400, "final_lag": 0}}
    (DATA / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
