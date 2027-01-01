"""Isolate vehicle colour recognition on preparation boxes, without tracking or CSV labels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from predict import setup


def predict_regions(engine, images, samples):
    from trafficlens.ai.engine import InferenceEngine, quality, crop_box
    from trafficlens.pipeline.riders import vote

    engine.color_trials = True
    results = {}
    for s in samples:
        pending = []
        for view in s["views"]:
            path = images / s["video_id"] / f"img{view['frame_id']:05d}.jpg"
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            box = view["bbox"]
            crop = crop_box(image, box, pad=0)
            if crop.size:
                pending.append((dict(cls="vehicle", quality=quality(image, box, 1.)), crop))
        # Use the core colour code only. No dual embeddings, class prompts or rider labels.
        InferenceEngine._describe(engine, pending)
        results[s["sample_id"]] = {
            mode: vote([(*d["crop"]["colorTrials"][mode], d["quality"]) for d, _ in pending], 1, .6)[0]
            for mode in ("clip", "hsv", "grabcut_clip")
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    batch = json.loads(args.batch.read_bytes())
    cv2.setRNGSeed(42)
    engine, settings = setup(1)
    result = predict_regions(engine, args.images, batch["samples"])
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False)
