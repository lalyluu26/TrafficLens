"""Do full-size checkpoints load in the AI worker's image, and what do they cost? Random weights: the vectors mean
nothing, only format, time and memory do. From the root of the repo (no network, removed afterwards):

    MSYS_NO_PATHCONV=1 docker run --rm --network none --memory 3g -v "$PWD/backend/scripts/dualbranch:/opt/overlay:ro" \\
        -e PYTHONPATH=/opt/overlay:/app --entrypoint python trafficlens-ai -B /opt/overlay/tools/check_encoders.py
"""

import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import CLIPConfig, CLIPModel

from dualbranch_overlay import nets
from dualbranch_overlay.encoders import BranchEncoders, View


class Clip:
    """Stands for the original CLIP, whose cost is not measured here."""

    def embed_images(self, images):
        return np.ones((len(images), 512))


def memory() -> float:
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmRSS:")[1].split()[0]) / 1024


folder = Path(tempfile.mkdtemp())
words = Tokenizer(models.WordLevel({"<unk>": 0, "red": 1, "car": 2, "<|endoftext|>": 49407}, unk_token="<unk>"))
words.pre_tokenizer = pre_tokenizers.Whitespace()
calibration = {"text_low": 0.1, "text_high": 0.5, "reid_tau": 0.6}
nets.save(folder / "car_encoder.pt", nets.CarEncoder(CLIPModel(CLIPConfig(vision_config={"patch_size": 32}))), calibration, {}, tokenizer=words.to_str())
nets.save(folder / "moto_encoder.pt", nets.MotoEncoder(), calibration, {})

before = memory()
encoders = BranchEncoders(Clip(), folder, 512, 0.1)
loaded = memory()
frame, count = np.random.default_rng(0).integers(0, 255, (540, 960, 3), dtype=np.uint8), 8


def seconds(cls: str) -> float:
    times = []
    for _ in range(6):
        items = [({"cls": cls, "crop": {"embedding": [0.0] * 512}}, View(frame, (50 + 90 * k, 100, 130 + 90 * k, 200))) for k in range(count)]
        start = time.perf_counter()
        encoders.describe(items)
        times.append(time.perf_counter() - start)
    json.dumps(items[0][0])
    print(cls, {k: len(v) for k, v in items[0][0]["dual"]["vectors"].items()})
    return float(np.median(times[1:]))


result = {"threads": torch.get_num_threads(), "crops": count, "car_ms_per_batch": round(1000 * seconds("car")), "moto_ms_per_batch": round(1000 * seconds("motorcycle"))}
start = time.perf_counter()
text = encoders.embed_texts(["red car", "red car turn left"])
result |= {"text_ms": round(1000 * (time.perf_counter() - start)), "text_vectors": [len(v) for v in text["vectors"]],
           "weights_mb_in_memory": round(loaded - before), "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
print(json.dumps(result))
