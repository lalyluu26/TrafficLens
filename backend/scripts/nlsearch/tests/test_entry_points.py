"""The entry points patch the original modules at import: checked in subprocesses, so this session keeps the originals."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[3]

AI = """
import types, numpy as np
from trafficlens.ai import main as m, models
from trafficlens.core.config import get_settings
class Fake:
    names = {0: "motorcycle", 1: "car"}; dim = 512; model_name = weights = "fake"
    def __init__(self, *a, **k): self.args = a
    def embed_images(self, images): return np.ones((len(images), 512), np.float32)
    def embed_prompts(self, prompts): return np.ones((len(prompts), 512), np.float32)
class Coco(Fake):
    names = {0: "person", 2: "car", 5: "bus", 7: "truck"}
m.YoloDetector = m.ClipImageEmbedder = m.ReIDImageEmbedder = m.MultilingualTextEmbedder = Fake
models.YoloDetector = Coco
import sys; flags = []; sys.modules["torch"] = types.SimpleNamespace(set_flush_denormal=flags.append)  # not installed here
import nlsearch_overlay.ai as o
assert flags == [True]  # at import, before any model has run
assert o.app is m.app and m.build_engine is o.build_engine and m.build_worker_vectors is o.build_worker_vectors
engine = m.build_engine()
from nlsearch_overlay.detector import TwoDetectors
from nlsearch_overlay.speed import FastReidEmbedder
assert isinstance(engine.detector, TwoDetectors) and engine.detector.second.class_ids == [2, 5, 7]
assert engine.detector.second.args[:2] == ("/models/yolov8n.pt", 0.25)
assert isinstance(engine.image_embedder, FastReidEmbedder) and engine.image_embedder.dim == 512
assert not isinstance(engine.color_embedder, FastReidEmbedder)
vectors = m.build_worker_vectors(get_settings())
assert type(engine).__name__ == "TypedEngine"
assert type(engine.type_prompts).__name__ == ("TrainedTypes" if o.settings.trained_types else "TypePrompts")
from trafficlens.ai.deep_sort.tracker import Tracker
assert Tracker.update._nlsearch
assert vectors.collection == "tracks" and vectors.text.collection == "tracks_text"
assert len(vectors.embed(np.zeros((8, 8, 3), np.uint8))) == 512 and not engine._lock.locked()
print("ok")
"""

AI_CLIP = AI.split("engine = m.build_engine()")[0].replace("flags == [True]", "flags == []") + """
m.YoloDetector = Coco
engine = m.build_engine()
assert type(engine.detector) is Coco and type(engine.image_embedder) is Fake and type(engine).__name__ == "InferenceEngine"  # COCO weights + CLIP: nothing to add
assert type(m.build_worker_vectors(get_settings())).__name__ == "VectorIndex"
print("ok")
"""

OFFLINE_AI = """
import types, numpy as np
from trafficlens.ai import main as m
class Fake:
    names = {2: "car", 5: "bus", 7: "truck"}; dim = 512; model_name = weights = "fake"
    def __init__(self, *a, **k): self.model = types.SimpleNamespace(predict=None)
    def embed_images(self, images): return np.ones((len(images), 512), np.float32)
    def embed_prompts(self, prompts): return np.ones((len(prompts), 512), np.float32)
    embed_texts = embed_prompts
    def detect(self, image): return [("truck", 0.6, (0, 0, 9, 9)), ("bus", 0.5, (0, 0, 9, 9))]
m.YoloDetector = m.ClipImageEmbedder = m.MultilingualTextEmbedder = Fake
import nlsearch_overlay.offline_ai as o, dualbranch_overlay.ai as dual, aifix_overlay.ai as aifix
assert o.app is dual.app is m.app and m.build_engine is o.build_engine and o._build_engine is dual.build_engine
assert m.build_worker_vectors is dual.build_worker_vectors  # nothing else of nlsearch
engine = m.build_engine()
assert engine.detect.__wrapped__.__wrapped__ and engine.describe_image.__wrapped__  # around dualbranch's wrapper
assert engine.dual_encoders and ("bus", 0.5, (0, 0, 9, 9)) not in engine.detector.detect(np.zeros((9, 9, 3), np.uint8))
print("ok")
"""

API = """
from trafficlens.nlq import parser
from trafficlens.services.search_service import SearchService
from nlsearch_overlay import app as o
assert o.app.title == "TrafficLens API" and parser.VEHICLE_PHRASES["xe dau keo"] == "truck"
assert SearchService._text_candidates.__wrapped__._nlsearch and SearchService.prepare.__wrapped__
from nlsearch_overlay.trained import question_map
assert o.settings.trained_text and question_map(True) is not None  # the trained file is in the repository
captured = {}
o.Container.build = classmethod(lambda cls, s, **kw: captured.update(kw) or "container")
s = o.get_settings()
assert o.build_container(s) == "container" and type(captured["vectors"]).__name__ == "TextSideIndex"
captured.clear()
assert o.build_container(s.model_copy(update={"embedding_backend": "clip"})) == "container" and not captured
print("ok")
"""


def run(code: str, tmp_path: Path, **extra: str) -> None:
    """Nothing outside the process is used: in-memory Qdrant and files instead of the MinIO of a running stack."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TL_")}
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (*(BACKEND / "scripts" / o for o in ("nlsearch", "aifix", "dualbranch")), BACKEND))
    env.update(TL_QDRANT_URL=":memory:", TL_STORAGE_BACKEND="local", TL_LOCAL_STORAGE_DIR=str(tmp_path),
               TL_DATASET_CONFIG=str(BACKEND / "config" / "dataset.yaml"), **extra)
    result = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-2500:]


def test_ai_entry_point_on_the_default_stack(tmp_path):
    run(AI, tmp_path)


def test_ai_entry_point_with_trained_types(tmp_path):
    run(AI.replace("engine = m.build_engine()", "assert o.settings.trained_types; engine = m.build_engine()"), tmp_path, TL_NLSEARCH_TRAINED_TYPES="true")


def test_ai_entry_point_adds_nothing_to_a_clip_and_coco_stack(tmp_path):
    run(AI_CLIP, tmp_path, TL_EMBEDDING_BACKEND="clip")


def test_ai_entry_point_on_dev_offline(tmp_path):
    run(OFFLINE_AI, tmp_path, TL_EMBEDDING_BACKEND="clip", TL_TRACKER_BACKEND="bytetrack", TL_DUAL_ENCODER_DIR=str(tmp_path))


def test_api_entry_point(tmp_path):
    run(API, tmp_path)
