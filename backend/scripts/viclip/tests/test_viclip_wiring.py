"""The overlay entry points hand ViCLIP-OT to the original AI service and API, which stay unchanged."""

from __future__ import annotations

import base64
import inspect
import sys
from pathlib import Path

import cv2
import numpy as np
from viclip_overlay.config import ViclipSettings
from viclip_overlay.models import VI_PROMPTS

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND / "tests"))
from fakes import make_engine  # noqa: E402

from trafficlens.ai import main as ai_main  # noqa: E402
from trafficlens.domain.vocabulary import COLOR_PROMPTS  # noqa: E402


def frame(no: int, rgb=(220, 20, 20)) -> dict:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    x = 40 + 10 * no
    image[80:140, x : x + 70] = rgb[::-1]  # BGR
    ok, buf = cv2.imencode(".jpg", image)
    return {"runId": "run1", "frameNo": no, "offsetMs": no * 500, "jpegB64": base64.b64encode(buf.tobytes()).decode()}


def crops(engine) -> list[dict]:
    out = engine.detect([frame(0), frame(1), frame(2)])
    return [d["crop"] for f in out for d in f["detections"] if "crop" in d]


def test_ai_entry_point_rebinds_the_factories_and_adds_the_text_route():
    saved = (ai_main.build_engine, ai_main.build_worker_vectors)
    try:
        from viclip_overlay import ai as overlay_ai

        assert ai_main.build_engine is overlay_ai.build_engine
        assert ai_main.build_worker_vectors is overlay_ai.build_worker_vectors
        assert overlay_ai.app is ai_main.app and overlay_ai.app.title == "TrafficLens AI Service"
        paths = {r.path for r in overlay_ai.app.routes}
        assert {"/v1/pipeline", "/v1/embed/text", "/v1/viclip/embed/text"} <= paths
        # The original lifespan looks both names up in the module, so the rebinding is what it uses.
        source = inspect.getsource(ai_main.lifespan)
        assert "build_engine()" in source and "build_worker_vectors(s)" in source
    finally:
        ai_main.build_engine, ai_main.build_worker_vectors = saved


def test_replace_mode_with_clip_colour_keeps_colour_and_embeds_with_viclip(fake_model):
    from viclip_overlay.ai import ViclipEngine, apply

    engine = apply(make_engine(), ViclipSettings(mode="replace", color="clip"), model=fake_model)
    assert isinstance(engine, ViclipEngine)
    found = crops(engine)
    assert found and all(len(c["embedding"]) == 768 for c in found)
    assert {c["color"] for c in found} == {"red"}  # colour still from the CLIP (fake) embedder
    assert len(engine.embed_text(["xe màu đỏ"])[0]) == 768
    assert fake_model.texts == ["xe màu đỏ"]
    image = cv2.imencode(".jpg", np.full((50, 50, 3), 128, np.uint8))[1].tobytes()
    assert len(engine.embed_image(base64.b64encode(image).decode())) == 768


def test_replace_mode_with_viclip_colour_uses_vietnamese_prompts(fake_model):
    from viclip_overlay.ai import apply

    engine = apply(make_engine(), ViclipSettings(mode="replace", color="viclip"), model=fake_model)
    assert "một chiếc xe màu đỏ" in fake_model.texts and "một người mặc quần áo màu vàng" in fake_model.texts
    assert engine._color_vectors.shape == (len(COLOR_PROMPTS), 768)
    found = crops(engine)
    assert found and all(len(c["embedding"]) == 768 for c in found)


def test_rerank_mode_leaves_the_engine_original(fake_model):
    from viclip_overlay.ai import apply

    engine = make_engine()
    assert apply(engine, ViclipSettings(mode="rerank"), model=fake_model) is engine
    assert type(engine).__name__ == "InferenceEngine" and fake_model.texts == []


def test_every_colour_prompt_has_a_vietnamese_translation():
    assert set(COLOR_PROMPTS.values()) <= set(VI_PROMPTS)
    assert VI_PROMPTS[COLOR_PROMPTS["blue"]] == "một chiếc xe màu xanh dương"


def test_api_container_rerank_mode_wraps_vectors_and_ai(monkeypatch):
    from viclip_overlay import app as overlay_app
    from viclip_overlay.rerank import RerankVectorIndex, TextMemo

    from trafficlens.core.config import Settings

    assert overlay_app.app.title == "TrafficLens API"
    captured = {}
    monkeypatch.setattr(overlay_app.Container, "build", classmethod(lambda cls, s, **kw: captured.update(kw) or "container"))
    settings = Settings(qdrant_url=":memory:", semantic_min_score=0.2)

    monkeypatch.setenv("TL_VICLIP_MODE", "replace")
    assert overlay_app.build_container(settings) == "container" and captured == {}

    monkeypatch.setenv("TL_VICLIP_MODE", "rerank")
    monkeypatch.setenv("TL_VICLIP_RERANK_TOP_N", "20")
    overlay_app.build_container(settings)
    vectors, ai = captured["vectors"], captured["ai"]
    assert isinstance(vectors, RerankVectorIndex) and isinstance(ai, TextMemo)
    assert vectors.min_score == 0.2 and vectors.top_n == 20 and vectors.k == 60
