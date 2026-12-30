"""Integration checks for the fine-tuned models/code imported from ``another project/master``."""

from __future__ import annotations

import base64
import os

import cv2
import numpy as np
import pytest

from trafficlens.ai.engine import InferenceEngine, TrackerFactory
from trafficlens.core.config import Settings
from trafficlens.domain.vocabulary import canonical_vehicle_name


def test_master_detector_class_names_map_to_trafficlens_vocabulary():
    assert canonical_vehicle_name("xe_may") == "motorcycle"
    assert canonical_vehicle_name("o_to") == "car"
    assert canonical_vehicle_name("o to") == "car"
    assert canonical_vehicle_name("ô tô") == "car"
    assert canonical_vehicle_name("motorcycle") == "motorcycle"
    assert canonical_vehicle_name("person") == "person"
    assert canonical_vehicle_name("unknown_sign") is None


def test_reid_model_selection_aligns_qdrant_dimension():
    osnet = Settings(embedding_backend="reid", reid_model="osnet_x1_0", reid_weights="models/osnet_x1_0_mytrained.pth")
    assert osnet.vector_dim == 512
    mobile = Settings(
        embedding_backend="reid",
        reid_model="mobilenetv2_x1_0",
        reid_weights="models/mobilenetv2_x1_0_mytrained.pth",
    )
    assert mobile.vector_dim == 1280
    clip = Settings(embedding_backend="clip", vector_dim=512, reid_model="mobilenetv2_x1_0")
    assert clip.vector_dim == 512


def test_rider_clothing_phrase_is_semantic_not_a_second_object_or_vehicle_colour():
    from datetime import datetime, timezone
    from trafficlens.nlq.parser import RuleBasedParser

    parser = RuleBasedParser({}, ["CAM-01", "CAM-02"])
    now = datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc)
    parsed = parser.parse("xe máy lái bởi người mang áo đỏ", now)
    assert parsed.filters.vehicle_type == ["motorcycle"]
    assert parsed.filters.color == []
    assert parsed.semantic_text == "người mang áo đỏ"
    assert parsed.relation is None
    parsed_do = parser.parse("xe máy do người mặc áo xanh lá lái", now)
    assert parsed_do.filters.vehicle_type == ["motorcycle"]
    assert parsed_do.filters.color == []  # "do" here means "by", not đỏ
    assert parsed_do.semantic_text == "người mặc áo xanh lá"
    red_bike = parser.parse("xe máy màu đỏ do người mang áo xanh", now)
    assert red_bike.filters.vehicle_type == ["motorcycle"] and red_bike.filters.color == ["red"]
    assert red_bike.semantic_text == "người mang áo xanh"


def test_multi_shot_similarity_matches_best_views_instead_of_averaging_everything():
    from trafficlens.infra.vectors import VectorIndex
    from trafficlens.pipeline.linking import multi_shot_similarity

    query = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    both_views = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    one_view_only = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert multi_shot_similarity(query, both_views) == pytest.approx(1.0)
    assert multi_shot_similarity(query, one_view_only) == pytest.approx(0.5)
    assert multi_shot_similarity(None, both_views) is None
    assert multi_shot_similarity(query, [[1.0, 0.0]]) is None  # dimension mismatch is ignored safely

    index = VectorIndex.connect(":memory:", "tracks", 3)
    index.upsert("t1", [0.6, 0.6, 0.0], {"embeddings": both_views})
    assert index.track_embeddings("t1") == both_views
    index.upsert("t2", [1.0, 0.0, 0.0], {})
    assert index.track_embeddings("t2") == [[1.0, 0.0, 0.0]]  # backward-compatible fallback


def test_reid_linker_enforces_cosine_floor_and_same_vehicle_type():
    from trafficlens.domain.topology import Edge
    from trafficlens.pipeline.linking import LinkWeights, TrackSignature, link_score

    edge = Edge("CAM-01", "CAM-02", 5, 75)
    weights = LinkWeights(0.6, 0.2, 0.0, 0.8, min_appearance=0.7, same_type_only=True)
    source = TrackSignature("a", "CAM-01", "car", None, 0.0, 0.0, 10.0)
    target = TrackSignature("b", "CAM-02", "car", None, 0.0, 35.0, 45.0)
    assert link_score(0.5, 40.0, edge, source, target, weights) == 0.0  # temporal score cannot rescue low cosine
    score = link_score(0.7, 40.0, edge, source, target, weights)
    assert score > 0.72
    motorbike = TrackSignature("c", "CAM-02", "motorcycle", None, 0.0, 35.0, 45.0)
    assert link_score(0.99, 40.0, edge, source, motorbike, weights) == 0.0

    from trafficlens.pipeline.linking import colors_compatible

    assert not colors_compatible("red", "white")
    assert colors_compatible("white", "silver") and colors_compatible("red", "orange")
    color_weights = LinkWeights(
        0.6, 0.2, 0.0, 0.8, min_appearance=0.7, same_type_only=True,
        same_color_only=True, color_min_confidence=0.35,
    )
    red = TrackSignature("red", "CAM-01", "motorcycle", None, 0.0, 0.0, 10.0, color="red", color_conf=0.9)
    white = TrackSignature("white", "CAM-02", "motorcycle", None, 0.0, 35.0, 45.0, color="white", color_conf=0.9)
    orange = TrackSignature("orange", "CAM-02", "motorcycle", None, 0.0, 35.0, 45.0, color="orange", color_conf=0.9)
    assert link_score(0.99, 40.0, edge, red, white, color_weights) == 0.0
    assert link_score(0.7, 40.0, edge, red, orange, color_weights) > 0.0
    # An exact confident plate match is still a hard link even if appearance is weak.
    plate_weights = LinkWeights(0.6, 0.2, 0.2, 0.8, min_appearance=0.7, same_type_only=True)
    a = TrackSignature("a", "CAM-01", "car", "51C12345", 0.95, 0.0, 10.0)
    b = TrackSignature("b", "CAM-02", "car", "51C12345", 0.95, 35.0, 45.0)
    assert link_score(0.2, 40.0, edge, a, b, plate_weights) >= 0.95


@pytest.mark.skipif(os.environ.get("TL_TEST_REAL_REID") != "1",
                    reason="Runs real CNN inference; set TL_TEST_REAL_REID=1 (slow on CPU, fine on GPU).")
def test_finetuned_reid_checkpoints_load_and_embed():
    pytest.importorskip("torch")
    from trafficlens.ai.models import resolve_weight_path
    from trafficlens.ai.reid import REID_FEATURE_DIMS, ReIDEmbedder

    image = np.full((80, 160, 3), 120, dtype=np.uint8)
    for model_name, path in (
        ("osnet_x1_0", "models/osnet_x1_0_mytrained.pth"),
        ("mobilenetv2_x1_0", "models/mobilenetv2_x1_0_mytrained.pth"),
        ("mobilenetv2_bottle", "models/embedding_model.pth"),
    ):
        embedder = ReIDEmbedder(model_name, str(resolve_weight_path(path)), "cpu")
        vectors = embedder.embed_images([image, image])
        assert embedder.dim == REID_FEATURE_DIMS[model_name]
        assert vectors.shape == (2, embedder.dim)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
        assert float(vectors[0] @ vectors[1]) > 0.99


def test_local_vietnamese_llm_parser_validates_json_with_rules_fallback():
    from datetime import datetime, timezone
    from trafficlens.nlq.llm import LocalLlmQueryParser, _extract_json

    now = datetime(2026, 12, 28, 8, 0, tzinfo=timezone.utc)
    cameras = {"CAM-01": "Ga An Phú", "CAM-02": "Ga Thảo Điền"}
    parser = LocalLlmQueryParser("fake-local-model")
    seen = {}

    def valid_generate(system, user):
        seen["system"] = system
        return '```json\n{"intent":"count","filters":{"vehicle_type":["motorcycle"],"color":["red"],' \
               '"plate":null,"cameras":["CAM-02"],"time_range":null,"direction":null,' \
               '"motion":"moving","activity":null},"semantic_text":null}\n```'

    parser._generate = valid_generate
    parsed = parser.parse("có bao nhiêu xe máy màu đỏ ở Thảo Điền đang chạy", now, cameras)
    assert parsed is not None and parsed.parser == "llm"
    assert parsed.intent == "count" and parsed.filters.vehicle_type == ["motorcycle"]
    assert parsed.filters.color == ["red"] and parsed.filters.cameras == ["CAM-02"]
    assert parsed.filters.motion == "moving"
    assert "NOW=" in seen["system"] and "CAM-01" in seen["system"]

    parser._generate = lambda system, user: "not json"
    assert parser.parse("xe máy", now, cameras) is None  # caller falls back to the rule-based parser
    assert _extract_json('prefix {"a": 1} suffix') == {"a": 1}
    bad_cam_parser = LocalLlmQueryParser("fake-local-model")
    bad_cam_parser._generate = lambda system, user: (
        '{"intent":"search","filters":{"vehicle_type":["car"],"color":[],"plate":null,'
        '"cameras":["CAM-99"],"time_range":null,"direction":null,"motion":null,"activity":null},'
        '"semantic_text":null}'
    )
    parsed_bad = bad_cam_parser.parse("xe ô tô", now, cameras)
    assert parsed_bad is not None and parsed_bad.filters.cameras == []


def test_deepsort_tracker_adapter_requires_and_uses_embeddings():
    pytest.importorskip("numpy")
    from trafficlens.ai.deepsort_tracker import DeepSortTracker

    tracker = DeepSortTracker(max_age=12, n_init=2, max_cosine_distance=0.2)
    box = (10.0, 20.0, 110.0, 100.0)
    vec = np.ones(16, dtype=np.float32) / 4.0
    seen: list[int] = []
    for frame in range(4):
        tracked = tracker.update_detections(
            [("car", 0.9, (box[0] + frame * 3, box[1], box[2] + frame * 3, box[3]))],
            timestamp=float(frame),
            embeddings=np.stack([vec]),
        )
        seen.extend(item[0] for item in tracked)
        assert all(item[1] == "car" and len(item[4]) == 16 for item in tracked)
    assert seen and len(set(seen)) == 1  # same appearance keeps the same local track id
    with pytest.raises(ValueError, match="one pre-computed embedding"):
        tracker.update_detections([("car", 0.9, box)], timestamp=5.0, embeddings=None)


def test_engine_deepsort_with_separate_reid_and_colour_spaces():
    pytest.importorskip("numpy")
    from fakes import BlobDetector, ColorEmbedder, ColorTextEmbedder

    class AppearanceEmbedder:
        def embed_images(self, images):
            rows = []
            for image in images:
                value = float(np.mean(image)) / 255.0
                vec = np.zeros(64, dtype=np.float32)
                vec[0] = value
                vec[1] = 1.0 - value
                rows.append(vec / max(float(np.linalg.norm(vec)), 1e-6))
            return np.stack(rows)

        def embed_prompts(self, prompts):
            raise AssertionError("Re-ID embedder must not be used for CLIP colour prompts")

    engine = InferenceEngine(
        BlobDetector(),
        AppearanceEmbedder(),
        ColorTextEmbedder(),
        TrackerFactory(1, 3.0, backend="deepsort", n_init=2),
        color_embedder=ColorEmbedder(),
    )
    frames = []
    for i in range(4):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        x = 20 + i * 15
        cv2.rectangle(image, (x, 60), (x + 90, 130), (255, 255, 255), -1)
        ok, buf = cv2.imencode(".jpg", image)
        assert ok
        frames.append({
            "runId": "run-master",
            "frameNo": i,
            "offsetMs": i * 1000,
            "jpegB64": base64.b64encode(buf.tobytes()).decode(),
        })
    output = engine.detect(frames)
    crops = [det["crop"] for frame in output for det in frame["detections"] if det.get("crop")]
    assert crops, "DeepSORT should confirm and describe a vehicle after n_init frames"
    assert len(crops[0]["embedding"]) == 64  # Re-ID appearance space
    assert crops[0]["color"] == "white" and crops[0]["colorConf"] > 0  # CLIP colour space
