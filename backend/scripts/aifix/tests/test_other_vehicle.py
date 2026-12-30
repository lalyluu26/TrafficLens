"""Lỗi 3: a truck track that CLIP does not see as a truck becomes "other" (worker, patches.py); the API knows its
label and the words that ask for it (others.py)."""

from __future__ import annotations

import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml
from aifix_overlay import others, patches, questions
from fakes import make_engine

from trafficlens.domain import vocabulary
from trafficlens.nlq import llm
from trafficlens.nlq import parser as nlq
from trafficlens.pipeline import aggregation, processor
from trafficlens.pipeline.aggregation import Observation

NOW = datetime(2026, 12, 22, 9, tzinfo=timezone.utc)
QUERIES = Path(__file__).resolve().parents[2] / "eval" / "queries.yaml"
NAMES = tuple(patches.OTHER_PROMPTS)  # truck, jeepney, van, bus, car
EYE = np.eye(len(NAMES))


def looks_like(name: str, mix: float = 0.0) -> list[float]:
    """A unit appearance vector closest to the prompt of ``name`` (``mix`` of "truck" added)."""
    v = EYE[NAMES.index(name)] + mix * EYE[0]
    return list(v / np.linalg.norm(v))


def obs(t: int, cls: str, emb, conf: float = 0.9) -> Observation:
    return Observation(offset_ms=t, event_time=NOW, vehicle_type=cls, conf=conf, bbox=(0, 0, 10, 10), frame_w=100,
                       frame_h=100, quality=0.5, embedding=emb, color="red", color_conf=0.9, thumbnail_b64=f"{cls}-{t}")


@pytest.fixture
def prompts(monkeypatch):
    """The prompt matrix of install_other_vehicle, with one axis per class instead of CLIP vectors."""
    monkeypatch.setitem(patches.OTHER_VEHICLE, "matrix", EYE.copy())
    monkeypatch.setitem(patches.OTHER_VEHICLE, "names", NAMES)
    monkeypatch.setitem(patches.OTHER_VEHICLE, "min_conf", 0.0)


def track(cls: str, emb, conf: float = 0.9, agg=None):
    agg = agg or patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    agg.observe("r", "CAM", "s", 1, obs(0, cls, emb, conf))
    agg.observe("r", "CAM", "s", 1, obs(500, cls, emb, conf))
    return agg.flush("r")[0]


@pytest.mark.parametrize("seen", ["jeepney", "van", "bus", "car"])
def test_a_truck_that_looks_like_something_else_becomes_other(prompts, seen):
    final = track("truck", looks_like(seen, mix=0.5))
    assert final.vehicle_type == "other"
    assert final.thumbnail_b64 == "truck-500" and final.color == "red"  # only the type changes


def test_a_truck_that_looks_like_a_truck_stays(prompts):
    assert track("truck", looks_like("truck")).vehicle_type == "truck"


@pytest.mark.parametrize("cls", ["bus", "car", "motorcycle", "person"])
def test_other_types_are_never_touched(prompts, cls):
    assert track(cls, looks_like("jeepney")).vehicle_type == cls


def test_low_type_confidence_also_counts_when_asked(prompts, monkeypatch):
    assert track("truck", looks_like("truck"), conf=0.25).vehicle_type == "truck"  # default: confidence not used
    monkeypatch.setitem(patches.OTHER_VEHICLE, "min_conf", 0.3)
    assert track("truck", looks_like("truck"), conf=0.25).vehicle_type == "other"
    assert track("truck", looks_like("truck"), conf=0.35).vehicle_type == "truck"


def test_off_until_the_worker_installed_the_prompts():
    assert patches.OTHER_VEHICLE["matrix"] is None
    assert track("truck", looks_like("jeepney")).vehicle_type == "truck"


def test_a_vector_of_another_size_is_left_alone(prompts):
    assert track("truck", [1.0, 0.0]).vehicle_type == "truck"


def test_without_the_class_consistent_aggregator(prompts, monkeypatch):
    monkeypatch.setattr(aggregation, "TrackAggregator", aggregation.TrackAggregator)
    monkeypatch.setattr(processor, "TrackAggregator", processor.TrackAggregator)
    patches.install_other_vehicle_aggregator()
    assert aggregation.TrackAggregator is processor.TrackAggregator is patches.OtherVehicleAggregator
    agg = patches.OtherVehicleAggregator(timeout_seconds=3, min_frames=1)
    assert track("truck", looks_like("van", 0.5), agg=agg).vehicle_type == "other"


def test_the_checkpointed_aggregator_relabels_after_a_restore(prompts):
    agg = patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    agg.observe("r", "CAM", "s", 1, obs(0, "truck", looks_like("jeepney")))
    restored = pickle.loads(pickle.dumps(agg))  # pipeline/worker.py keeps it in PostgreSQL between chunks
    restored.observe("r", "CAM", "s", 1, obs(500, "truck", looks_like("jeepney")))
    assert type(restored) is patches.ClassConsistentAggregator
    assert restored.flush("r")[0].vehicle_type == "other"


def test_install_builds_one_unit_row_per_class_from_the_engine(monkeypatch):
    monkeypatch.setattr(patches, "OTHER_VEHICLE", dict(patches.OTHER_VEHICLE))
    engine = make_engine()
    patches.install_other_vehicle(engine, 0.3)
    matrix = patches.OTHER_VEHICLE["matrix"]
    assert matrix.shape[0] == len(NAMES) and np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert patches.OTHER_VEHICLE["names"] == NAMES and patches.OTHER_VEHICLE["min_conf"] == 0.3


# ------------------------------------------------------------------------------------------------------ API side
def parse(text):
    return nlq.RuleBasedParser({"giao lo a": "CAM-01"}, ["CAM-01", "CAM-02"]).parse(text, NOW)


@pytest.fixture
def words(monkeypatch):
    """others.py then questions.py, as app.py installs them; every shared table is restored after the test."""
    monkeypatch.setattr(nlq, "VEHICLE_PHRASES", dict(nlq.VEHICLE_PHRASES))
    monkeypatch.setattr(nlq, "STOPWORDS", set(nlq.STOPWORDS))
    monkeypatch.setattr(vocabulary, "VEHICLE_LABELS_VI", dict(vocabulary.VEHICLE_LABELS_VI))
    items = llm.SCHEMA["properties"]["filters"]["properties"]["vehicle_type"]["items"]
    monkeypatch.setitem(items, "enum", list(items["enum"]))
    for name in ("_vehicles", "_colors"):
        monkeypatch.setattr(nlq.RuleBasedParser, name, staticmethod(getattr(nlq.RuleBasedParser, name)))
    patches.install_stopwords("con")
    others.install_other_vehicle_words()
    questions.install_people_words()
    yield
    monkeypatch.undo()
    questions._build_patterns()  # back to the original phrase list


@pytest.mark.parametrize(("text", "types", "colours"), [
    ("phương tiện khác", ["other"], []),
    ("jeepney màu đỏ", ["other"], ["red"]),
    ("xe jeepney đỏ đang chạy", ["other"], ["red"]),
    ("xe van màu trắng", ["other"], ["white"]),
    ("xe ba gác", ["other"], []),
    ("other vehicles", ["other"], []),
    ("người lái xe jeepney", ["other"], []),
    ("xe tải màu trắng", ["truck"], ["white"]),
    ("xe vẫn đứng yên", [], []),  # "vẫn", not a van
    ("xe tải ở đường Văn Cao", ["truck"], []),
])
def test_the_words_that_ask_for_other_vehicles(words, text, types, colours):
    filters = parse(text).filters
    assert filters.vehicle_type == types and filters.color == colours


def test_any_vehicle_includes_other_vehicles(words):
    assert parse("xe chở nhiều người").filters.vehicle_type == [*questions.VEHICLES, "other"]


def test_xe_van_typed_without_diacritics_is_a_van(words):
    assert parse("xe van dung yen").filters.vehicle_type == ["other"]


def test_the_evaluation_questions_do_not_change(request):
    texts = [q["text"] for n in yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["needs"] for q in n["queries"]]
    before = [parse(t) for t in texts]
    request.getfixturevalue("words")
    assert len(texts) >= 45 and [parse(t) for t in texts] == before


def test_label_title_and_llm_schema(words):
    assert vocabulary.result_title("other", "red", None, "moving").startswith("Phương tiện khác màu đỏ")
    assert "other" in llm.SCHEMA["properties"]["filters"]["properties"]["vehicle_type"]["items"]["enum"]
