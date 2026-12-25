"""questions.py: "người" describes or rides a vehicle, or is the object that is searched."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from aifix_overlay import patches, questions

from trafficlens.nlq import parser as nlq

NOW = datetime(2026, 12, 21, 20, tzinfo=timezone.utc)
QUERIES = Path(__file__).resolve().parents[2] / "eval" / "queries.yaml"
RIDERS = ["motorcycle", "bicycle"]


def parse(text):
    return nlq.RuleBasedParser({"giao lo a": "CAM-01"}, ["CAM-01", "CAM-02"]).parse(text, NOW)


@pytest.fixture
def fixed(monkeypatch):
    monkeypatch.setattr(nlq, "STOPWORDS", set(nlq.STOPWORDS))
    for name in ("_vehicles", "_colors"):  # restored after the test
        monkeypatch.setattr(nlq.RuleBasedParser, name, staticmethod(getattr(nlq.RuleBasedParser, name)))
    patches.install_stopwords("con")
    questions.install_people_words()


@pytest.mark.parametrize(("text", "types", "colours"), [
    # 1. people describe the vehicle
    ("xe hai bánh chở hai người", RIDERS, []),
    ("xe máy chở hai người", ["motorcycle"], []),
    ("xe buýt màu vàng chở nhiều người", ["bus"], ["yellow"]),
    ("xe chở nhiều người", questions.VEHICLES, []),
    ("bus with many people", ["bus"], []),
    # 2. people who ride are the vehicle
    ("người đi xe đội mũ bảo hiểm vàng", RIDERS, []),
    ("nguoi di xe doi mu bao hiem vang", RIDERS, []),
    ("người chạy xe máy", ["motorcycle"], []),
    ("người mặc áo đỏ đi xe máy", ["motorcycle"], []),
    ("hai người trên xe máy ở giao lộ A", ["motorcycle"], []),
    ("people on motorbikes", ["motorcycle"], []),
    # 3. whose colour it is
    ("người đi xe máy màu trắng", ["motorcycle"], ["white"]),
    ("người đi xe máy mặc áo trắng", ["motorcycle"], []),
    ("person riding a bike with a yellow helmet", ["bicycle"], []),
    ("người mặc áo màu trắng", ["person"], ["white"]),
    ("người mặc áo màu trắng đội mũ vàng", ["person"], ["white"]),
])
def test_the_vehicle_is_meant(fixed, text, types, colours):
    filters = parse(text).filters
    assert sorted(filters.vehicle_type) == sorted(types) and filters.color == colours


@pytest.mark.parametrize("text", [
    "người đi bộ", "con người", "người đứng chờ xe buýt", "người đứng cạnh xe buýt", "người và xe máy", "xe máy, người đi bộ",
    "xe máy hoặc người", "bãi xe có nhiều người", "trạm xe buýt có nhiều người", "người ngồi trên xe lăn", "cars and people",
    "xe buýt màu xanh", "ô tô màu đỏ đang dừng", "có bao nhiêu người đi bộ ở giao lộ A",
])
def test_other_questions_are_read_as_before(text, request):
    before = parse(text)
    request.getfixturevalue("fixed")
    after = parse(text)
    assert after.filters == before.filters and after.intent == before.intent


def test_the_evaluation_questions_do_not_change(request):
    texts = [q["text"] for n in yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["needs"] for q in n["queries"]]
    before = [parse(t) for t in texts]
    request.getfixturevalue("fixed")
    assert len(texts) >= 45 and [parse(t) for t in texts] == before


def test_the_colour_of_a_helmet_stays_in_the_description(fixed):
    assert parse("người đi xe đội mũ bảo hiểm vàng").semantic_text == "đội mũ bảo hiểm vàng"
