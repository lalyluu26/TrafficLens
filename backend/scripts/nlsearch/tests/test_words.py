from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trafficlens.nlq import parser as nlq

NOW = datetime(2026, 12, 30, 10, 0, tzinfo=timezone(timedelta(hours=7)))


@pytest.fixture
def ask(monkeypatch):
    from nlsearch_overlay import words

    monkeypatch.setattr(nlq, "VEHICLE_PHRASES", dict(nlq.VEHICLE_PHRASES))
    monkeypatch.setattr(nlq.RuleBasedParser, "parse", nlq.RuleBasedParser.parse)  # restored after the test
    words.install_truck_words()
    parser = nlq.RuleBasedParser({"hang xanh": "CAM-01"}, ["CAM-01", "CAM-02"])
    return lambda text: parser.parse(text, NOW)


@pytest.mark.parametrize(("text", "colors", "semantic"), [
    ("xe tải", [], None),
    ("xe container đỏ", ["red"], "xe container"),
    ("xe đầu kéo màu trắng", ["white"], "xe đầu kéo"),
    ("xe bồn", [], "xe bồn"),
    ("xe trộn bê tông", [], "xe trộn bê tông"),
    ("xe bán tải trắng", ["white"], "xe bán tải"),
    ("xe ben", [], "xe ben"),
    ("rơ moóc", [], "rơ moóc"),
    ("xe tải phủ bạt", [], "phủ bạt"),
    ("white dump truck", ["white"], "dump truck"),
])
def test_truck_questions(ask, text, colors, semantic):
    parsed = ask(text)
    assert parsed.filters.vehicle_type == ["truck"], parsed
    assert parsed.filters.color == colors and parsed.semantic_text == semantic


def test_ben_as_a_side_is_not_a_dump_truck(ask):
    assert ask("xe bên trái đường").filters.vehicle_type == []
    assert ask("xe be\u0302n pha\u0309i").filters.vehicle_type == []  # decomposed characters (macOS, some keyboards)
    assert ask("xe ben tren cau").filters.vehicle_type == ["truck"]  # no diacritics: still the vehicle


def test_other_questions_do_not_change(ask):
    parsed = ask("có bao nhiêu xe máy đỏ đi qua camera 2")
    assert (parsed.intent, parsed.filters.vehicle_type, parsed.filters.color) == ("count", ["motorcycle"], ["red"])
    assert parsed.filters.cameras == ["CAM-02"] and parsed.semantic_text is None
    relation = ask("xe tải bên cạnh xe buýt").relation
    assert relation.anchor.vehicle_type == ["truck"] and relation.target.vehicle_type == ["bus"]


def test_installing_twice_changes_nothing(ask):
    from nlsearch_overlay import words

    current = nlq.RuleBasedParser.parse
    words.install_truck_words()
    assert nlq.RuleBasedParser.parse is current
