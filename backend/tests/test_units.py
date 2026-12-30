from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from trafficlens.ai.models import normalise_vn_plate
from trafficlens.domain.topology import Edge
from trafficlens.nlq.parser import RuleBasedParser, plate_distance
from trafficlens.pipeline.aggregation import Observation, TrackAggregator, direction_of, vote_plate
from trafficlens.pipeline.linking import LinkWeights, TrackSignature, link_score, spatiotemporal_score

NOW = datetime(2026, 11, 30, 21, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
PARSER = RuleBasedParser({"hang xanh": "CAM-01", "nga tu hang xanh": "CAM-01", "dai lo b": "CAM-02"},
                         ["CAM-01", "CAM-02", "CAM-03"])


def parse(text: str):
    return PARSER.parse(text, NOW)


def test_thesis_example_is_parsed_to_the_intermediate_representation():
    p = parse("Xe tải màu xanh đi qua ngã tư Hàng Xanh từ 7 giờ đến 8 giờ sáng nay rồi đi đâu?")
    assert p.intent == "trace"
    assert p.filters.vehicle_type == ["truck"]
    assert p.filters.color == ["blue", "green"]  # "Xanh" of Hàng Xanh is a place, not a colour
    assert p.filters.cameras == ["CAM-01"]
    assert p.filters.time_range == ["2026-11-30T07:00:00+07:00", "2026-11-30T08:00:00+07:00"]
    assert p.semantic_text is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tim cho toi xe tai den o cam 2", {"vehicle_type": ["truck"], "color": ["black"], "cameras": ["CAM-02"]}),
        ("có bao nhiêu xe máy qua Đại lộ B chiều hôm qua", {"vehicle_type": ["motorcycle"], "cameras": ["CAM-02"]}),
        ("white truck from 7am to 8am", {"vehicle_type": ["truck"], "color": ["white"]}),
        ("xe biển số 51C-123.45", {"plate": "51C12345"}),
        ("bien so 51C*", {"plate": "51C*"}),
        ("xe đi từ trái sang phải", {"direction": "ltr"}),
    ],
)
def test_slot_filling(text, expected):
    filters = parse(text).filters.model_dump(by_alias=False)
    for key, value in expected.items():
        assert filters[key] == value


def test_count_intent_and_relative_times():
    p = parse("có bao nhiêu xe máy qua Đại lộ B chiều hôm qua")
    assert p.intent == "count"
    assert p.filters.time_range == ["2026-11-29T12:00:00+07:00", "2026-11-29T18:00:00+07:00"]
    assert parse("ô tô trong 30 phút qua").filters.time_range == ["2026-11-30T20:30:00+07:00", "2026-11-30T21:00:00+07:00"]
    assert parse("xe lúc 8 giờ tối").filters.time_range == ["2026-11-30T19:30:00+07:00", "2026-11-30T20:30:00+07:00"]
    assert parse("tìm cho tôi xe tải").filters.time_range is None  # "tôi" (me) is not "tối" (evening)


def test_open_description_goes_to_semantic_text():
    p = parse("ô tô màu đỏ có thùng phủ bạt")
    assert p.filters.color == ["red"] and p.semantic_text == "thùng phủ bạt"


def test_plate_helpers():
    assert plate_distance("51C12345", "51C12346") == 1
    assert normalise_vn_plate("51C-123.45") == "51C12345"
    assert normalise_vn_plate("5lC 12345") == "51C12345"  # l → 1 in the province digits
    assert normalise_vn_plate("hello") is None
    plate, conf = vote_plate([("51C12345", 0.9), ("51C12346", 0.6), ("51C12345", 0.8), ("5C1234", 0.9)])
    assert plate == "51C12345" and 0 < conf <= 1


def _obs(offset: int, x: float, color: str = "white") -> Observation:
    when = datetime(2026, 11, 30, tzinfo=timezone.utc)
    return Observation(offset_ms=offset, event_time=when, vehicle_type="truck", conf=0.9, bbox=(x, 10, x + 50, 40),
                       frame_w=640, frame_h=360, quality=x / 1000, embedding=[1.0, 0.0], color=color,
                       color_conf=0.8, thumbnail_b64="AA==")


def test_aggregator_votes_and_expires():
    agg = TrackAggregator(timeout_seconds=3, min_frames=2)
    for i, x in enumerate((10, 100, 200, 300)):
        agg.observe("run", "CAM-01", "src", 7, _obs(i * 500, x, "white" if i else "gray"))
    assert agg.expire("run", 2000) == []  # still visible
    (track,) = agg.expire("run", 5000)
    assert track.track_id == "r_run_1_7"  # best shot = largest x (highest quality) at 1.5 s
    assert track.color == "white" and track.direction == "ltr" and track.frames == 4
    assert [box[0] for box in track.boxes] == [0, 500, 1000, 1500]
    assert track.boxes[-1][1:] == pytest.approx([300 / 640, 10 / 360, 350 / 640, 40 / 360], abs=1e-6)
    assert len(track.embeddings) == 4  # all best shots are kept separately for multi-shot Re-ID
    assert direction_of([[0, 0.5, 0.2], [1, 0.5, 0.8]]) == "down"


def test_aggregator_resumes_checkpoint_without_boxes():
    agg = TrackAggregator(timeout_seconds=3, min_frames=2)
    agg.observe("run", "CAM-01", "src", 7, _obs(0, 10))
    del agg._tracks["run"][7].boxes  # checkpoint from before box storage
    agg.observe("run", "CAM-01", "src", 7, _obs(500, 20))
    (track,) = agg.flush("run")
    assert [box[0] for box in track.boxes] == [500]


def test_link_score_rules():
    edge = Edge("CAM-01", "CAM-02", 10, 50)
    w = LinkWeights(0.6, 0.2, 0.2, 0.8)
    a = TrackSignature("a", "CAM-01", "truck", "51C12345", 0.9, 0, 10)
    b = TrackSignature("b", "CAM-02", "truck", "51C12345", 0.95, 40, 45)
    assert spatiotemporal_score(30, edge) == 1.0 and spatiotemporal_score(60, edge) == 0.0
    assert link_score(0.2, 30, edge, a, b, w) >= 0.95  # confident identical plate: hard link
    c = TrackSignature("c", "CAM-02", "truck", "29A99999", 0.95, 40, 45)
    assert link_score(0.99, 30, edge, a, c, w) == 0.0  # clearly different plates veto
    d = TrackSignature("d", "CAM-02", "car", None, 0.0, 40, 45)
    assert 0 < link_score(0.9, 30, edge, a, d, w) < link_score(0.9, 30, edge, a, TrackSignature("e", "CAM-02", "truck", None, 0.0, 40, 45), w)
