"""Order of the cameras: "ở camera A rồi đến camera B", and a trace that never lists one camera twice in a row."""

from __future__ import annotations

import pytest
import scene
from helpers import cmd, state
from sqlalchemy import select
from test_pipeline import ask, index

from dualbranch_overlay.journey import name_cameras, take_route
from trafficlens.db.models import TrackRow

CAMERAS = {"CAM-01": "Giao lộ A", "CAM-02": "Đại lộ B", "CAM-03": "Đường C"}
ALIASES = {"giao lo a": "CAM-01", "dai lo b": "CAM-02", "duong c": "CAM-03"}
A, B, C = CAMERAS

# One red and one white car at A; at B two red cars one after the other, both most similar to the red car of A.
AT_A = [scene.Painted("red", 60, 60, 180, 90, speed=60, until=5), scene.Painted("white", 60, 350, 180, 90, speed=60, until=5)]
AT_B = [scene.Painted("red", 60, 60, 180, 90, speed=60, until=3), scene.Painted("red", 500, 350, 180, 90, speed=30, since=4)]


@pytest.mark.parametrize(("text", "route", "rest"), [
    ("xe buýt ở camera 1 rồi đến camera 2", [A, B], "xe buýt ở"),
    ("xe buýt ở camera A rồi đến camera B", [A, B], "xe buýt ở"),
    ("xe buyt o camera a roi den camera b", [A, B], "xe buyt o"),
    ("xe buýt xanh từ giao lộ A đến đại lộ B", [A, B], "xe buýt xanh từ"),
    ("xe tải ở Giao lộ A, sau đó chạy sang Đại lộ B", [A, B], "xe tải ở"),
    ("xe tải ở giao lộ A chạy qua đại lộ B rồi về đường C", [A, B, C], "xe tải ở"),
    ("xe tải ở giao lộ A trước khi đến đại lộ B", [A, B], "xe tải ở"),
    ("xe tải ở đại lộ B sau khi qua giao lộ A", [A, B], "xe tải ở"),
    ("xe tải ở đại lộ B, trước đó ở giao lộ A", [A, B], "xe tải ở"),
    ("xe tải ở giao lộ A từ 7 giờ đến 8 giờ rồi sang đại lộ B", [A, B], "xe tải ở từ 7 giờ đến 8 giờ"),
    ("a red car at CAM-01 then CAM-02", [A, B], "a red car at"),
    # no order: left as typed
    ("xe tải ở giao lộ A và đại lộ B", [], None),
    ("xe tải ở giao lộ A hoặc đại lộ B", [], None),
    ("xe tải ở giao lộ A từ 7 giờ đến 8 giờ và đại lộ B", [], None),
    ("xe tải ở giao lộ A màu đen đại lộ B", [], None),
    ("xe tải ở giao lộ A rồi đi đâu", [], None),
    ("xe tải màu trắng", [], None),
])
def test_take_route(text, route, rest):
    named = name_cameras(text, CAMERAS)
    assert take_route(named, ALIASES, CAMERAS) == (route, named if rest is None else rest)


def test_a_letter_that_names_no_camera_or_two_stays():
    assert name_cameras("xe ở camera D", CAMERAS) == "xe ở camera D"
    assert name_cameras("xe ở camera A", {**CAMERAS, "CAM-04": "Ngã tư A"}) == "xe ở camera A"
    assert name_cameras("xe ở camera an ninh", CAMERAS) == "xe ở camera an ninh"


@pytest.fixture
def town(client, container, bus, tmp_path):
    index(client, container, bus, scene.write(tmp_path / "cam1.mp4", AT_A, seconds=8), "CAM-01")
    index(client, container, bus, scene.write(tmp_path / "cam2.mp4", AT_B, seconds=8), "CAM-02")
    return container


def cars(container) -> dict[str, TrackRow]:
    with container.ctx.db.session() as s:
        rows = list(s.scalars(select(TrackRow).order_by(TrackRow.camera_id, TrackRow.first_time, TrackRow.color)))
    assert [(t.camera_id, t.color) for t in rows] == [("CAM-01", "red"), ("CAM-01", "white"), ("CAM-02", "red"), ("CAM-02", "red")]
    return dict(zip(("red at A", "white at A", "first at B", "second at B"), rows))


def steps(container, track: TrackRow) -> list[tuple[str, str]]:
    cmd(container, {"type": "trace.start", "resultId": track.id})
    return [(s["cameraId"], s["resultId"]) for s in state(container)["trace"]["steps"]]


def test_trace_has_one_track_per_camera_visit(town):
    t = cars(town)
    # Both cars of B chose the red car of A. Only the first one takes its identity now; runs indexed before that rule
    # gave it to both, and their traces must stay right.
    shared = t["red at A"].global_id
    assert t["first at B"].global_id == shared != t["second at B"].global_id
    with town.ctx.db.session() as s:
        s.get(TrackRow, t["second at B"].id).global_id = shared
    town.ctx.vectors.set_payload(t["second at B"].id, {"global_id": shared})
    seen = steps(town, t["red at A"])
    assert [camera for camera, _ in seen] == ["CAM-01", "CAM-02"] and seen[0][1] == t["red at A"].id
    assert "đã bỏ 1 lượt" in state(town)["trace"]["note"]
    for k in ("first at B", "second at B"):  # the chosen result always stays in its own trace
        assert steps(town, t[k]) == [("CAM-01", t["red at A"].id), ("CAM-02", t[k].id)]
    trace = state(town)["trace"]
    assert trace["steps"][0]["score"] == 1.0 and 0.72 <= trace["steps"][1]["score"] <= 1.0 and trace["steps"][1]["method"] == "seed"


def test_a_then_b(town):
    t = cars(town)
    found = ask(town, "ô tô ở camera A rồi đến camera B")
    assert [r["id"] for r in found["results"]] == [t["red at A"].id]  # not the white car, and nothing of camera B
    assert "đến Đại lộ B sau" in found["results"][0]["title"]
    assert found["parsed"]["filters"]["cameras"] == ["CAM-01", "CAM-02"] and found["parsed"]["intent"] == "trace"
    assert any(n == "Thứ tự camera: Giao lộ A → Đại lộ B." for n in found["parsed"]["notes"])
    assert any(n.startswith("1 trong 2 đối tượng ở Giao lộ A") for n in found["parsed"]["notes"])
    trace = state(town)["trace"]
    assert [s["cameraId"] for s in trace["steps"]] == ["CAM-01", "CAM-02"] and trace["steps"][0]["resultId"] == t["red at A"].id

    assert ask(town, "có bao nhiêu ô tô từ giao lộ A đến đại lộ B")["stats"]["total"] == 1
    assert ask(town, "ô tô trắng từ giao lộ A đến đại lộ B")["results"] == [] and "trace" not in state(town)
    back = ask(town, "ô tô ở đại lộ B rồi đến giao lộ A")  # the test graph has no edge in this direction
    assert back["results"] == [] and any("không có đường đi" in n for n in back["parsed"]["notes"])
    both = ask(town, "ô tô ở giao lộ A và đại lộ B")  # no order: as before
    assert len(both["results"]) == 4 and all("đến" not in r["title"] for r in both["results"])


def test_form_filters_apply_to_the_first_camera(town):
    question = "ô tô ở giao lộ A rồi đến đại lộ B"
    assert len(ask(town, question, camera="CAM-01")["results"]) == 1
    other = ask(town, question, camera="CAM-02")
    assert other["results"] == [] and any("Bộ lọc camera CAM-02" in n for n in other["parsed"]["notes"])
    assert ask(town, question, camera="all", date="2020-01-01")["results"] == []


def test_a_then_b_without_online_links(town):
    """B was processed before A: nothing was linked, the vectors are compared when the question is asked."""
    t = cars(town)
    with town.ctx.db.session() as s:
        for row in s.scalars(select(TrackRow)):
            row.global_id = row.link_score = None
    for row in t.values():
        town.ctx.vectors.set_payload(row.id, {"global_id": None})
    found = ask(town, "ô tô ở giao lộ A rồi đến đại lộ B")
    assert [r["id"] for r in found["results"]] == [t["red at A"].id]
    assert [s["cameraId"] for s in state(town)["trace"]["steps"]] == ["CAM-01", "CAM-02"]
