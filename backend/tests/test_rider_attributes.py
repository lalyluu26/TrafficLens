from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select, inspect, text

from trafficlens.ai.riders import collect, hsv_color, RiderEncoder, PALETTE, PROMPTS
from trafficlens.core.util import norm
from trafficlens.db.models import TrackRow, RiderRow
from trafficlens.db.session import Database
from trafficlens.nlq.parser import RuleBasedParser
from trafficlens.pipeline.riders import summarize
from trafficlens.repositories.riders import columns, replace_people
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.schemas.state import RiderFilter
from trafficlens.services.results import ResultMapper

NOW = datetime(2026, 12, 29, 10, tzinfo=timezone.utc)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def parse(text):
    return RuleBasedParser({}, ["CAM-01"]).parse(text, NOW)


@pytest.mark.parametrize("text,kind,color,n,people", [
    ("Tìm xe máy màu đỏ", "motorcycle", ["red"], None, []),
    ("Tìm xe máy chở hai người", "motorcycle", [], 2, []),
    ("Xe máy chở không xác định người", "motorcycle", [], "unknown", []),
    ("Xe đạp có người chưa rõ có đội mũ", "bicycle", [], None, [dict(helmet_status="unknown")]),
    ("Xe máy người sau áo khác đội mũ không xác định", "motorcycle", [], None,
     [dict(role="passenger", shirt_color=["other"], helmet_status="helmet", helmet_color=["unknown"])]),
    ("Tìm xe máy có người lái mặc áo trắng", "motorcycle", [], None, [dict(role="driver", shirt_color=["white"])]),
    ("Tìm xe máy có người ngồi sau mặc áo xanh", "motorcycle", [], None,
     [dict(role="passenger", shirt_color=["blue", "green"])]),
    ("Tìm xe máy có người không đội mũ bảo hiểm", "motorcycle", [], None, [dict(helmet_status="no_helmet")]),
    ("Tìm xe máy đỏ chở hai người, người lái đội mũ đen", "motorcycle", ["red"], 2,
     [dict(role="driver", helmet_status="helmet", helmet_color=["black"])]),
    ("Tìm xe máy có người lái áo trắng và người ngồi sau áo đỏ", "motorcycle", [], None,
     [dict(role="driver", shirt_color=["white"]), dict(role="passenger", shirt_color=["red"])]),
    ("Tìm ô tô màu trắng đi từ trái sang phải trong khoảng 8h đến 9h", "car", ["white"], None, []),
    ("Xe đạp chở 6 người người thứ 6 áo cam mũ bạc", "bicycle", [], 6,
     [dict(rider_index=6, shirt_color=["orange"], helmet_color=["silver"], helmet_status="helmet")]),
    ("Xe máy có người mặc áo trắng đội mũ đen", "motorcycle", [], None,
     [dict(shirt_color=["white"], helmet_color=["black"], helmet_status="helmet")]),
])
def test_parser(text, kind, color, n, people):
    for q in (text, norm(text)):
        parsed = parse(q)
        f = parsed.filters
        assert f.vehicle_type == [kind] and f.color == color and f.rider_count == n
        assert f.riders == [RiderFilter(**p) for p in people]
        assert parsed.semantic_text is None
        if kind == "car":
            assert f.direction == "ltr" and [x[11:16] for x in f.time_range] == ["08:00", "09:00"]


def test_attribute_builder_specific_colors_and_direction():
    f = parse("Xe máy màu xám hướng không xác định người thứ 6 áo bạc").filters
    assert f.direction == "unknown" and f.color == ["gray"]
    assert f.riders[0].rider_index == 6 and f.riders[0].shirt_color == ["silver"]


def observations(boxes, pedestrians, image=None):
    raw = [("motorcycle", .94, b) for b in boxes] + [("person", .92, p) for p in pedestrians]
    det = [dict(cls=c, bbox=b, trackNo=i) for i, (c, _, b) in enumerate(raw[:len(boxes)])]
    pending = []
    collect(np.zeros((240, 400, 3), np.uint8) if image is None else image, raw, det, {}, pending)
    return [d["riderView"] for d in det], pending


def test_neighbor_pedestrian_duplicate_ambiguous_and_blur():
    a, b = (20, 100, 160, 200), (155, 100, 295, 200)
    riders = [(64, 32, 104, 156), (210, 32, 250, 156)]
    views, pending = observations([a, b], riders + [(54, 35, 82, 235)])
    assert [len(v["people"]) for v in views] == [1, 1] and not pending
    ambiguous, _ = observations([a, (22, 100, 162, 200)], riders[:1])
    assert all(v["ambiguous"] and not v["people"] for v in ambiguous)
    duplicate, _ = observations([a], [riders[0], riders[0]])
    assert duplicate[0]["ambiguous"]


def test_roi_classification_and_abstention():
    assert hsv_color(np.full((16, 16, 3), (0, 0, 255), np.uint8))[0] == "red"
    image = np.random.default_rng(42).integers(0, 55, (240, 400, 3), dtype=np.uint8)
    image[67:105, :, 2] += 200
    views, pending = observations([(20, 100, 160, 200)], [(64, 32, 104, 156)], image)
    assert len(pending) == 2
    n = len(PALETTE)
    matrix = np.eye(len(PROMPTS))
    fake = SimpleNamespace(embed_prompts=lambda p: matrix, embed_images=lambda imgs: np.stack([
        matrix[2*n] + matrix[2*n+3] + matrix[n+PALETTE.index("black")], matrix[PALETTE.index("red")]]))
    RiderEncoder(fake).describe(pending)
    p = views[0]["people"][0]
    assert p["helmetStatus"][0] == "helmet" and p["shirtColor"][0] == "red"
    assert p["helmetColor"][0] == "black"
    # One detection cannot establish a count or a helmet decision.
    assert summarize("motorcycle", {"motorcycle": [(0, views[0])]}, "ltr", "moving")["status"] == "unknown"


def test_hsv_needs_consensus_and_cannot_overrule_conflicting_clip():
    person = dict(x=.5, y=.1, height=1., association=.8, shirtColorHsv=["blue", .9, 1])
    views = {"bicycle": [(t, dict(ambiguous=False, people=[person])) for t in (0, 400)]}
    p = summarize("bicycle", views, "up", "moving")["people"][0]
    assert p["shirtColor"] == "blue" and p["helmetStatus"] == "unknown"
    person["shirtColorClip"] = ["green", .8, 1]
    assert "shirtColor" not in summarize("bicycle", views, "up", "moving")["people"][0]


def test_child_ahead_and_ambiguous_roles():
    people = [dict(x=x, height=h, y=.2, association=.85) for x, h in ((.8, .5), (.5, 1), (.2, .9))]
    views = {"other": [(t, dict(ambiguous=False, people=people)) for t in (0, 300)]}
    ordered = summarize("other", views, "ltr", "moving")["people"]
    assert [p["role"] for p in ordered] == ["driver", "passenger", "passenger"]
    assert all("riderIndex" not in p for p in summarize("other", views, "up", "moving")["people"])


def attributes():
    first = dict(x=.69, y=.1, height=1., association=.9, shirtColor=["white", .9, 1],
                 helmetColor=["red", .8, 1], helmetStatus=["helmet", .9, 1])
    second = dict(x=.28, y=.1, height=1., association=.8, shirtColor=["red", .8, 1],
                  helmetColor=["black", .8, 1], helmetStatus=["helmet", .9, 1])
    hist = [(0, dict(ambiguous=False, people=[first, second])),
            (500, dict(ambiguous=False, people=[second, first]))]
    return summarize("motorcycle", {"motorcycle": hist}, "ltr", "moving")


def track(tid, attrs=None):
    return TrackRow(id=tid, run_id="run", source_id="source", camera_id="CAM-01", track_no=1,
                    vehicle_type="motorcycle", direction="ltr", first_offset_ms=0, last_offset_ms=500,
                    best_offset_ms=0, first_time=NOW, best_time=NOW, last_time=NOW, created_at=NOW, **columns(attrs))


def test_sql_binds_same_person_and_distinct_people(container):
    attrs = attributes()
    assert attrs["count"] == 2 and attrs["people"][0]["role"] == "driver"
    with container.ctx.db.session() as session:
        session.add_all([track("legacy"), track("new", attrs)])
        for _ in range(2):
            replace_people(session, "new", attrs)
        session.flush()
        assert len(list(session.scalars(select(RiderRow)))) == 2
        def query(q):
            f = parse(q).filters
            return [t.id for t in TrackRepository(session).query(TrackQuery(riders=f.riders, rider_count=f.rider_count))]
        assert query("xe máy chở hai người") == ["new"]
        assert not query("xe máy có người áo trắng mũ đen")
        assert query("xe máy có người áo trắng mũ đỏ") == ["new"]
        assert not query("xe máy có người không đội mũ")
        assert query("xe máy người lái áo trắng và người ngồi sau áo đỏ") == ["new"]
        assert not query("xe máy có người áo trắng và có người mũ đỏ")
        results = ResultMapper(container.ctx).load(session, ["new", "legacy"], {})
        assert results[0].riders[1].helmet_color == "black"
        assert results[0].direction == "ltr" and results[1].rider_status is None
        TrackRepository(session).delete_run("run")
        assert not list(session.scalars(select(RiderRow)))


def test_migration_preserves_legacy_track():
    db = Database("sqlite://")
    with db.engine.begin() as conn:
        conn.execute(text("create table tracks(id varchar(160) primary key)"))
        conn.execute(text("insert into tracks values ('old')"))
    db.create_schema()
    db.create_schema()
    assert inspect(db.engine).has_table("track_riders")
    with db.session() as session:
        assert session.execute(text("select id, rider_count, attribute_version from tracks")).one() == ("old", None, None)


def test_backfill_recovery_preserves_vector_and_track(container, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "dualbranch"))
    from dualbranch_overlay.backfill import sync
    from dualbranch_overlay.config import DualSettings
    from trafficlens.infra.vectors import point_id
    db, vectors = container.ctx.db, container.ctx.vectors
    attrs = attributes()
    with db.session() as session:
        t = track("saved")
        t.pending_riders = attrs
        session.add(t)
    with pytest.raises(RuntimeError, match="Missing primary"):
        sync(db, vectors, "saved", DualSettings().collections)
    with db.session() as session:
        assert session.get(TrackRow, "saved").pending_riders == attrs
    vectors.upsert("saved", [1.] + [0.]*511, {"run_id": "run"})
    assert sync(db, vectors, "saved", DualSettings().collections) == "updated"
    assert sync(db, vectors, "saved", DualSettings().collections) == "unchanged"
    assert sync(db, vectors, "saved", DualSettings().collections, True) == "repaired"
    point = vectors.client.retrieve(vectors.collection, [point_id("saved")], with_vectors=True)[0]
    assert point.payload["rider_count"] == 2 and point.vector[0] == 1
    with db.session() as session:
        assert session.get(TrackRow, "saved").pending_riders is None
        assert len(list(session.scalars(select(RiderRow)))) == 2


def test_direct_offline_through_api_and_backfill(client, container, tmp_path, monkeypatch):
    from helpers import cmd, state
    from test_direct_offline import install_actor, enqueue, NoBroker
    from trafficlens.services.offline import OfflineRunner
    from trafficlens.db.models import SavedRow
    monkeypatch.syspath_prepend(str(SCRIPTS / "dualbranch"))
    from dualbranch_overlay.backfill import run
    from dualbranch_overlay.config import DualSettings
    ctx = container.ctx
    ctx.settings.offline_backend = "direct"
    ctx.settings.streaming_enabled = False
    ctx.settings.ai_batch_size = 2
    monkeypatch.setattr(ctx, "bus", NoBroker())
    engine = ctx.ai.engine
    calls = []

    def detect(image):
        calls.append(1)
        return [("motorcycle", .91, (60, 120, 230, 230)), ("person", .9, (91, 50, 121, 191)),
                ("person", .9, (160, 50, 200, 191))]

    monkeypatch.setattr(engine.detector, "detect", detect)
    install_actor(container, monkeypatch, engine)
    job = enqueue(client, container, tmp_path)
    assert OfflineRunner(container).run_once()
    assert len(calls) == 6  # one detector pass per sampled frame, across three batches
    cmd(container, {"type": "search.update", "patch": {"query": "xe may cho 2 nguoi"}})
    cmd(container, {"type": "search.execute", "history": False})
    card = state(container)["results"][0]
    assert card["riderCount"] == 2 and len(card["riders"]) == 2
    assert all(p["role"] == "unknown" for p in card["riders"])
    with ctx.db.session() as session:
        old = session.get(TrackRow, card["id"])
        tracked_frames = len(old.boxes)
        old.attribute_version = old.rider_status = old.rider_count = None
        replace_people(session, old.id, {"people": []})
        session.add(SavedRow(id=old.id, collection_ids=[], note="preserve", saved_at=NOW))
    assert run(container, job, DualSettings().collections)["updated"] == 1
    with ctx.db.session() as session:
        assert session.get(SavedRow, card["id"]).note == "preserve"
        assert session.get(TrackRow, card["id"]).rider_count == 2
    assert not run(container, job, DualSettings().collections)
    assert len(calls) == 6 + tracked_frames
