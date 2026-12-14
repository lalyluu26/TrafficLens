"""Spark executor-side parsing contract (Kafka replaced by static records)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pyspark = pytest.importorskip("pyspark")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spark"))

from fakes import write_video  # noqa: E402
from helpers import PipelineHarness, camera, cmd, progress  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    session = SparkSession.builder.master("local[1]").appName("tl-test").config("spark.ui.enabled", "false").getOrCreate()
    yield session
    session.stop()


def test_frames_from_kafka_records_reach_the_processor(spark, client, container, bus, tmp_path):
    import stream_job

    path = write_video(tmp_path / "cam1.mp4", seconds=4)
    client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))])
    source_id = container.state.build().sources[0].id
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})

    harness = PipelineHarness(container, bus)
    s = container.ctx.settings
    bus.drain([s.topic_control], "trafficlens-simulator", harness.simulator.handle)
    for player in list(harness.simulator.players.values()):
        player.join(timeout=20)
    records: list[str] = []
    bus.drain([s.topic_frames], "spark", lambda _t, p: records.append(json.dumps(p)))
    assert records

    raw = spark.createDataFrame([(0, i, r.encode()) for i, r in enumerate(reversed(records))],
                                "partition int, offset long, value binary")
    rows = [row.asDict() for row in stream_job.parse_frames(raw).orderBy("run_id", "final", "frame_no").toLocalIterator()]
    assert [r["frame_no"] for r in rows if not r["final"]] == sorted(r["frame_no"] for r in rows if not r["final"])
    assert rows[-1]["final"] is True

    harness.processor.process(rows)
    # This static parsing test substitutes the streaming query, so acknowledge
    # its successful commit explicitly. Real commit timing has its own smoke test.
    progress(container, rows[-1]['run_id'], rows[-1]['camera_id'], 'committed', 4)
    bus.drain([s.topic_progress, s.topic_events], "trafficlens-api", container.handle_message)
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["status"] == "played" and run["indexed"] == 4
