"""The patched engine inside the real worker: the state is pickled into the database after every chunk and restored,
possibly in another process, before the next one (pipeline/worker.py)."""

from aifix_overlay import patches
from fakes import make_engine
from sqlalchemy import select
from test_durable_pipeline import frames_for

from trafficlens.db.models import PipelineStateRow, TrackRow
from trafficlens.pipeline.worker import RunWorker


def patched_worker(container, bus):
    engine = patches.install_rider_fix(patches.install_tracker_fix(make_engine(), 0.5, 0.3, 0.25, 0.8))
    ctx = container.ctx
    return RunWorker(ctx.settings, ctx.db, engine, ctx.store, ctx.vectors, bus)


def test_one_track_across_chunks_and_a_replaced_worker(client, container, bus, tmp_path):
    _, frames = frames_for(client, container, bus, tmp_path)
    worker = patched_worker(container, bus)
    for start in range(0, len(frames), 2):
        if start == 4:
            worker = patched_worker(container, bus)  # restarted container
        worker.process(frames[start : start + 2])
    with container.ctx.db.session() as s:
        state = s.get(PipelineStateRow, frames[0]["run_id"])
        tracks = list(s.scalars(select(TrackRow)))
    assert state.finished == 1
    assert [t.frames for t in tracks] == [len(frames) - 2]  # the same single track as with the original engine
