"""Recover rider metadata for completed Offline runs, preserving all track identities."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import undefer

from trafficlens.ai.riders import TYPES, iou
from trafficlens.api.container import Container
from trafficlens.core.config import get_settings
from trafficlens.db.models import CameraRow, RunRow, SourceRow, TrackRow
from trafficlens.domain.rules import is_complete
from trafficlens.infra.vectors import VectorFilter, point_id
from trafficlens.pipeline.riders import VERSION, remember, summarize
from trafficlens.repositories.riders import columns, replace_people, summary
from trafficlens.services.offline import OfflineRunner

from .branches import branch_of
from .config import DualSettings
from .store import TrackBoxesRow, unpack_boxes


def sync(db, vectors, tid, collections, repair=False):
    # The durable SQL intent survives an interruption between any two writes.
    with db.session() as session:
        t = session.scalar(select(TrackRow).options(undefer(TrackRow.pending_riders)).where(
            TrackRow.id == tid).with_for_update())
        if not t:
            return "removed"
        attrs = t.pending_riders
        if not attrs and (not repair or not t.attribute_version):
            return "unchanged"
        payload = summary(attrs) if attrs else dict(attribute_version=t.attribute_version, rider_count=t.rider_count,
                                                    rider_status=t.rider_status)
        client = vectors.client
        if not client.retrieve(vectors.collection, ids=[point_id(tid)], with_vectors=False):
            raise RuntimeError(f"Missing primary vector {tid}. Kept SQL intent.")
        branch = branch_of(t.vehicle_type)
        if branch and client.collection_exists(collections[branch]):
            client.set_payload(collections[branch], payload=payload,
                               points=VectorFilter(track_ids=[tid]).to_qdrant(), wait=True)
        vectors.set_payload(tid, payload)
        if attrs:
            for key, value in columns(attrs).items():
                setattr(t, key, value)
            replace_people(session, tid, attrs)
            t.pending_riders = None
        return "updated" if attrs else "repaired"


def align_frame(frame, items, detections, history):
    for tid, kind, box in items:
        scored = sorted(((iou(box, d["bbox"]), i) for i, d in enumerate(detections)
                         if d["cls"] == kind or (kind == "other" and d["cls"] == "truck")), reverse=True)
        if not scored or scored[0][0] < .6 or (len(scored) > 1 and scored[0][0]-scored[1][0] < .15):
            continue
        d = detections[scored[0][1]]
        if any(other != tid and iou(b, d["bbox"]) >= scored[0][0]-.15 for other, _, b in items):
            continue
        remember(history[tid], frame.offset_ms, kind, d.get("riderView"))


def frame_input(token, frame):
    return dict(runId=token,frameNo=frame.frame_no,offsetMs=frame.offset_ms,jpegB64=frame.jpeg_b64,
                **({"sourceJpegB64":frame.source_jpeg_b64} if frame.source_jpeg_b64 else {}))


def run(container, run_id, collections, repair=False):
    ctx = container.ctx
    with ctx.db.session() as session:
        job = session.get(RunRow, run_id)
        if not job or job.mode != "offline":
            raise ValueError("Expected an Offline run ID")
        source = session.get(SourceRow, job.source_id)
        camera = session.get(CameraRow, job.camera_id)
        if not source or not is_complete(job, source.duration):
            raise ValueError("Run is incomplete or source unavailable")
        tracks = list(session.scalars(select(TrackRow).where(
            TrackRow.run_id == run_id, TrackRow.vehicle_type.in_(TYPES)).options(
                undefer(TrackRow.boxes), undefer(TrackRow.pending_riders))))
        targets = defaultdict(list)
        for t in tracks:
            if repair or t.pending_riders or t.attribute_version:
                continue
            boxes = t.boxes
            if not boxes:
                old = session.get(TrackBoxesRow, t.id)
                if old:
                    times, pixels = unpack_boxes(old.boxes, old.frame_w, old.frame_h)
                    boxes = [[int(ms), *(xy / ([old.frame_w, old.frame_h]*2)).tolist()]
                             for ms, xy in zip(times, pixels, strict=True)]
            for ms, *box in boxes or []:
                targets[int(ms)].append((t.id, t.vehicle_type, box))
    stats = Counter()
    for t in tracks:
        if t.pending_riders or repair:
            stats[sync(ctx.db, ctx.vectors, t.id, collections, repair)] += 1
    if repair:
        return stats
    history = defaultdict(dict)
    if targets:
        if ctx.store.size(source.object_key) != source.size:
            raise RuntimeError("Missing or incomplete video")
        runner = OfflineRunner(container)
        token = "attributes_" + uuid4().hex
        batch = []

        def process():
            results = ctx.ai.detect([frame_input(token,f) for f, _ in batch])
            for (frame, items), result in zip(batch, results, strict=True):
                if result["frameNo"] != frame.frame_no:
                    raise RuntimeError("Unexpected frame order")
                align_frame(frame, items, result["detections"], history)
            batch.clear()

        try:
            for frame in runner._frames(job, source, camera):
                items = next((targets[ms] for ms in (frame.offset_ms, frame.offset_ms-1, frame.offset_ms+1)
                              if ms in targets), [])
                if not items:
                    continue
                scale = [frame.width, frame.height] * 2
                batch.append((frame, [(tid, kind, [x*y for x, y in zip(box, scale)]) for tid, kind, box in items]))
                if len(batch) == runner.batch_size:
                    process()
            if batch:
                process()
        finally:
            ctx.ai.release_run(token)
    for t in tracks:
        if t.attribute_version or t.pending_riders:
            continue
        if t.id not in history:
            stats["insufficient_matching_boxes"] += 1
            continue
        attrs = summarize(t.vehicle_type, history[t.id], t.direction, t.motion)
        with ctx.db.session() as session:
            current = session.get(TrackRow, t.id, with_for_update=True)
            if not current or current.attribute_version or current.pending_riders:
                continue
            current.pending_riders = attrs
        stats[sync(ctx.db, ctx.vectors, t.id, collections)] += 1
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--repair", action="store_true", help="Replay pending writes and repair payloads without inference")
    args = parser.parse_args()
    settings = get_settings()
    if settings.streaming_enabled or settings.offline_backend != "direct":
        parser.error("Run inside the dev:offline API container")
    print(json.dumps(dict(version=VERSION, results=run(Container.build(settings), args.run_id,
                                                    DualSettings().collections, args.repair))))
