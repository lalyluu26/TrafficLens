"""Optional local clip verification adapted from clip-query/find_clip and verify_match."""
from __future__ import annotations

import io
from collections import defaultdict
import base64
import heapq
from PIL import Image
from sqlalchemy import select

import av
import numpy as np

from ..core.errors import DomainError
from ..db.models import KeyframeRow, RunRow, SourceRow
from .media import MAX_PIXELS, open_source

FPS = 10


def _sequence(file, fmt: str, start: float, end: float):
    """At most 10 samples/s, sampled against actual source PTS within [start, end)."""
    values, times = [], []
    with av.open(file, format=fmt, options={"protocol_whitelist": "pipe"}) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        origin = stream.start_time
        if origin is not None and start > 0:
            video.seek(origin + int(start / stream.time_base), stream=stream, backward=True)
        for i, frame in enumerate(video.decode(stream)):
            if i >= 12000 or frame.width * frame.height > MAX_PIXELS:
                raise DomainError("Vượt giới hạn đối chiếu video.")
            if frame.pts is None:
                continue
            if origin is None:
                origin = frame.pts
            offset = float((frame.pts - origin) * stream.time_base)
            if offset >= end:
                break
            if offset + 0.0001 < start + len(values) / FPS:
                continue
            times.append(offset)
            values.append(frame.reformat(width=48, height=28, format="rgb24").to_ndarray())
    return np.asarray(values, dtype=np.float32), times


def _best_window(query, frames, times):
    if len(frames) < len(query) or not len(query):
        return None
    mse, start = min((float(np.mean((frames[i:i + len(query)] - query) ** 2)), times[i])
                     for i in range(len(frames) - len(query) + 1))
    return {"start_seconds": start, "mean_pixel_squared_error": mse, "samples": len(query)}


def align(ctx, data: bytes, duration: float, hits: list) -> list:
    """Refine up to fifteen best CLIP candidate videos. Never scan past committed source progress."""
    fmt = "webm" if data.startswith(b"\x1aE\xdf\xa3") else "mp4"
    query, _ = _sequence(io.BytesIO(data), fmt, 0, duration)
    groups = defaultdict(list)
    for hit in hits:
        groups[hit["entity"]["run_id"]].append(hit)
    aligned = {}
    for run_id, group in list(groups.items())[:15]:
        with ctx.db.session() as session:
            run = session.get(RunRow, run_id)
            if not run or run.indexed < duration:
                continue
            source = session.get(SourceRow, run.source_id)
        for hit in group[:5]:
            anchor = hit["entity"]["time"]
            start, end = max(0, anchor - duration - 2), min(run.indexed, anchor + duration + 2)
            with open_source(ctx.store, source.object_key) as file:
                frames, times = _sequence(file, "mp4", start, end)
            match = _best_window(query, frames, times)
            if match and match["start_seconds"] + duration <= run.indexed + 0.001:
                old = aligned.get(run_id)
                if not old or match["mean_pixel_squared_error"] < old["mean_pixel_squared_error"]:
                    aligned[run_id] = {**match, "end_seconds": match["start_seconds"] + duration}
                if match["mean_pixel_squared_error"] == 0:
                    break
    for hit in hits:
        if hit["entity"]["run_id"] in aligned:
            hit["alignment"] = aligned[hit["entity"]["run_id"]]
    return sorted(hits, key=lambda h: h.get("alignment", {}).get("mean_pixel_squared_error", float("inf")))


def _rgb(data):
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGB").resize((24, 14)), dtype=np.float32).reshape(-1)


def pixel_search(frames, images, flt, limit):
    """find_clip.scan, using committed evidence in place of a batch directory."""
    if flt is None:
        return []
    query = np.stack([_rgb(base64.b64decode(image)) for image in images])
    ctx = frames.ctx

    def scan(run_id, step):
        with ctx.db.session() as db:
            statement = select(KeyframeRow).where(KeyframeRow.run_id == run_id).order_by(KeyframeRow.frame_no)
            if flt.track_ids is not None:
                statement = statement.where(KeyframeRow.id.in_(flt.track_ids))
            best = []
            for i, row in enumerate(db.scalars(statement.execution_options(yield_per=256))):
                if i % step:
                    continue
                rgb = _rgb(ctx.store.read_bytes(row.thumbnail_key))
                errors = np.mean((query - rgb) ** 2, axis=1)
                item = (-float(errors.min()), row.id, int(errors.argmin()))
                if len(best) < 5:
                    heapq.heappush(best, item)
                elif item[0] > best[0][0]:
                    heapq.heapreplace(best, item)
            return sorted([(-mse, key, qi) for mse, key, qi in best])

    coarse = [(hits[0][0], rid) for rid in flt.run_ids if (hits := scan(rid, 4))]
    refined = sorted((scan(rid, 1) for _, rid in sorted(coarse)[:15]), key=lambda hits: hits[0][0] if hits else float("inf"))
    result = []
    for group in refined:
        for error, key, index in group:
            with ctx.db.session() as db:
                frame = db.get(KeyframeRow, key)
                if not frame:
                    continue
                run = db.get(RunRow, frame.run_id)
                source = db.get(SourceRow, run.source_id)
                result.append({"id": key, "entity": frames.entity(frame, run, source),
                               "score": -error, "distance": error, "pixel_mse": error, "query_frame": index})
    return result[:limit]
