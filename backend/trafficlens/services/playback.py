"""Shared, bounded video decoding for the core and dualbranch playback endpoints."""
from __future__ import annotations

import logging
from collections import OrderedDict
from threading import BoundedSemaphore, RLock

import cv2

from ..db.models import SourceRow
from ..infra.storage import LocalObjectStore
from ..simulator.player import VideoCache
from .visual_tracking import extend_boxes

logger = logging.getLogger(__name__)
_decoders = BoundedSemaphore(2)


def parked_views(track):
    """Avoid anchoring optical flow on a late occluder of a stationary bike."""
    if getattr(track, "vehicle_type", None) != "motorcycle":
        return []
    views = (getattr(track, "color_evidence", None) or {}).get("views") or []
    if len(views) < 4:
        return []
    views = sorted((v for v in views if isinstance(v.get("offsetMs"), int)
                    and len(v.get("box") or []) == 4), key=lambda v: v["offsetMs"])
    if len(views) < 4 or track.best_offset_ms - views[-1]["offsetMs"] < 1000:
        return []
    span = track.last_offset_ms - track.first_offset_ms
    if span < 3000 or views[-1]["offsetMs"] - views[0]["offsetMs"] < .6 * span:
        return []
    x, y, r, b = views[0]["box"]
    tolerance = [(r-x)*.15, (b-y)*.15] * 2
    for view in views[1:]:
        if any(abs(a-c) > t for a, c, t in zip(views[0]["box"], view["box"], tolerance)):
            return []
    return views


def _source_path(ctx, source):
    if isinstance(ctx.store, LocalObjectStore):
        return ctx.store._path(source.object_key)
    videos = ctx.__dict__.setdefault("_continuity_video_cache",
        VideoCache(ctx.store, ctx.settings.cache_dir / "continuity"))
    return videos.path(source.object_key)


def parked_thumbnail(ctx, source, view):
    with _decoders:
        capture = None
        try:
            capture = cv2.VideoCapture(str(_source_path(ctx, source)))
            if not capture.set(cv2.CAP_PROP_POS_MSEC, view["offsetMs"]):
                return None
            ok, frame = capture.read()
            if ok:
                x, y, r, b = map(int, view["box"])
                pad = max(2, round(.08 * (r-x)))
                crop = frame[max(0,y-pad):b+pad, max(0,x-pad):r+pad]
                if crop.size:
                    ok, encoded = cv2.imencode(".jpg", crop)
                    if ok:
                        return encoded.tobytes()
        except (OSError, cv2.error):
            logger.warning("Could not decode parked bike thumbnail", exc_info=True)
        finally:
            if capture is not None:
                capture.release()
    return None


def playback_boxes(ctx, session, track, samples, *, revision=None, join=None):
    if not samples:
        return []
    stable = parked_views(track)
    if stable:
        return [s for s in samples if stable[0]["offsetMs"] <= s[0] <= stable[-1]["offsetMs"]]
    source = session.get(SourceRow, track.source_id)
    if source is None:
        return samples
    cache = ctx.__dict__.setdefault("_continued_box_cache", OrderedDict())
    lock = ctx.__dict__.setdefault("_continued_box_cache_lock", RLock())
    if revision is None:
        revision = hash(tuple(map(tuple, samples)))
    key = (track.id, source.object_key, track.best_offset_ms, track.vehicle_type, revision)

    def cached():
        with lock:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
                return [list(sample) for sample in value]
        return None

    ready = cached()
    if ready is not None:
        return ready
    with _decoders:
        ready = cached()
        if ready is not None:
            return ready
        capture = None
        try:
            capture = cv2.VideoCapture(str(_source_path(ctx, source)))
            if not capture.isOpened():
                return samples
            observations = join(capture) if join else samples
            result = extend_boxes(capture, observations, anchor_ms=track.best_offset_ms,
                                  two_wheeler=track.vehicle_type in ("motorcycle", "bicycle"))
            with lock:
                cache[key] = [list(sample) for sample in result]
                cache.move_to_end(key)
                while len(cache) > 64:
                    cache.popitem(last=False)
            return result
        except (OSError, cv2.error):
            logger.warning("Could not read continuation frames for %s", track.id, exc_info=True)
            return samples
        finally:
            if capture is not None:
                capture.release()
