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


def playback_boxes(ctx, session, track, samples, *, revision=None, join=None):
    if not samples:
        return []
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
            if isinstance(ctx.store, LocalObjectStore):
                path = ctx.store._path(source.object_key)
            else:
                videos = ctx.__dict__.setdefault("_continuity_video_cache",
                    VideoCache(ctx.store, ctx.settings.cache_dir / "continuity"))
                path = videos.path(source.object_key)
            capture = cv2.VideoCapture(str(path))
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
