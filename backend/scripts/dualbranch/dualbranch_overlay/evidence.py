"""Evidence of a pair: the moment the reranker chose, cut out of the original video with both boxes drawn.

Red is the object that was searched, blue its neighbour. When no frame shows both (Δt > 60 ms), two frames stand side by
side, each with the object that was detected in it. Without a readable video the two stored thumbnails are used.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from trafficlens.core.errors import NotFoundError
from trafficlens.db.models import SourceRow, TrackRow
from trafficlens.infra.storage import LocalObjectStore
from trafficlens.simulator.player import VideoCache

from .pairing import SAME_FRAME_MS
from .store import TrackBoxesRow, unpack_boxes

logger = logging.getLogger(__name__)

SUBJECT, ANCHOR = (48, 48, 230), (230, 130, 30)  # BGR
WIDTH, HEIGHT = 640, 360  # the UI crops thumbnails to 16:9
MARGIN = 0.3  # around the two boxes, as a share of the longer side of the region
MIN_VIEW = 160  # px of the video: tiny objects keep some of the street around them
SEEK_BACK_MS, MAX_GRABS = 200, 400
CACHED = 256  # images of about 50 KB


def frame_at(capture: cv2.VideoCapture, ms: int) -> np.ndarray | None:
    """The frame that the Virtual Camera stamped with ``ms``: the first one whose position is not before it."""
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0, ms - SEEK_BACK_MS))
    for _ in range(MAX_GRABS):
        if not capture.grab():
            return None
        if int(capture.get(cv2.CAP_PROP_POS_MSEC)) >= ms:
            ok, image = capture.retrieve()
            return image if ok else None
    return None


def region(boxes: Sequence[Sequence[float]], width: int, height: int, aspect: float) -> tuple[int, int, int, int]:
    """x1 y1 x2 y2 of the smallest region with this aspect ratio around the boxes; only a region larger than the image
    reaches beyond its border."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    (x1, y1), (x2, y2) = b[:, :2].min(axis=0), b[:, 2:].max(axis=0)
    margin = MARGIN * max(x2 - x1, y2 - y1)
    w, h = max(x2 - x1 + 2 * margin, MIN_VIEW), max(y2 - y1 + 2 * margin, MIN_VIEW / aspect)
    w, h = max(w, h * aspect), max(h, w / aspect)
    left, top = (x1 + x2 - w) / 2, (y1 + y2 - h) / 2
    left = (width - w) / 2 if w >= width else min(max(left, 0.0), width - w)
    top = (height - h) / 2 if h >= height else min(max(top, 0.0), height - h)
    return round(left), round(top), round(left + w), round(top + h)


def draw(image: np.ndarray, view: tuple[int, int, int, int], size: tuple[int, int],
         marks: Sequence[tuple[Sequence[float], tuple[int, int, int]]]) -> np.ndarray:
    """The region of the image at the given size; what lies outside the image is black."""
    (x1, y1, x2, y2), (h, w) = view, image.shape[:2]
    canvas = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    a, b, c, d = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    canvas[b - y1 : d - y1, a - x1 : c - x1] = image[b:d, a:c]
    out = cv2.resize(canvas, size, interpolation=cv2.INTER_AREA if canvas.shape[1] > size[0] else cv2.INTER_LINEAR)
    sx, sy = size[0] / (x2 - x1), size[1] / (y2 - y1)
    for box, colour in marks:
        p, q = (round((box[0] - x1) * sx), round((box[1] - y1) * sy)), (round((box[2] - x1) * sx), round((box[3] - y1) * sy))
        cv2.rectangle(out, p, q, (255, 255, 255), 4)
        cv2.rectangle(out, p, q, colour, 2)
    return out


def _caption(image: np.ndarray, text: str) -> np.ndarray:
    for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(image, text, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, thickness, cv2.LINE_AA)
    return image


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.concatenate([left, np.full((HEIGHT, 4, 3), 255, dtype=np.uint8), right], axis=1)


class Evidence:
    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._videos = VideoCache(ctx.store, Path(ctx.settings.cache_dir))
        self._decoders = threading.BoundedSemaphore(2)  # a result page asks for a dozen images at once
        self._images: OrderedDict[tuple[str, str, int, int], bytes] = OrderedDict()

    def image(self, subject_id: str, anchor_id: str, t: int, u: int) -> bytes:
        """JPEG of the pair. ``t`` and ``u`` choose among the stored observations of the two tracks, not any frame."""
        with self.ctx.db.session() as session:
            tracks = [session.get(TrackRow, i) for i in (subject_id, anchor_id)]
            if None in tracks or tracks[0].run_id != tracks[1].run_id:
                raise NotFoundError("Không tìm thấy cặp đối tượng.")
            source = session.get(SourceRow, tracks[0].source_id)
            video = source.object_key if source else None
            rows = [session.get(TrackBoxesRow, track.id) for track in tracks]
            thumbnails = [track.thumbnail_key for track in tracks]
        key = (subject_id, anchor_id, t, u)
        if key in self._images:
            return self._images[key]
        picture = self._from_video(video, rows, (t, u)) if video and None not in rows else None
        if picture is None:
            picture = self._from_thumbnails(thumbnails)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise NotFoundError("Không dựng được ảnh minh chứng.")
        self._images[key] = data.tobytes()
        while len(self._images) > CACHED:
            self._images.popitem(last=False)
        return data.tobytes()

    def _path(self, key: str) -> Path:
        store = self.ctx.store
        return store._path(key) if isinstance(store, LocalObjectStore) else self._videos.path(key)

    def _from_video(self, key: str, rows: Sequence[Any], times: tuple[int, int]) -> np.ndarray | None:
        found = []
        for row, wanted in zip(rows, times, strict=True):
            ms, boxes = unpack_boxes(row.boxes, 1, 1)
            k = int(np.argmin(np.abs(ms - wanted)))
            found.append((int(ms[k]), boxes[k]))
        (t, subject), (u, anchor) = found
        with self._decoders:
            capture = cv2.VideoCapture()
            try:
                capture.open(str(self._path(key)))
                first = frame_at(capture, t) if capture.isOpened() else None
                second = first if abs(t - u) <= SAME_FRAME_MS or first is None else frame_at(capture, u)
            except Exception:  # noqa: BLE001 - deleted video, unreachable object store: the thumbnails remain
                logger.exception("Evidence: cannot read %s", key)
                return None
            finally:
                capture.release()
        if first is None or second is None:
            logger.warning("Evidence: no frame at %s / %s ms in %s", t, u, key)
            return None
        h, w = first.shape[:2]
        subject, anchor = subject * [w, h, w, h], anchor * [w, h, w, h]
        if second is first:
            return draw(first, region([subject, anchor], w, h, WIDTH / HEIGHT), (WIDTH, HEIGHT), [(anchor, ANCHOR), (subject, SUBJECT)])
        half = (WIDTH // 2 - 2, HEIGHT)
        view = region([subject, anchor], w, h, half[0] / half[1])  # the same place twice
        return side_by_side(_caption(draw(first, view, half, [(subject, SUBJECT)]), f"{t / 1000:.1f} s"),
                            _caption(draw(second, view, half, [(anchor, ANCHOR)]), f"{u / 1000:.1f} s"))

    def _from_thumbnails(self, keys: Sequence[str | None]) -> np.ndarray:
        half, panels = (WIDTH // 2 - 2, HEIGHT), []
        for key, colour in zip(keys, (SUBJECT, ANCHOR), strict=True):
            data = self.ctx.store.read_bytes(key) if key else b""
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            if image is None:
                raise NotFoundError("Không tìm thấy ảnh minh chứng.")
            h, w = image.shape[:2]
            whole = max(w, h * half[0] / half[1])
            tall = whole * half[1] / half[0]
            view = (round((w - whole) / 2), round((h - tall) / 2), round((w + whole) / 2), round((h + tall) / 2))
            panels.append(draw(image, view, half, [((0, 0, w, h), colour)]))
        return side_by_side(*panels)
