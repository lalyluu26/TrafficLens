"""Video upload into the source library ("Kho nguồn"): validation, probing and object storage."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
import av
import math

from ..core.errors import DomainError
from ..core.logging import log_buffer
from ..core.util import as_utc, uid, utcnow
from ..db.models import SourceRow
from ..domain.rules import MSG
from ..repositories.catalog import SourceRepository
from .context import AppContext

logger = logging.getLogger(__name__)

BROWSER_FOURCC = {"avc1", "h264", "x264", "mp4v"}


@dataclass
class IncomingFile:
    filename: str
    stream: BinaryIO
    content_type: str = "video/mp4"


@dataclass(frozen=True)
class VideoProbe:
    duration: int
    fps: float
    width: int
    height: int
    fourcc: str


def probe_video(path: Path) -> VideoProbe:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise DomainError(MSG["upload_unreadable"])
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        code = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()
        ok, _ = capture.read()
        if not ok or fps <= 0 or frames <= 0 or width <= 0:
            raise DomainError(MSG["upload_unreadable"])
        with av.open(str(path), format="mp4") as media:
            stream = media.streams.video[0]
            seconds = (stream.duration * stream.time_base if stream.duration else
                       media.duration / av.time_base if media.duration else frames / fps)
            duration = max(1, math.ceil(seconds))
        return VideoProbe(duration=duration, fps=float(fps), width=width, height=height, fourcc=fourcc)
    finally:
        capture.release()


class VideoService:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx

    def upload(self, files: list[IncomingFile], *, source_ids: list[str] | None = None) -> list[str]:
        if not files:
            raise DomainError(MSG["upload_empty"])
        for f in files:
            if not f.filename.lower().endswith(".mp4"):
                raise DomainError(MSG["upload_mp4"])
        limit = self.ctx.settings.max_upload_mb * 1024 * 1024
        stored: list[str] = []
        rows: list[SourceRow] = []
        with tempfile.TemporaryDirectory(prefix="tl-upload-") as tmp:
            try:
                for index, incoming in enumerate(files):
                    path = Path(tmp) / f"{index}.mp4"
                    size = _save(incoming.stream, path, limit)
                    probe = probe_video(path)
                    if probe.fourcc and probe.fourcc not in BROWSER_FOURCC:
                        log_buffer.add(
                            "Video Ingestion",
                            "error",
                            f"{incoming.filename}: codec {probe.fourcc} có thể không phát được trên trình duyệt (nên dùng H.264).",
                        )
                    source_id = source_ids[index] if source_ids else uid("src")
                    key = f"videos/{source_id}.mp4"
                    self.ctx.store.put_file(key, path, "video/mp4")
                    stored.append(key)
                    spec = self.ctx.topology.video(incoming.filename)
                    rows.append(
                        SourceRow(
                            id=source_id,
                            name=Path(incoming.filename).name,
                            duration=probe.duration,
                            size=size,
                            scene=0,
                            tags=list(spec.tags) if spec else [],
                            created_at=utcnow(),
                            object_key=key,
                            content_type="video/mp4",
                            recorded_at=as_utc(spec.recorded_at) if spec and spec.recorded_at else None,
                            video_fps=probe.fps,
                            width=probe.width,
                            height=probe.height,
                        )
                    )
                with self.ctx.lock, self.ctx.db.session() as session:
                    repo = SourceRepository(session)
                    seq = repo.next_seq()
                    for offset, row in enumerate(rows):
                        row.seq = seq + offset
                        row.scene = (seq + offset) % 3
                        repo.add(row)
            except Exception:
                # All-or-nothing, like the prototype: no half-imported batch.
                for key in stored:
                    try:
                        self.ctx.store.delete(key)
                    except Exception:
                        logger.exception("Rollback of %s failed", key)
                raise
        for row in rows:
            log_buffer.add("Video Ingestion", "info", f"Đã nhận {row.name} ({row.duration} giây).")
        return [row.id for row in rows]


def _save(stream: BinaryIO, path: Path, limit: int) -> int:
    size = 0
    with path.open("wb") as out:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise DomainError(f"Video vượt quá giới hạn {limit // (1024 * 1024)} MB.")
            out.write(chunk)
    return size

