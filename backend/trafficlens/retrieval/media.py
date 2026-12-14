"""Bounded query decoding and PTS sampling. No client-supplied filenames or URLs."""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import av
from PIL import Image, ImageOps

from ..core.errors import DomainError
from ..infra.storage import ObjectStore

MAX_IMAGE_BYTES = 10 * 1024**2
MAX_CLIP_BYTES = 50 * 1024**2
MAX_PIXELS = 32_000_000
MAX_SECONDS = 30
MAX_FRAMES = 6


class ObjectReader(io.RawIOBase):
    """Seekable reader for PyAV over the local or S3 range API."""

    def __init__(self, store: ObjectStore, key: str):
        self.store, self.key = store, key
        self.size = store.size(key)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = (0, self.pos, self.size)[whence] + offset
        if position < 0:
            raise OSError("Invalid video offset")
        self.pos = position
        return position

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        if end <= self.pos:
            return 0
        start = self.pos
        for chunk in self.store.iter_range(self.key, start, end - 1):
            buf[self.pos - start:self.pos - start + len(chunk)] = chunk
            self.pos += len(chunk)
        return self.pos - start


def open_source(store: ObjectStore, key: str):
    return io.BufferedReader(ObjectReader(store, key), buffer_size=1024**2)


def jpeg(image: Image.Image, size: int = 1024) -> bytes:
    image.thumbnail((size, size))
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@dataclass(frozen=True)
class Sample:
    number: int
    pts: int
    offset_ms: int
    next_ms: int
    data: bytes


def samples(file, interval_ms: int, until_ms: int, skip: int = 0):
    """full_video_worker selection in media time, resetting at each 60s chunk.

    Keep the decoder ordinal distinct from the contiguous Kafka sequence.
    Only on resume, decode to the first unacknowledged selection to recover
    the exact ordinal even on variable frame-rate inputs.
    """
    with av.open(file, format="mp4", options={"protocol_whitelist": "file,pipe"}) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        origin = stream.start_time
        target = 0
        previous = None
        for number, frame in enumerate(video.decode(stream)):
            if frame.pts is None or (previous is not None and frame.pts <= previous):
                raise ValueError("Missing or ambiguous presentation timestamp")
            previous = frame.pts
            if origin is None:
                origin = frame.pts
            ms = (frame.pts - origin) * stream.time_base * 1000
            if ms >= until_ms:
                break
            if ms < target:
                continue
            target = min(ms + interval_ms, (ms // 60000 + 1) * 60000)
            if skip:
                skip -= 1
                continue
            height = max(2, round(frame.height * 160 / frame.width) * 2)
            image = frame.reformat(width=320, height=height, format="rgb24").to_image()
            data = io.BytesIO()
            image.save(data, "WEBP", quality=80)
            yield Sample(number, frame.pts, int(ms), int(target), data.getvalue())
        if skip:
            raise ValueError("Source shorter than saved producer cursor")


def prepare_media(data: bytes, kind: str) -> tuple[list[str], float | None]:
    if kind not in ("image", "video") or not 0 < len(data) <= (MAX_IMAGE_BYTES if kind == "image" else MAX_CLIP_BYTES):
        raise DomainError("Chọn ảnh tối đa 10 MB hoặc video tối đa 50 MB.")
    try:
        if kind == "image":
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise DomainError("Độ phân giải ảnh quá lớn.")
                return [encoded(jpeg(ImageOps.exif_transpose(image)))], None
        # Only MP4 and WebM containers are accepted. No playlists or network protocols.
        fmt = "webm" if data.startswith(b"\x1aE\xdf\xa3") else "mp4"
        with av.open(io.BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"}) as clip:
            stream = clip.streams.video[0]
            stream.thread_count = 1
            duration = (clip.duration or 0) / av.time_base
            if not 0 < duration <= MAX_SECONDS + 0.1:
                raise DomainError("Chọn đoạn video dài tối đa 30 giây có thông tin thời lượng.")
            if not 0 < stream.width * stream.height <= MAX_PIXELS:
                raise DomainError("Độ phân giải video quá lớn.")
            frames = []
            graph = av.filter.Graph()
            source = graph.add_buffer(template=stream)
            rate = graph.add("fps", str(MAX_FRAMES / duration))
            sink = graph.add("buffersink")
            source.link_to(rate)
            rate.link_to(sink)
            graph.configure()

            def drain():
                while len(frames) < MAX_FRAMES:
                    try:
                        out = graph.pull()
                    except (av.error.BlockingIOError, av.error.EOFError):
                        break
                    frames.append(encoded(jpeg(out.to_image())))

            origin = stream.start_time
            for number, frame in enumerate(clip.decode(stream)):
                if number >= 3600 or frame.width * frame.height > MAX_PIXELS:
                    raise DomainError("Video vượt giới hạn giải mã.")
                if frame.pts is None:
                    continue
                if origin is None:
                    origin = frame.pts
                seconds = float((frame.pts - origin) * stream.time_base)
                if seconds > MAX_SECONDS + 0.1:
                    raise DomainError("Chọn đoạn video dài tối đa 30 giây.")
                frame.pts -= origin
                graph.push(frame)
                drain()
                if len(frames) == MAX_FRAMES:
                    break
            if len(frames) < MAX_FRAMES:
                graph.push(None)
                drain()
            if not frames:
                raise ValueError("No usable clip frames")
            return frames, duration
    except (OSError, ValueError, IndexError, Image.DecompressionBombError, av.error.FFmpegError) as exc:
        raise DomainError("Không đọc được ảnh hoặc video. Dùng JPG, PNG, WebP, MP4 hoặc WebM.") from exc
