"""Virtual camera: turns an uploaded MP4 into a live camera stream on Kafka.

* Streaming runs are paced at 1× real time from ``from_second`` (resume = continue at the same position).
* Offline runs are decoded as fast as allowed by ``offline_speed`` (batch import of historical footage).
* Frames are sampled at the camera's ``fps``, resized, JPEG-encoded and stamped with event time
  ``event_base + offset`` at the source, as required by the cross-camera time constraints.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import cv2

from ..core.config import Settings
from ..core.performance import context, enabled, emit, identity, measure
from ..core.util import iso, parse_iso, utcnow
from ..infra.bus import EventBus
from ..infra.storage import ObjectStore
from ..pipeline.messages import ControlMessage, EventMessage, FrameMessage, ProgressMessage

logger = logging.getLogger(__name__)


class VideoCache:
    """Local copy of original videos (OpenCV needs a seekable file)."""

    def __init__(self, store: ObjectStore, directory: Path) -> None:
        self.store = store
        self.directory = directory
        self._lock = threading.Lock()

    def path(self, key: str) -> Path:
        target = self.directory / key.replace("/", "_")
        with self._lock:
            if not target.exists():
                self.store.download(key, target)
        return target


class VirtualCameraPlayer(threading.Thread):
    def __init__(
        self,
        control: ControlMessage,
        settings: Settings,
        bus: EventBus,
        cache: VideoCache,
        on_exit: Callable[["VirtualCameraPlayer"], None],
        checkpoint=None,
    ) -> None:
        super().__init__(name=f"camera-{control.camera_id}-{control.run_id}", daemon=True)
        self.control = control
        self.settings = settings
        self.bus = bus
        self.cache = cache
        self.on_exit = on_exit
        self.checkpoint = checkpoint
        self.stop_event = threading.Event()
        self._delivery_lock = threading.RLock()
        self._next_ack = int(round(control.from_second * max(control.fps, 1)))
        self._acks: dict[int, FrameMessage] = {}
        self.error: str | None = None

    def stop(self) -> None:
        self.stop_event.set()

    # ------------------------------------------------------------------ publishing
    def _progress(self, stage: str, value: int, frames: int = 0, error: str | None = None,
                  *, total_frames: int | None = None, finished: bool = False) -> None:
        c = self.control
        msg = ProgressMessage(run_id=c.run_id, camera_id=c.camera_id, stage=stage, value=value, frames=frames, error=error)  # type: ignore[arg-type]
        msg.total_frames, msg.finished = total_frames, finished
        self.bus.publish(self.settings.topic_progress, c.camera_id, msg.model_dump())

    def _frame(self, msg: FrameMessage) -> None:
        started = time.perf_counter() if enabled() else None
        fields = identity(msg)
        delivery_id = self.checkpoint.prepare(msg) if self.checkpoint else None
        def delivered(ok: bool) -> None:
            if started is not None and not msg.final:
                emit(component="simulator", operation="kafka_delivery_ack", **fields,
                     duration_ms=(time.perf_counter() - started) * 1000, clock="perf_counter",
                     input_count=1, unit="frames", status="ok" if ok else "error")
            with self._delivery_lock:
                if not ok:
                    self.error = f"Kafka delivery failed: frame {msg.frame_no}"
                    self._progress("kafka", 0, error=f"Kafka delivery failed: frame {msg.frame_no}")
                    return
                if self.checkpoint:
                    self.checkpoint.acknowledge(delivery_id)
                if msg.frame_no < self._next_ack:
                    return
                self._acks[msg.frame_no] = msg.model_copy(update={"jpeg_b64": "", "source_jpeg_b64": None})
                last = None
                count = 0
                while self._next_ack in self._acks:
                    last = self._acks.pop(self._next_ack)
                    count += int(not last.final)
                    self._next_ack += 1
                if last is not None:
                    self._progress("kafka", last.duration if last.final else last.offset_ms // 1000,
                                   count, total_frames=last.frame_no if last.final else last.frame_no + 1,
                                   finished=last.final)

        with measure("simulator", "kafka_enqueue", **fields, input_count=0 if msg.final else 1, unit="frames"):
            self.bus.publish(self.settings.topic_frames, msg.run_id, msg.model_dump(), on_delivery=delivered)

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        c = self.control
        try:
            self._play(self.cache.path(c.object_key))
        except Exception as exc:
            self.error = str(exc)
            logger.exception("Virtual camera %s failed on run %s", c.camera_id, c.run_id)
            self._progress("camera", int(c.from_second), error=f"{c.camera_id}: không phát được video ({exc}).")
            self.bus.publish(
                self.settings.topic_events,
                "Camera Simulator",
                EventMessage(component="Camera Simulator", level="error", message=f"{c.camera_id}: {exc}").model_dump(),
            )
        finally:
            try:
                # A Pause acknowledgement must follow all outstanding broker callbacks.
                self.bus.flush(30)
            except Exception as exc:
                self.error = str(exc)
                self._progress("kafka", 0, error=str(exc))
            self.on_exit(self)

    def _play(self, path: Path) -> None:
        c = self.control
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError("OpenCV không mở được file video")
        try:
            base = parse_iso(c.event_base) if c.event_base else None
            step = 1.0 / max(c.fps, 1)
            next_sample = float(c.from_second)
            capture.set(cv2.CAP_PROP_POS_MSEC, c.from_second * 1000.0)
            speed = 1.0 if c.mode == "streaming" else self.settings.offline_speed
            wall_start = time.monotonic()
            frame_no = int(round(c.from_second / step))
            while not self.stop_event.is_set():
                if not capture.grab():
                    if capture.get(cv2.CAP_PROP_POS_FRAMES) + 1 < capture.get(cv2.CAP_PROP_FRAME_COUNT):
                        raise RuntimeError("Video decoder ended before the expected last frame")
                    break
                position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if position >= c.duration:
                    break
                if position + 1e-6 < next_sample:
                    continue
                if speed > 0:  # pacing: 1× for Streaming, ``offline_speed``× for Offline
                    due = wall_start + (position - c.from_second) / speed
                    if self.stop_event.wait(max(0.0, due - time.monotonic())):
                        break
                creation_start = time.perf_counter() if enabled() else None
                creation_wall = time.time() if creation_start is not None else None
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError("Video decoder failed to retrieve a sampled frame")
                second = int(position)
                with context(run_id=c.run_id, camera_id=c.camera_id, source_id=c.source_id,
                             mode=c.mode, frame_no=frame_no, sample_fps=c.fps):
                    encoded = self._encode(image, frame_no, position, base)
                    encoded.performance_created_at = creation_wall
                    if creation_start is not None:
                        emit(component="simulator", operation="frame_create", status="ok", input_count=1,
                             unit="frames", duration_ms=(time.perf_counter() - creation_start) * 1000,
                             clock="perf_counter", boundary="retrieve through JPEG; excludes grab/sampling/pacing")
                    self._progress("camera", second, 1, total_frames=frame_no + 1)
                    self._frame(encoded)
                frame_no += 1
                next_sample += step
            if not self.stop_event.is_set():
                self._finish(frame_no, base)
        finally:
            capture.release()

    def _encode(self, image, frame_no: int, position: float, base) -> FrameMessage:
        c = self.control
        from ..pipeline.images import attribute_source
        source_jpeg = attribute_source(image, self.settings)
        h, w = image.shape[:2]
        max_w = self.settings.frame_max_width
        if w > max_w:
            image = cv2.resize(image, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.settings.frame_jpeg_quality])
        if not ok:
            raise RuntimeError("Không mã hóa được khung hình JPEG")
        event_time = (base + timedelta(seconds=position)) if base else None
        return FrameMessage(
            run_id=c.run_id,
            camera_id=c.camera_id,
            source_id=c.source_id,
            mode=c.mode,
            frame_no=frame_no,
            offset_ms=int(position * 1000),
            event_time=iso(event_time) or iso_now(),
            produced_at=time.time(),
            width=w,
            height=h,
            jpeg_b64=base64.b64encode(buf.tobytes()).decode(),
            source_jpeg_b64=source_jpeg or None,
            duration=c.duration,
        )

    def _finish(self, frame_no: int, base) -> None:
        c = self.control
        self._progress("camera", c.duration, total_frames=frame_no, finished=True)
        end_time = (base + timedelta(seconds=c.duration)) if base else None
        self._frame(
            FrameMessage(
                run_id=c.run_id,
                camera_id=c.camera_id,
                source_id=c.source_id,
                mode=c.mode,
                frame_no=frame_no,
                offset_ms=c.duration * 1000,
                event_time=iso(end_time) or iso_now(),
                produced_at=time.time(),
                final=True,
                duration=c.duration,
            )
        )
        self.bus.flush(10)
        logger.info("Run %s on %s reached the end of the video", c.run_id, c.camera_id)


def iso_now() -> str:
    return iso(utcnow()) or ""
