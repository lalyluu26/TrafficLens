"""Virtual camera emitting verified, paced keyframes to Kafka."""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from ..retrieval.media import samples

from ..core.config import Settings
from ..core.performance import enabled, emit, identity, measure
from ..core.util import iso, parse_iso, utcnow
from ..infra.bus import EventBus
from ..infra.storage import ObjectStore
from ..pipeline.messages import ControlMessage, EventMessage, FrameMessage, ProgressMessage

logger = logging.getLogger(__name__)


class VideoCache:
    """Local copy of original videos (PyAV needs a seekable file)."""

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
                self._acks[msg.frame_no] = msg.model_copy(update={"webp_b64": ""})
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

    def _wait_for_capacity(self, sequence: int) -> bool:
        # A file-backed virtual camera can slow down without dropping PTS samples.
        # No SQL session or producer lock is held while waiting for the AI sink.
        if self.control.mode != "streaming" or self.checkpoint is None:
            return not self.stop_event.is_set()
        limit = self.settings.retrieval_max_inflight
        blocked = None
        while not self.stop_event.is_set():
            if self.checkpoint.has_capacity(sequence, limit):
                if blocked is not None:
                    logger.info("resumed run=%s sequence=%d backpressure_s=%.3f",
                                self.control.run_id, sequence, time.monotonic() - blocked)
                return True
            if blocked is None:
                blocked = time.monotonic()
                logger.info("waiting for index run=%s sequence=%d inflight_limit=%d",
                            self.control.run_id, sequence, limit)
            self.stop_event.wait(2)
        return False

    def _play(self, path: Path) -> None:
        c = self.control
        base = parse_iso(c.event_base)
        interval = self.settings.retrieval_interval_ms
        speed = 1.0 if c.mode == "streaming" else self.settings.offline_speed
        sequence = self._next_ack
        start = None
        for frame in samples(str(path), interval, c.duration * 1000, skip=sequence):
            if self.stop_event.is_set():
                return
            if start is None:
                start = time.monotonic() - frame.offset_ms / 1000 / (speed or 1)
            if speed and self.stop_event.wait(max(0, start + frame.offset_ms / 1000 / speed - time.monotonic())):
                return
            if not self._wait_for_capacity(sequence):
                return
            if c.mode == "streaming":
                # Shift the playout clock after stalls instead of flushing a catch-up burst.
                start = max(start, time.monotonic() - frame.offset_ms / 1000)
            self._progress("camera", frame.offset_ms // 1000, 1, total_frames=sequence + 1)
            self._frame(FrameMessage(
                run_id=c.run_id, camera_id=c.camera_id, source_id=c.source_id, mode=c.mode,
                frame_no=sequence, source_frame_no=frame.number, pts=frame.pts,
                interval_ms=interval, offset_ms=frame.offset_ms, duration=c.duration,
                event_time=iso(base + timedelta(milliseconds=frame.offset_ms)),
                produced_at=time.time(), webp_b64=base64.b64encode(frame.data).decode("ascii"),
            ))
            sequence += 1
        if not self.stop_event.is_set():
            if not sequence:
                raise ValueError("Video contains no presentation timestamps")
            self._finish(sequence, base)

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
