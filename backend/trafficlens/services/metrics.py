"""Rolling pipeline metrics for the Monitor page (ingest/process rate, latencies, liveness)."""

from __future__ import annotations

import threading
import math
import time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

BUCKET_SECONDS = 10
BUCKETS = 13


class PipelineMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ingest: dict[int, int] = {}
        self._process: dict[int, int] = {}
        self._batch_ack_latencies: deque[float] = deque(maxlen=200)
        self._search_ms: deque[int] = deque(maxlen=50)
        self.last_seen: dict[str, float] = {}
        self._seen: set[tuple] = set()
        self._seen_order: deque = deque()

    @staticmethod
    def _bucket(ts: float) -> int:
        return int(ts // BUCKET_SECONDS)

    def record_stage(self, stage: str, frames: int, at: float, latency: float | None, event_id=None,
                     *, latency_kind: str | None = None) -> None:
        with self._lock:
            if event_id is not None:
                if event_id in self._seen:
                    return
                self._seen.add(event_id)
                self._seen_order.append(event_id)
                if len(self._seen_order) > 10000:
                    self._seen.discard(self._seen_order.popleft())
            self.last_seen[stage] = time.time()
            bucket = self._bucket(at)
            if stage == "kafka" and frames:
                self._ingest[bucket] = self._ingest.get(bucket, 0) + frames
            if stage == "indexed" and frames:
                self._process[bucket] = self._process.get(bucket, 0) + frames
            if (stage == "indexed" and frames > 0 and latency_kind == "batch_frame_ack"
                    and latency is not None and math.isfinite(latency) and latency >= 0):
                self._batch_ack_latencies.append(latency)
            cutoff = self._bucket(time.time()) - BUCKETS * 3
            for store in (self._ingest, self._process):
                for key in [k for k in store if k < cutoff]:
                    del store[key]

    def record_search(self, millis: int) -> None:
        with self._lock:
            self._search_ms.append(millis)

    def touch(self, component: str) -> None:
        with self._lock:
            self.last_seen[component] = time.time()

    def series(self, tz: str) -> tuple[list[str], list[float], list[float]]:
        """Frames/second per 10-second bucket over the last ~2 minutes (oldest first)."""
        with self._lock:
            now = self._bucket(time.time())
            buckets = list(range(now - BUCKETS + 1, now + 1))
            zone = ZoneInfo(tz)
            labels = [
                datetime.fromtimestamp(b * BUCKET_SECONDS, zone).strftime("%H:%M:%S") for b in buckets
            ]
            ingest = [round(self._ingest.get(b, 0) / BUCKET_SECONDS, 2) for b in buckets]
            process = [round(self._process.get(b, 0) / BUCKET_SECONDS, 2) for b in buckets]
            return labels, ingest, process

    def batch_frame_ack_latency(self) -> tuple[float | None, int]:
        """Unweighted mean of at most 200 image-batch ack samples, not frames/tracks."""
        with self._lock:
            samples = self._batch_ack_latencies
            return (round(sum(samples) / len(samples), 2) if samples else None, len(samples))

    def search_latency(self) -> int | None:
        with self._lock:
            return int(sum(self._search_ms) / len(self._search_ms)) if self._search_ms else None

    def age(self, component: str) -> float | None:
        with self._lock:
            seen = self.last_seen.get(component)
            return None if seen is None else time.time() - seen
