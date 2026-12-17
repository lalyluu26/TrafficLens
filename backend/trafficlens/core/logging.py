"""Logging setup plus an in-memory ring buffer that feeds the Monitor page."""

from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class LogEntry:
    time: datetime
    component: str
    level: str  # "info" | "error" (matches the Monitor page filter)
    message: str


class LogBuffer:
    """Thread-safe bounded buffer of pipeline log lines shown on the Monitor page."""

    def __init__(self, capacity: int = 300) -> None:
        self._items: deque[LogEntry] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def add(self, component: str, level: str, message: str, when: datetime | None = None) -> None:
        entry = LogEntry(
            time=when or datetime.now(timezone.utc),
            component=component,
            level="error" if level.lower() in {"error", "critical", "warning"} else "info",
            message=message,
        )
        with self._lock:
            self._items.appendleft(entry)

    def snapshot(self, limit: int = 60) -> list[LogEntry]:
        with self._lock:
            return list(self._items)[:limit]


log_buffer = LogBuffer()


def configure_logging(level: str = "INFO") -> None:
    from .performance import recorder
    recorder()  # optional writer/config snapshot; failures are contained by the module
    root = logging.getLogger()
    if getattr(root, "_trafficlens_configured", False):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%Y-%m-%dT%H:%M:%S")
    )
    root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    root._trafficlens_configured = True  # type: ignore[attr-defined]
