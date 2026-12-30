"""Optional, metadata-only performance events. No dependency on a model or storage adapter."""
from __future__ import annotations

import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
from importlib import metadata
import math
import os
from pathlib import Path
import platform
import queue
import re
import socket
import sys
import subprocess
import threading
import time
from uuid import uuid4

_context: ContextVar[dict] = ContextVar("performance_context", default={})
_recorder = None
_lock = threading.Lock()
_FIELDS = {
    "run_id", "camera_id", "source_id", "frame_no", "batch_id", "mode", "request_id",
    "component", "operation", "implementation", "duration_ms", "input_count", "output_count",
    "status", "attempt", "success_frames", "failed_frames", "unresolved_frames", "unit",
    "partition", "offset", "frame_nos", "sample_fps", "mean_processing_ms_per_frame",
    "clock", "boundary", "aggregation_scope", "track_id", "parent_operation",
}


def _option(name, default):
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        from .config import get_settings
        return getattr(get_settings(), name.removeprefix("TL_").lower(), default)
    except Exception:
        return default


def enabled() -> bool:
    return str(_option("TL_PERF_ENABLED", False)).lower() in {"1", "true", "yes"}


def current_context() -> dict:
    return dict(_context.get())


def identity(value) -> dict:
    """Copy only identifiers, never arbitrary request bodies, images, vectors or error text."""
    aliases = {"run_id": "runId", "camera_id": "cameraId", "source_id": "sourceId",
               "frame_no": "frameNo", "batch_id": "batchId", "mode": "mode"}
    if isinstance(value, (list, tuple)):
        if not value:
            return {}
        items = [identity(v) for v in value]
        # Mixed batches must not be attributed to their first run/camera/frame.
        return {k: v for k, v in items[0].items() if all(x.get(k) == v for x in items)}
    if isinstance(value, dict):
        return {k: value.get(k, value.get(alias)) for k, alias in aliases.items()
                if value.get(k, value.get(alias)) is not None}
    return {k: getattr(value, k) for k in aliases if getattr(value, k, None) is not None}


@contextmanager
def context(**fields):
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def _safe(fields):
    out = {}
    for key, value in fields.items():
        if key not in _FIELDS or value is None:
            continue
        if isinstance(value, (str, bool, int)):
            out[key] = value[:256] if isinstance(value, str) else value
        elif isinstance(value, float) and math.isfinite(value):
            out[key] = value
        elif key == "frame_nos" and isinstance(value, list) and all(isinstance(v, int) for v in value):
            out[key] = value
    return out


class Recorder:
    """Bounded nonblocking queue, one writer/file per process; flush at least every second.

    I/O and malformed configuration errors are contained here. dropped/errors are exposed in
    writer-health files and stderr, so an incomplete experiment cannot silently look complete.
    """
    def __init__(self, root: Path, experiment_id: str, service: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", experiment_id):
            raise ValueError("invalid experiment ID")
        self.directory = root / experiment_id
        manifest = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        if manifest.get("experiment_id") != experiment_id:
            raise ValueError("experiment manifest mismatch")
        self.experiment_id = experiment_id
        self.service = re.sub(r"[^A-Za-z0-9_-]", "_", service)[:80]
        self.instance = f"{self.service}-{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"
        self.path = self.directory / f"{self.instance}.jsonl"
        self.queue = queue.Queue(maxsize=8192)
        self.dropped = self.errors = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._write, name="performance-writer", daemon=True)
        self.thread.start()

    def emit(self, fields):
        try:
            record = {**_safe(fields), "timestamp": datetime.now(timezone.utc).isoformat(),
                      "event_id": uuid4().hex, "experiment_id": self.experiment_id,
                      "service": self.service, "instance": self.instance}
            self.queue.put_nowait(record)
        except Exception:
            self.dropped += 1

    def _runtime(self):
        # Explicit allowlist: never serialize Settings wholesale (contains credentials).
        from .config import get_settings
        s = get_settings()
        keys = ["sample_fps", "ai_batch_size", "spark_max_offsets_per_trigger",
                "spark_trigger_seconds", "offline_speed", "device", "detector_weights",
                "detector_confidence", "embedding_backend", "reid_model", "reid_weights",
                "reid_min_similarity", "link_same_type_only", "link_same_color_only",
                "link_color_min_confidence", "tracker_backend",
                "image_embed_model", "foreground_color", "color_min_conf",
                "max_shot_embeddings", "shot_min_quality_ratio", "shot_min_gap_ms",
                "text_embed_model", "enable_ocr",
                "track_timeout_seconds", "track_min_frames", "frame_max_width", "frame_jpeg_quality",
                "vector_dim", "bus_backend", "storage_backend", "dataset_config", "llm_model", "llm_local"]
        versions = {}
        for package in ["ultralytics", "trackers", "sentence-transformers", "paddleocr", "qdrant-client", "pymilvus", "torch"]:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
        gpu = None
        if s.device != "cpu":
            try:
                probe = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                if probe.returncode == 0:
                    gpu = probe.stdout.strip().splitlines()
            except (OSError, subprocess.SubprocessError):
                pass
        return {"service": self.service, "instance": self.instance,
                "observed_at": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "platform": platform.platform(),
                "cpu": platform.processor() or None, "logical_cpu_count": os.cpu_count(),
                "gpu_hardware": gpu, "gpu_note": "best effort nvidia-smi when device != cpu; null means unobserved",
                "package_versions": versions,
                "settings": {k: str(getattr(s, k)) if isinstance(getattr(s, k), Path) else getattr(s, k) for k in keys},
                "algorithm_note": "Actual implementation classes are recorded on measured events and merged by summarize."}

    def _write(self):
        try:
            try:
                runtime = self._runtime()
                (self.directory / f"{self.instance}.runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
            except Exception:
                self.errors += 1
                print("TrafficLens performance runtime snapshot unavailable", file=sys.stderr)
            with self.path.open("x", encoding="utf-8", buffering=65536) as stream:
                last_flush = time.perf_counter()
                while not self.stop.is_set() or not self.queue.empty():
                    try:
                        record = self.queue.get(timeout=.25)
                    except queue.Empty:
                        record = None
                    if record is not None:
                        try:
                            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        finally:
                            self.queue.task_done()
                    if time.perf_counter() - last_flush >= 1:
                        stream.flush()
                        self._health(final=False)
                        last_flush = time.perf_counter()
        except Exception:
            self.errors += 1
            print("TrafficLens performance writer failed; business processing continues", file=sys.stderr)
        finally:
            self._health(final=True)

    def _health(self, *, final):
        try:
            path = self.directory / f"{self.instance}.health.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"instance": self.instance, "final": final,
                "at": datetime.now(timezone.utc).isoformat(), "dropped": self.dropped,
                "errors": self.errors, "pending": self.queue.qsize()}), encoding="utf-8")
            temporary.replace(path)
        except Exception:
            pass

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)


def recorder():
    global _recorder
    if not enabled():
        return None
    with _lock:
        if _recorder is None:
            try:
                _recorder = Recorder(Path(_option("TL_PERF_DIR", "performance_logs")),
                                     _option("TL_EXPERIMENT_ID", ""), _option("TL_PERF_SERVICE", "local"))
                atexit.register(_recorder.close)
            except Exception:
                _recorder = False
                print("TrafficLens performance logging unavailable; check experiment configuration", file=sys.stderr)
        return _recorder or None


def emit(**fields):
    try:
        target = recorder()
        if target:
            target.emit({**_context.get(), **fields})
    except Exception:
        pass


@contextmanager
def measure(component, operation, **fields):
    if not enabled():
        # Callers may mutate the yielded fields (e.g. input_count += 1); keep the same shape, emit nothing.
        yield {"component": component, "operation": operation, "status": "ok", **fields}
        return
    start = time.perf_counter()
    values = {"component": component, "operation": operation, "status": "ok", **fields}
    parent = _context.get().get("operation")
    if parent:
        values["parent_operation"] = parent
    with context(component=component, operation=operation, **{k: v for k, v in fields.items() if k not in {"component", "operation"}}):
        try:
            yield values
        except BaseException:
            values["status"] = "error"
            raise
        finally:
            duration = (time.perf_counter() - start) * 1000
            if component == "ai" and operation == "batch" and values.get("input_count", 0) > 0:
                values["mean_processing_ms_per_frame"] = duration / values["input_count"]
            emit(**values, duration_ms=duration, clock="perf_counter")


def timed(component, operation, *, count_arg=None, identify_arg=None, implementation=None):
    """Small sync decorator for existing adapter boundaries; argument positions include self."""
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            fields = {}
            # Metadata extraction must never prevent a business call.
            try:
                if identify_arg is not None and len(args) > identify_arg:
                    fields.update(identity(args[identify_arg]))
                if count_arg is not None and len(args) > count_arg:
                    fields["input_count"] = len(args[count_arg])
                    fields["unit"] = {"ai": "frames", "pipeline": "frames", "text_embedding": "texts"}.get(component, "requests")
                    if fields["input_count"] > 1:
                        fields.pop("frame_no", None)
                fields["implementation"] = (implementation(args[0]) if callable(implementation) else implementation) or type(args[0]).__name__
                if component in {"tracking", "search", "vector_database", "storage"}:
                    fields.setdefault("input_count", 1)
                    fields.setdefault("unit", "frames" if component == "tracking" else
                                      "tracks" if component == "storage" or operation in {"index", "read_vector", "update_payload"}
                                      else "requests")
                if component == "database" and hasattr(args[0], "db"):
                    fields["implementation"] = args[0].db.engine.dialect.name
                if component == "search":
                    fields["request_id"] = uuid4().hex
            except Exception:
                pass
            with measure(component, operation, **fields):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


def wall_latency(produced_at, acknowledged_at, *, operation, **fields):
    """Cross-process wall-clock interval, not a perf_counter duration or pure broker wait."""
    if not enabled():
        return
    try:
        seconds = acknowledged_at - produced_at
        if not math.isfinite(seconds) or seconds < 0:
            emit(component="pipeline", operation=operation, status="invalid_clock", **fields)
            return
        emit(component="pipeline", operation=operation, duration_ms=seconds * 1000,
             status="ok", clock="wall", **fields)
    except Exception:
        pass
