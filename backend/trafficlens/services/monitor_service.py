"""Monitor page data: component liveness, throughput, latencies and pipeline logs."""

from __future__ import annotations

import logging
import threading
import httpx
from sqlalchemy import select, text
from ..db.models import PipelineOffsetRow, CleanupRow
from zoneinfo import ZoneInfo

from ..core.logging import log_buffer
from ..schemas.state import MonitorLog, MonitorNode, MonitorState
from .context import AppContext

logger = logging.getLogger(__name__)

HEARTBEAT_TIMEOUT = 15.0
ACTIVE_WINDOW = 15.0


class MonitorService:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        self.tz = ZoneInfo(ctx.settings.timezone)
        self._probes: dict[str, bool] = {"ai": False, "vectors": False, "store": False}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.kafka_lag: list[dict] = []
        self.worker_health: list[dict] = []

    # Dependency probes run in the background so GET /state stays cheap (polled every second).
    def start(self, interval: float = 5.0) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.probe()
                self._stop.wait(interval)

        self._thread = threading.Thread(target=loop, name="monitor-probe", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def probe(self) -> None:
        workers = []
        for url in self.ctx.settings.ai_worker_urls or [self.ctx.settings.ai_service_url]:
            try:
                response = httpx.get(url.rstrip("/") + "/health", timeout=3)
                ok = response.is_success
                detail = response.json() if ok else {}
            except Exception:
                ok = False
                detail = {}
            workers.append({"url": url, "healthy": ok, **detail})
        self.worker_health = workers
        try:
            with self.ctx.db.session() as s:
                s.execute(text("SELECT 1"))
            self._probes["database"] = True
        except Exception:
            self._probes["database"] = False
        try:
            if self.ctx.settings.streaming_enabled and self.ctx.settings.bus_backend == "kafka":
                from confluent_kafka import Consumer, TopicPartition
                consumer = Consumer({"bootstrap.servers": self.ctx.settings.kafka_bootstrap,
                                     "group.id": "trafficlens-monitor", "enable.auto.commit": False})
                try:
                    topic = self.ctx.settings.topic_frames
                    meta = consumer.list_topics(topic, timeout=3).topics[topic]
                    if meta.error:
                        raise RuntimeError(str(meta.error))
                    with self.ctx.db.session() as s:
                        committed = {row.partition: row.next_offset for row in s.scalars(select(PipelineOffsetRow))}
                    lag = []
                    for partition in meta.partitions:
                        low, high = consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=3)
                        offset = committed.get(partition, 0)
                        lag.append({"partition": partition, "processedOffset": offset, "endOffset": high,
                                    "lag": max(0, high - offset), "dataLoss": offset < low})
                    self.kafka_lag = lag
                finally:
                    consumer.close()
            self._probes["kafka"] = True
        except Exception:
            self._probes["kafka"] = False
        for name, check in (
            ("ai", self.ctx.ai.health),
            ("vectors", self.ctx.vectors.ping),
            ("store", self.ctx.store.ping),
        ):
            try:
                self._probes[name] = bool(check())
            except Exception:
                self._probes[name] = False

    def _heartbeat(self, component: str) -> str:
        age = self.ctx.metrics.age(component)
        return "ok" if age is not None and age < HEARTBEAT_TIMEOUT else "down"

    def _activity(self, alive: bool, stage: str) -> tuple[str, str]:
        if not alive:
            return "down", "Không kết nối"
        age = self.ctx.metrics.age(stage)
        if age is not None and age < ACTIVE_WINDOW:
            return "ok", "Đang xử lý"
        return "idle", "Sẵn sàng, chưa có dữ liệu mới"

    def build(self, tracks_indexed: int) -> MonitorState:
        simulator_alive = self._heartbeat("simulator.heartbeat") == "ok"
        spark_alive = self._heartbeat("spark.heartbeat") == "ok"
        kafka_alive = self._probes.get("kafka", False)
        nodes = []
        source_nodes = [
            ("Camera Simulator", "Phát video theo thời gian", simulator_alive, "camera"),
            ("Kafka", "Tiếp nhận dữ liệu", kafka_alive, "kafka"),
            ("Spark", "Xử lý luồng dữ liệu", spark_alive, "spark"),
        ] if self.ctx.settings.streaming_enabled else [
            ("Video Offline", "Đọc và phân tích video đã lưu", True, "camera"),
        ]
        for name, description, alive, stage in source_nodes + [
            ("AI Service", "Tạo đặc trưng tìm kiếm", self._probes["ai"], "ai"),
            ("Vector Database", "Lập chỉ mục tra cứu", self._probes["vectors"], "indexed"),
        ]:
            status, detail = self._activity(alive, stage)
            nodes.append(MonitorNode(name=name, description=description, status=status, detail=detail))  # type: ignore[arg-type]
        labels, ingest, process = self.ctx.metrics.series(self.ctx.settings.timezone)
        logs = [
            MonitorLog(
                time=entry.time.astimezone(self.tz).strftime("%H:%M:%S"),
                component=entry.component,
                level=entry.level,  # type: ignore[arg-type]
                message=entry.message,
            )
            for entry in log_buffer.snapshot(60)
        ]
        batch_latency, batch_samples = self.ctx.metrics.batch_frame_ack_latency()
        return MonitorState(
            kafka_lag=self.kafka_lag,
            workers=self.worker_health,
            nodes=nodes,
            logs=logs,
            rate_labels=labels,
            ingest_rate=ingest,
            process_rate=process,
            batch_frame_ack_latency_seconds=batch_latency,
            batch_frame_ack_latency_samples=batch_samples,
            search_latency_ms=self.ctx.metrics.search_latency(),
            tracks_indexed=tracks_indexed,
        )

