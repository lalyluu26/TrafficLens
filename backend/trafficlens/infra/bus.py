"""Event bus abstraction: Apache Kafka in deployment, an in-process bus for tests."""

from __future__ import annotations

import json
import logging
import queue
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Protocol

logger = logging.getLogger(__name__)

Handler = Callable[[str, dict[str, Any]], None]
DeliveryCallback = Callable[[bool], None]


class EventBus(Protocol):
    def publish(
        self, topic: str, key: str, payload: dict[str, Any], on_delivery: DeliveryCallback | None = None
    ) -> None: ...

    def flush(self, timeout: float = 10.0) -> None: ...

    def consume(
        self,
        topics: list[str],
        group_id: str,
        handler: Handler,
        stop: threading.Event,
        from_beginning: bool = False,
    ) -> None: ...

    def close(self) -> None: ...


class KafkaBus:
    """confluent-kafka producer/consumer with JSON values and string keys."""

    def __init__(self, bootstrap: str, client_id: str) -> None:
        from confluent_kafka import Producer

        self._bootstrap = bootstrap
        self._client_id = client_id
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "client.id": client_id,
                "linger.ms": 10,
                "compression.type": "lz4",
                "message.max.bytes": 8 * 1024 * 1024,
                "enable.idempotence": True,
            }
        )
        self._poller_stop = threading.Event()
        self._poller = threading.Thread(target=self._poll_loop, name=f"{client_id}-kafka-poll", daemon=True)
        self._poller.start()

    def _poll_loop(self) -> None:
        while not self._poller_stop.is_set():
            self._producer.poll(0.2)

    def publish(
        self, topic: str, key: str, payload: dict[str, Any], on_delivery: DeliveryCallback | None = None
    ) -> None:
        def _report(err, _msg) -> None:
            if err is not None:
                logger.error("Kafka delivery to %s failed: %s", topic, err)
            if on_delivery:
                on_delivery(err is None)

        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        while True:
            try:
                self._producer.produce(topic, key=key.encode(), value=data, on_delivery=_report)
                return
            except BufferError:
                # Local queue full: back-pressure the caller until librdkafka drains.
                self._producer.poll(0.5)

    def flush(self, timeout: float = 10.0) -> None:
        self._producer.flush(timeout)

    def consume(
        self,
        topics: list[str],
        group_id: str,
        handler: Handler,
        stop: threading.Event,
        from_beginning: bool = False,
    ) -> None:
        from confluent_kafka import Consumer, KafkaError

        consumer = Consumer(
            {
                "bootstrap.servers": self._bootstrap,
                "group.id": group_id,
                "client.id": f"{self._client_id}-{group_id}",
                "auto.offset.reset": "earliest" if from_beginning else "latest",
                "enable.auto.commit": True,
                "fetch.message.max.bytes": 8 * 1024 * 1024,
            }
        )
        consumer.subscribe(topics)
        try:
            while not stop.is_set():
                msg = consumer.poll(0.5)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        logger.warning("Kafka consumer error on %s: %s", topics, msg.error())
                    continue
                try:
                    handler(msg.topic(), json.loads(msg.value()))
                except Exception:  # one bad message must not kill the consumer loop
                    logger.exception("Handler failed for message on %s", msg.topic())
        finally:
            consumer.close()

    def close(self) -> None:
        self.flush(5)
        self._poller_stop.set()


class InMemoryBus:
    """Synchronous-friendly bus used by tests and ``TL_BUS_BACKEND=memory`` single-process runs."""

    def __init__(self) -> None:
        self._queues: dict[tuple[str, str], queue.Queue] = {}
        self._groups: dict[str, set[str]] = defaultdict(set)
        self._lock = threading.Lock()
        self.published: list[tuple[str, str, dict[str, Any]]] = []

    def _queue(self, topic: str, group_id: str) -> queue.Queue:
        with self._lock:
            key = (topic, group_id)
            if key not in self._queues:
                self._queues[key] = queue.Queue()
                self._groups[topic].add(group_id)
            return self._queues[key]

    def register(self, topics: list[str], group_id: str) -> None:
        for topic in topics:
            self._queue(topic, group_id)

    def publish(
        self, topic: str, key: str, payload: dict[str, Any], on_delivery: DeliveryCallback | None = None
    ) -> None:
        payload = json.loads(json.dumps(payload))  # same isolation as a real broker
        with self._lock:
            self.published.append((topic, key, payload))
            groups = list(self._groups[topic])
        for group in groups:
            self._queues[(topic, group)].put((topic, payload))
        if on_delivery:
            on_delivery(True)

    def flush(self, timeout: float = 10.0) -> None:
        return None

    def drain(self, topics: list[str], group_id: str, handler: Handler) -> int:
        """Process everything currently queued for ``group_id`` (test helper)."""
        handled = 0
        for topic in topics:
            q = self._queue(topic, group_id)
            while True:
                try:
                    item_topic, payload = q.get_nowait()
                except queue.Empty:
                    break
                handler(item_topic, payload)
                handled += 1
        return handled

    def consume(
        self,
        topics: list[str],
        group_id: str,
        handler: Handler,
        stop: threading.Event,
        from_beginning: bool = False,
    ) -> None:
        self.register(topics, group_id)
        while not stop.is_set():
            if not self.drain(topics, group_id, handler):
                stop.wait(0.05)

    def close(self) -> None:
        return None


_memory_bus: InMemoryBus | None = None


def build_bus(backend: str, bootstrap: str, client_id: str) -> EventBus:
    global _memory_bus
    if backend == "memory":
        if _memory_bus is None:
            _memory_bus = InMemoryBus()
        return _memory_bus
    return KafkaBus(bootstrap, client_id)
