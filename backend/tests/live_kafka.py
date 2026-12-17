"""Verify the production Kafka volume definition survives container recreation on an isolated broker."""
import json
from pathlib import Path
import subprocess
import time
import uuid
from confluent_kafka import Consumer, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.kafka-validation.yml"]


def ready():
    deadline = time.monotonic() + 120
    admin = AdminClient({"bootstrap.servers": "localhost:19093", "log_level": 0})
    while time.monotonic() < deadline:
        try:
            admin.list_topics(timeout=3)
            return admin
        except Exception:
            time.sleep(2)
    raise TimeoutError("Isolated Kafka did not become ready")


def main():
    subprocess.run([*COMPOSE, "up", "-d", "kafka"], check=True, timeout=120)
    try:
        admin = ready()
        topic = "validation.persistence." + uuid.uuid4().hex
        admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])[topic].result(30)
        payload = uuid.uuid4().hex.encode()
        errors = []
        producer = Producer({"bootstrap.servers": "localhost:19093", "enable.idempotence": True})
        producer.produce(topic, key="test", value=payload, on_delivery=lambda error, _msg: errors.append(error) if error else None)
        assert producer.flush(30) == 0 and not errors
        subprocess.run([*COMPOSE, "up", "-d", "--force-recreate", "kafka"], check=True, timeout=120)
        ready()
        consumer = Consumer({"bootstrap.servers": "localhost:19093", "group.id": uuid.uuid4().hex, "enable.auto.commit": False})
        try:
            consumer.assign([TopicPartition(topic, 0, 0)])
            message = consumer.poll(30)
            assert message is not None and not message.error() and message.value() == payload
        finally:
            consumer.close()
        report = {"status": "passed", "container_recreated": True, "retained_message": True, "topic": topic}
        Path("backend/data").mkdir(exist_ok=True)
        Path("backend/data/live-kafka.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        subprocess.run([*COMPOSE, "down"], check=True, timeout=120)


if __name__ == "__main__":
    main()
