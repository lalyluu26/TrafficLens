"""Check actual standalone Spark executor routing with a harmless replay of a completed run."""
import json
from pathlib import Path
import subprocess
import time
import uuid

import psycopg
from confluent_kafka import Consumer, Producer, TopicPartition

DATABASE = "postgresql://trafficlens:trafficlens@localhost:15432/trafficlens_validation_20261206"


def main():
    with psycopg.connect(DATABASE) as conn:
        row = conn.execute("SELECT id FROM runs WHERE mode='offline' AND status='played' ORDER BY completed_at DESC LIMIT 1").fetchone()
        assert row, "Run live_stack.py first"
        run_id = row[0]
    consumer = Consumer({"bootstrap.servers": "localhost:9092", "group.id": "validation-cluster-" + uuid.uuid4().hex,
                         "enable.auto.commit": False})
    record = None
    try:
        consumer.assign([TopicPartition("validation.frames", p, 0) for p in range(3)])
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            message = consumer.poll(0.2)
            if message and not message.error():
                candidate = json.loads(message.value())
                if candidate["run_id"] == run_id:
                    record = candidate
                    break
    finally:
        consumer.close()
    assert record, "Completed-run Kafka record not retained"
    delivered = []
    def callback(error, message):
        if error:
            raise RuntimeError(str(error))
        delivered.append((message.partition(), message.offset()))
    producer = Producer({"bootstrap.servers": "localhost:9092", "message.max.bytes": 8388608})
    producer.produce("validation.frames", key=run_id, value=json.dumps(record).encode(), on_delivery=callback)
    assert producer.flush(30) == 0 and delivered
    partition, offset = delivered[0]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        with psycopg.connect(DATABASE) as conn:
            committed = conn.execute("SELECT next_offset FROM pipeline_offsets WHERE partition=%s", (partition,)).fetchone()
        if committed and committed[0] >= offset + 1:
            break
        time.sleep(2)
    else:
        raise TimeoutError("Standalone executor did not acknowledge the replay")
    code = (
        "import urllib.request,json; "
        "apps=json.load(urllib.request.urlopen('http://localhost:4040/api/v1/applications')); "
        "executors=json.load(urllib.request.urlopen('http://localhost:4040/api/v1/applications/'+apps[0]['id']+'/executors')); "
        "print(json.dumps(executors))"
    )
    result = subprocess.check_output(["docker", "exec", "trafficlens-validation-spark", "python", "-c", code], timeout=30)
    executors = json.loads(result)
    remote = [e for e in executors if e["id"] != "driver" and e["totalTasks"] > 0]
    assert remote, executors
    report = {"status": "passed", "run_id": run_id, "partition": partition, "processed_offset": offset + 1,
              "executors": [{key: e[key] for key in ("id", "hostPort", "totalTasks", "totalCores")} for e in remote]}
    Path("backend/data/live-cluster.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
