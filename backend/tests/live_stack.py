"""Opt-in acceptance test against real Docker services, real models and the Airflow DAG.

Run from the repository root using backend/.venv/Scripts/python.exe backend/tests/live_stack.py
--video path/to/traffic.mp4 --fault-worker trafficlens-validation-ai. Requires the isolated
docker-compose.validation.yml stack and its Airflow profile. Never points at production by default.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
import uuid

import httpx
import psycopg
from confluent_kafka import Consumer, Producer, TopicPartition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--api", default="http://localhost:18000/api")
    parser.add_argument("--database", default="postgresql://trafficlens:trafficlens@localhost:15432/trafficlens_validation_20261206")
    parser.add_argument("--kafka", default="localhost:9092")
    parser.add_argument("--fault-worker", default="")
    parser.add_argument("--resume", action="store_true", help="Continue verification of existing validation Offline runs")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--report", type=Path, default=Path("backend/data/live-validation.json"))
    args = parser.parse_args()
    if "validation" not in args.database or ":18000" not in args.api:
        raise ValueError("Use isolated validation database and API port 18000")
    report = {"started_at": datetime.now().astimezone().isoformat(), "checks": []}
    client = httpx.Client(base_url=args.api, timeout=180)

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        report["checks"].append(name)
        print("PASS", name, flush=True)

    def command(body, expected=204):
        response = client.post("/commands", json=body)
        if response.status_code != expected:
            raise AssertionError(f"{body['type']}: {response.status_code} {response.text}")
        return response

    def state():
        for attempt in range(30):
            try:
                response = client.get("/state")
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError:
                if attempt == 29:
                    raise
                time.sleep(1)

    def sql(query, values=()):
        with psycopg.connect(args.database) as conn:
            return conn.execute(query, values).fetchall()

    def wait_until(fn, label):
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            value = fn()
            if value:
                return value
            time.sleep(2)
        raise TimeoutError(label)

    try:
        wait_until(lambda: client.get("/pipeline/health").json()["ready"], "Pipeline dependencies unavailable")
        check("real dependency health", True)
        if args.resume:
            offline = [(c["id"], r) for c in state()["cameras"] for r in c["playlist"] if r["mode"] == "offline"]
            ids = [r["id"] for _, r in offline]
            if len(ids) != 2:
                raise ValueError("Resume expects exactly two validation Offline runs")
        else:
            for c in state()["cameras"]:
                for r in c["playlist"]:
                    if c["id"] == "CAM-03" and r["mode"] == "streaming":
                        command({"type": "queue.remove", "cameraId": c["id"], "runId": r["id"]})
            sources = []
            for index in range(3):
                with args.video.open("rb") as stream:
                    response = client.post("/videos", files=[("files", (f"validation-{uuid.uuid4().hex}-{index}.mp4", stream, "video/mp4"))])
                response.raise_for_status()
                sources.append(response.json()["ids"][0])
            # Two concurrent HTTP requests compete for the same source across different cameras.
            with ThreadPoolExecutor(max_workers=2) as pool:
                replies = list(pool.map(lambda cid: client.post("/commands", json={"type": "queue.add", "cameraId": cid,
                    "sourceIds": [sources[0]]}), ("CAM-01", "CAM-02")))
            check("concurrent source assignment has one winner", sorted(r.status_code for r in replies) == [204, 400])
            assigned = next((c, r) for c in state()["cameras"] for r in c["playlist"] if r["sourceId"] == sources[0])
            command({"type": "queue.remove", "cameraId": assigned[0]["id"], "runId": assigned[1]["id"]})
            command({"type": "queue.add", "cameraId": "CAM-03", "sourceIds": [sources[0]]})
            command({"type": "camera.control", "id": "CAM-03"})
            for camera_id, source_id in zip(("CAM-01", "CAM-02"), sources[1:]):
                command({"type": "offline.process", "cameraId": camera_id, "sourceId": source_id})
            offline = [(c["id"], r) for c in state()["cameras"] for r in c["playlist"] if r["sourceId"] in sources[1:]]
            ids = [r["id"] for _, r in offline]
            check("Offline queues behind Streaming", all(r["status"] == "waiting" for _, r in offline))
            check("incomplete DAG cannot verify", not client.post("/orchestration/verify", json={"run_ids": ids}).json()["ready"])
            command({"type": "camera.control", "id": "CAM-03"})
            check("paused Streaming retains mode ownership", not client.post("/orchestration/analyze", json={"run_ids": ids}).json()["ready"])
            stream = next(r for c in state()["cameras"] for r in c["playlist"] if r["sourceId"] == sources[0])
            command({"type": "queue.remove", "cameraId": "CAM-03", "runId": stream["id"]})
        restarted = False
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            snapshots = sql("SELECT run_id, last_frame, finished FROM pipeline_states WHERE run_id = ANY(%s)", (ids,))
            if args.fault_worker and not restarted and any(last >= 1 and not finished for _, last, finished in snapshots):
                if not args.fault_worker.startswith("trafficlens-validation-"):
                    raise ValueError("Only validation worker containers may be killed")
                subprocess.run(["docker", "kill", "--signal", "KILL", args.fault_worker], check=True, timeout=60)
                subprocess.run(["docker", "start", args.fault_worker], check=True, timeout=60)
                restarted = True
                print("Injected worker process loss", flush=True)
            runs = [r for c in state()["cameras"] for r in c["playlist"] if r["id"] in ids]
            if len(runs) == 2 and all(r["status"] == "played" for r in runs):
                break
            time.sleep(1)
        else:
            raise TimeoutError("Airflow did not verify both camera runs")
        if args.fault_worker:
            check("worker killed mid-run and checkpoint recovered", restarted)
        check("two cameras verified through Airflow", True)
        baseline = sql("SELECT id, frames, indexed_at FROM tracks WHERE run_id = ANY(%s) ORDER BY id", (ids,))
        check("real AI produced persistent tracks", len(baseline) >= 2)
        consumer = Consumer({"bootstrap.servers": args.kafka, "group.id": "validation-acceptance-" + uuid.uuid4().hex,
                             "enable.auto.commit": False})
        records = []
        try:
            consumer.assign([TopicPartition("validation.frames", partition, 0) for partition in range(3)])
            idle = time.monotonic() + 3
            while time.monotonic() < idle:
                msg = consumer.poll(0.2)
                if msg and not msg.error():
                    data = json.loads(msg.value())
                    if data["run_id"] in ids:
                        records.append(data)
                        idle = time.monotonic() + 1
        finally:
            consumer.close()
        check("real Kafka frame records available", bool(records))
        for frame in records:
            check_time = datetime.fromisoformat(frame["event_time"].replace("Z", "+00:00"))
            if check_time.tzinfo is None or frame["produced_at"] <= 0:
                raise AssertionError("Timestamp contract")
        check("event time and processing clock separated", True)
        producer = Producer({"bootstrap.servers": args.kafka, "message.max.bytes": 8388608, "enable.idempotence": True})
        for frame in records:
            producer.produce("validation.frames", key=frame["run_id"], value=json.dumps(frame).encode())
        if producer.flush(30):
            raise TimeoutError("Replay publish")
        wait_until(lambda: bool(state()["monitor"]["kafkaLag"]) and all(p["lag"] == 0 for p in state()["monitor"]["kafkaLag"]), "Spark replay did not drain")
        check("Kafka replay does not duplicate or retrack", sql("SELECT id, frames, indexed_at FROM tracks WHERE run_id = ANY(%s) ORDER BY id", (ids,)) == baseline)
        camera_id, removed = offline[0]
        track_id = sql("SELECT id FROM tracks WHERE run_id = %s LIMIT 1", (removed["id"],))[0][0]
        command({"type": "saved.add", "id": track_id})
        command({"type": "queue.remove", "cameraId": camera_id, "runId": removed["id"]})
        check("detach removes SQL tracks and saved references", not sql("SELECT id FROM tracks WHERE run_id = %s", (removed["id"],)) and not sql("SELECT id FROM saved_results WHERE id = %s", (track_id,)))
        for frame in records:
            if frame["run_id"] == removed["id"]:
                producer.produce("validation.frames", key=frame["run_id"], value=json.dumps(frame).encode())
        producer.flush(30)
        time.sleep(5)
        wait_until(lambda: all(p["lag"] == 0 for p in state()["monitor"]["kafkaLag"]), "Cancelled replay did not drain")
        check("old in-flight frames cannot recreate results", not sql("SELECT id FROM tracks WHERE run_id = %s", (removed["id"],)))
        check("source retained for reuse", any(v["id"] == removed["sourceId"] for v in state()["sources"]))
        command({"type": "queue.add", "cameraId": "CAM-03", "sourceIds": [removed["sourceId"]]})
        check("detached source can be assigned again", True)
        report["status"] = "passed"
    except BaseException as exc:
        report["status"], report["error"] = "failed", repr(exc)
        raise
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        client.close()


if __name__ == "__main__":
    main()
