"""Opt-in verification of two real worker endpoints processing separate runs concurrently."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid
import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    client = httpx.Client(base_url="http://localhost:18000/api", timeout=60)

    def command(body):
        response = client.post("/commands", json=body)
        response.raise_for_status()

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

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        try:
            if client.get("/pipeline/health").json()["ready"]:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    else:
        raise TimeoutError("Worker dependencies unavailable")
    runs = []
    for cid in ("CAM-01", "CAM-02"):
        with args.video.open("rb") as stream:
            response = client.post("/videos", files=[("files", (f"multi-{uuid.uuid4().hex}.mp4", stream, "video/mp4"))])
        response.raise_for_status()
        sid = response.json()["ids"][0]
        command({"type": "offline.process", "cameraId": cid, "sourceId": sid})
        run = next(r for c in state()["cameras"] for r in c["playlist"] if r["sourceId"] == sid)
        if runs:
            def bucket(rid):
                return int.from_bytes(hashlib.sha256(rid.encode()).digest()[:8], "big") % 2
            # Scheduler must be stopped while preparing this test. Keep the source assignment intact.
            while bucket(run["id"]) == bucket(runs[0]):
                command({"type": "offline.reprocess", "cameraId": cid, "runId": run["id"]})
                run = next(r for c in state()["cameras"] for r in c["playlist"] if r["sourceId"] == sid)
        runs.append(run["id"])
    # Let Airflow begin the two pending runs after the test has forced distinct routing buckets.
    import subprocess
    subprocess.run(["docker", "start", "trafficlens-validation-validation-airflow-1"], check=True, timeout=60)
    deadline = time.monotonic() + args.timeout
    observed_parallel = False
    worker_ids = set()
    while time.monotonic() < deadline:
        current = state()
        workers = current["monitor"]["workers"]
        if len(workers) == 2:
            worker_ids.update(w.get("worker_id") for w in workers if w.get("worker_id"))
            active = {w.get("active_run") for w in workers} - {None}
            if len(active.intersection(runs)) == 2:
                observed_parallel = True
        found = [r for c in current["cameras"] for r in c["playlist"] if r["id"] in runs]
        if len(found) == 2 and all(r["status"] == "played" for r in found):
            break
        time.sleep(1)
    else:
        raise TimeoutError("Two-worker pipeline did not complete")
    report = {"runs": runs, "worker_ids": sorted(worker_ids), "parallel_observed": observed_parallel,
              "verified": True, "status": "passed" if observed_parallel and len(worker_ids) == 2 else "failed"}
    Path("backend/data/live-workers.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert report["status"] == "passed", report
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
