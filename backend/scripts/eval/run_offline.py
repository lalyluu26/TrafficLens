"""Start (or re-start) the Offline processing of the evaluation videos through /api/commands, exactly like the
"Xử lý" / "Xử lý lại" buttons, then wait until every run is played and fully indexed. Records wall times.

The videos must already be in the source library: README "Dùng UA-DETRAC thay video tự quay", step 6
(scripts/detrac/ingest_detrac_events.py uploads them with POST /api/videos). This script does not upload.

Usage:
  python backend/scripts/eval/run_offline.py --experiment <id>               # new runs (sources not yet assigned)
  python backend/scripts/eval/run_offline.py --experiment <id> --reprocess   # "Xử lý lại" the existing runs
Writes <eval>/<id>/offline_runs.json. Read-only except the two commands; never deletes anything else.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402

from eval_common import SEQUENCES, experiment_dir, log_command, write_json  # noqa: E402


def find(state: dict, seq: str, camera_id: str) -> tuple[dict, dict | None]:
    source = next((s for s in state["sources"] if s["name"] == f"{seq}.mp4"), None)
    if source is None:
        raise SystemExit(f"{seq}.mp4 is not in the source library: run README step 6 (ingest_detrac_events.py) first")
    camera = next((c for c in state["cameras"] if c["id"] == camera_id), None)
    if camera is None:
        raise SystemExit(f"camera {camera_id} missing: is the stack started with docker-compose.detrac.yml?")
    runs = [r for r in camera["playlist"] if r["sourceId"] == source["id"] and r["mode"] == "offline"]
    return source, (runs[-1] if runs else None)


def get_state(client: httpx.Client, attempts: int = 3) -> dict:
    """GET /state, retried on a dropped connection. The client keeps the connection alive and polls every 5 s, the
    same as uvicorn's keep-alive timeout, so a poll can land on a connection the server is closing ("Server
    disconnected without sending a response"). GET /state only reads, so retrying it is safe; commands are not retried."""
    for attempt in range(1, attempts + 1):
        try:
            return client.get("/state").json()
        except httpx.TransportError as exc:
            if attempt == attempts:
                raise
            print(f"  GET /state: {type(exc).__name__}, retry {attempt}/{attempts - 1}", flush=True)
            time.sleep(1)
    raise AssertionError("unreachable")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--api", default="http://localhost:8000/api")
    ap.add_argument("--reprocess", action="store_true")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds to wait for all runs")
    ap.add_argument("--poll", type=float, default=5)
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)
    report = {"api": args.api, "reprocess": args.reprocess, "runs": {}}
    with httpx.Client(base_url=args.api.rstrip("/"), timeout=60) as client:
        state = get_state(client)
        for seq, camera_id in SEQUENCES.items():
            source, run = find(state, seq, camera_id)
            if args.reprocess:
                if run is None:
                    raise SystemExit(f"{seq}: no Offline run to reprocess")
                command = {"type": "offline.reprocess", "cameraId": camera_id, "runId": run["id"]}
            else:
                if run is not None:
                    raise SystemExit(f"{seq}: already has Offline run {run['id']} ({run['status']}); use --reprocess")
                command = {"type": "offline.process", "cameraId": camera_id, "sourceId": source["id"]}
            response = client.post("/commands", json=command)
            if response.status_code >= 400:
                raise SystemExit(f"{seq}: {command['type']} refused: {response.status_code} {response.text[:300]}")
            report["runs"][seq] = {"camera": camera_id, "source_id": source["id"], "duration": source["duration"],
                                   "command": command["type"], "previous_run": run["id"] if run else None,
                                   "submitted_utc": datetime.now(timezone.utc).isoformat(), "submitted_mono": time.monotonic()}
            print(f"{seq}: {command['type']} sent")

        deadline = time.monotonic() + args.timeout
        pending = set(report["runs"])
        while pending and time.monotonic() < deadline:
            time.sleep(args.poll)
            state = get_state(client)
            for seq in sorted(pending):
                info = report["runs"][seq]
                _, run = find(state, seq, info["camera"])
                if run is None or run["id"] == info["previous_run"]:
                    continue
                info["run_id"] = run["id"]
                info["status"] = run["status"]
                info["indexed"] = run["indexed"]
                if run["status"] == "played" and run["indexed"] >= info["duration"]:
                    info["completed_utc"] = datetime.now(timezone.utc).isoformat()
                    info["wall_seconds"] = round(time.monotonic() - info.pop("submitted_mono"), 1)
                    info["frame_statistics"] = run.get("frameStatistics")
                    info["database"] = run.get("database")
                    pending.discard(seq)
                    print(f"{seq}: done in {info['wall_seconds']} s (run {run['id']})")
            print(f"  waiting: " + ", ".join(f"{s} {report['runs'][s].get('status')} {report['runs'][s].get('indexed')}/"
                                            f"{report['runs'][s]['duration']}" for s in sorted(pending)), flush=True)
    for info in report["runs"].values():
        info.pop("submitted_mono", None)
    report["timed_out"] = sorted(pending)
    write_json(out / "offline_runs.json", report)
    return 1 if pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
