"""Create experiments and summarize metadata JSONL. Standard library only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def prepare(root, label, vector_database, dataset=None):
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40] or "experiment"
    experiment_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + slug + "_" + uuid4().hex[:8]
    directory = Path(root) / experiment_id
    directory.mkdir(parents=True, exist_ok=False)
    source_files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT).decode("utf-8").splitlines()
    source_hashes = {}
    for name in source_files:
        path = ROOT / name
        if path.is_file() and path.suffix in {".py", ".yml", ".yaml", ".txt"} and name.startswith(("backend/", "docker-compose")):
            source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"schema_version": 1, "experiment_id": experiment_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "git": {"branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"),
                        "dirty": bool(git("status", "--porcelain")),
                        "diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)).hexdigest()},
                "host": {"platform": platform.platform(), "cpu": platform.processor() or None},
                "vector_database": vector_database,
                "runtime": [], "runtime_note": "Effective settings captured by each service in *.runtime.json; merged on summarize.",
                "dataset": None, "source_sha256": source_hashes}
    if dataset:
        path = Path(dataset)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest["dataset"] = {"name": path.name, "sha256": digest.hexdigest()}
    (directory / "config.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "compose.env").write_text(
        f"TL_PERF_ENABLED=true\nTL_EXPERIMENT_ID={experiment_id}\n", encoding="utf-8")
    return directory


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


GROUP = ["service", "component", "operation", "implementation", "mode", "run_id", "camera_id", "unit", "status"]
COLUMNS = ["experiment_id", *GROUP, "samples", "timed_samples", "mean_ms", "p50_ms", "p95_ms",
           "input_count", "success_frames", "failed_frames", "unresolved_frames",
           "observation_seconds", "throughput_per_second", "throughput_basis", "mean_processing_ms_per_frame"]


def summarize(directory):
    directory = Path(directory)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    groups, seen = defaultdict(list), set()
    observed_fps = set()
    rejected = 0
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if row["experiment_id"] != config["experiment_id"]:
                        raise ValueError("foreign experiment")
                    event_id = row["event_id"]
                    if event_id in seen:
                        continue
                    stamp = datetime.fromisoformat(row["timestamp"]).timestamp()
                    duration = row.get("duration_ms")
                    if duration is not None and (not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0):
                        raise ValueError("invalid duration")
                    for field in ["input_count", "success_frames", "failed_frames", "unresolved_frames", "sample_fps"]:
                        value = row.get(field)
                        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                            raise ValueError("invalid count")
                    row["_end"] = stamp
                    row["_start"] = stamp - (duration or 0) / 1000
                    seen.add(event_id)
                    if row.get("sample_fps") is not None:
                        observed_fps.add((str(row.get("run_id", "")), str(row.get("camera_id", "")), row["sample_fps"]))
                    groups[tuple(row.get(k, "") for k in GROUP)].append(row)
                except (ValueError, TypeError, KeyError, OverflowError):
                    rejected += 1
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        values = [r["duration_ms"] for r in rows if r.get("duration_ms") is not None]
        result = {"experiment_id": config["experiment_id"], **dict(zip(GROUP, key)),
                  "samples": len(rows), "timed_samples": len(values)}
        if values:
            result.update(mean_ms=sum(values) / len(values), p50_ms=percentile(values, .5), p95_ms=percentile(values, .95))
        for field in ["input_count", "success_frames", "failed_frames", "unresolved_frames"]:
            available = [r[field] for r in rows if isinstance(r.get(field), (int, float))]
            if available:
                result[field] = sum(available)
        window = max(r["_end"] for r in rows) - min(r["_start"] for r in rows)
        result["observation_seconds"] = window
        # Counters represent attempts, never infer successful unique frames from rate/ACK.
        if values and window > 0 and result.get("unit") in {"frames", "crops", "texts", "tracks", "requests"}:
            if "input_count" in result:
                result["throughput_per_second"] = result["input_count"] / window
                result["throughput_basis"] = "input attempts / group observation wall window"
        if result.get("operation") == "batch" and result.get("component") == "ai" and result.get("input_count", 0) and values:
            result["mean_processing_ms_per_frame"] = sum(values) / result["input_count"]
        output.append(result)
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(output)
    runtime, health = [], []
    for pattern, target in [("*.runtime.json", runtime), ("*.health.json", health)]:
        for path in sorted(directory.glob(pattern)):
            try:
                target.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                rejected += 1
    config["runtime"] = runtime
    config["observed_implementations"] = [{"component": c, "implementation": impl} for c, impl in sorted(
        {(str(r.get("component", "")), str(r["implementation"])) for rows in groups.values() for r in rows if r.get("implementation")})]
    config["observed_sample_fps"] = [{"run_id": r, "camera_id": c, "sample_fps": fps} for r, c, fps in sorted(observed_fps)]
    config["observed_ai_batch_sizes"] = sorted({r["input_count"] for rows in groups.values() for r in rows
                                                if r.get("component") == "ai" and r.get("operation") == "batch" and isinstance(r.get("input_count"), int)})
    config["last_summary_at"] = datetime.now(timezone.utc).isoformat()
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "summary-health.json").write_text(json.dumps(
        {"rejected_lines": rejected, "unique_events": len(seen), "writers": health,
         "note": "Writer health is periodic/best effort. Live/crashed writers may have no final health file; buffered tail can be missing."}, indent=2), encoding="utf-8")
    return output


def main():
    # Windows redirected stdout can otherwise use a legacy codepage for this Unicode checkout.
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("prepare")
    new.add_argument("--label", default="experiment")
    new.add_argument("--root", type=Path, default=ROOT / "performance_logs")
    new.add_argument("--vector-database", choices=["qdrant", "milvus"], default="qdrant")
    new.add_argument("--dataset", type=Path, help="Optional video or dataset manifest to fingerprint (never logged contents)")
    summary = commands.add_parser("summarize")
    summary.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        directory = prepare(args.root, args.label, args.vector_database, args.dataset)
        try:
            print(directory.relative_to(Path.cwd()))
        except ValueError:
            print(directory)
    else:
        summarize(args.directory)
        print(args.directory / "summary.csv")


if __name__ == "__main__":
    main()
