"""Check one performance_logs/<experiment-id>/ folder before its numbers are used (read-only on the logs).

What the original mechanism (trafficlens/core/performance.py) guarantees and what it does not:
- one JSONL writer per process, created at start-up (core/logging.py calls recorder()), so a service that measured
  nothing leaves an EMPTY JSONL next to its runtime.json: an empty file means "nothing measured", not "nothing
  happened";
- the writer disables itself silently on a bad experiment id / missing config.json (only one stderr line);
- *.health.json is rewritten every second; "final": true only when atexit ran (graceful stop). A container killed
  or still running has final=false and up to ~1 s of buffered events may be missing;
- *.runtime.json holds an allowlist of effective settings: the only proof of which model/threshold a service used.

This script reports, per experiment: writers per service, event counts per (component, operation), required pairs
for an offline run, writer health (dropped, errors, pending, final), lines that summarize would reject, the
experiment id inside every record, and the effective settings compared with --expect key=value.
The evaluation overlay reid_overlay (E4 imgsz, E6 ByteTrack high_conf) writes <instance>.eval-overlay.json; its values
are compared with --expect-overlay key=value, and an active overlay that was not expected is an error.

Usage:
  python backend/scripts/eval/check_perf_logs.py performance_logs/<id> --expect sample_fps=1 \
      --expect detector_weights=/models/yolov8n.pt --expect detector_confidence=0.35 --expect track_min_frames=2
Writes <id>/check.json next to the logs (a new file; the original logs are not touched) and exits 1 on an error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# (service, component, operation) that an offline run with the AI profile must produce. Search pairs are required
# only with --search (eval_search.py was run inside the experiment).
REQUIRED_OFFLINE = [
    ("simulator", "simulator", "frame_create"),
    ("simulator", "simulator", "kafka_enqueue"),
    ("spark-stream", "spark", "micro_batch"),
    ("spark-stream", "pipeline", "produced_to_spark_dispatch"),
    ("ai", "pipeline", "worker_request"),
    ("ai", "ai", "batch"),
    ("ai", "detection", "detect"),
    ("ai", "tracking", "update"),
    ("ai", "image_embedding", "embed"),
    ("ai", "vector_database", "index"),
    ("ai", "pipeline", "produced_to_worker_ack"),
]
REQUIRED_SEARCH = [("api", "search", "prepare"), ("api", "search", "execute"), ("api", "search", "query_total")]
# Only questions with a semantic part embed the text (the API asks the AI worker, /v1/embed/text), and Qdrant is searched
# only when such a question still has candidates after the attribute filters: reported, never required.
CONDITIONAL_SEARCH = [("ai", "text_embedding", "embed"), ("api", "vector_database", "search")]


def parse_expect(values: list[str]) -> dict[str, str]:
    out = {}
    for v in values:
        key, _, value = v.partition("=")
        if not key or not _:
            raise SystemExit(f"--expect needs key=value, got {v!r}")
        out[key] = value
    return out


def same(actual, expected: str) -> bool:
    if isinstance(actual, bool):
        return str(actual).lower() == expected.lower()
    if isinstance(actual, (int, float)):
        try:
            return math.isclose(float(actual), float(expected))
        except ValueError:
            return False
    return str(actual) == expected


def check(directory: Path, expect: dict[str, str], search: bool, expect_overlay: dict[str, str] | None = None) -> dict:
    errors, warnings = [], []
    config_path = directory / "config.json"
    if not config_path.exists():
        return {"errors": [f"{config_path} missing: was performance.py prepare run?"], "warnings": []}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    exp = config["experiment_id"]
    if exp != directory.name:
        errors.append(f"config.json experiment_id {exp} differs from folder name {directory.name}")

    writers = defaultdict(list)
    events = Counter()
    statuses = Counter()
    foreign = rejected = 0
    first = last = None
    implementations = defaultdict(set)
    sample_fps = set()
    for path in sorted(directory.glob("*.jsonl")):
        service = None
        n = 0
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    stamp = datetime.fromisoformat(row["timestamp"])
                except (ValueError, KeyError):
                    rejected += 1
                    continue
                n += 1
                service = row.get("service", service)
                if row.get("experiment_id") != exp:
                    foreign += 1
                d = row.get("duration_ms")
                if d is not None and (not isinstance(d, (int, float)) or not math.isfinite(d) or d < 0):
                    rejected += 1
                key = (row.get("service"), row.get("component"), row.get("operation"))
                events[key] += 1
                statuses[(key, row.get("status"))] += 1
                if row.get("implementation"):
                    implementations[(row.get("component"), row.get("operation"))].add(row["implementation"])
                if row.get("sample_fps") is not None:
                    sample_fps.add(row["sample_fps"])
                first = stamp if first is None or stamp < first else first
                last = stamp if last is None or stamp > last else last
        if service is None:  # empty JSONL (writer created at start-up, nothing emitted): name from its runtime.json
            runtime_path = path.with_suffix(".runtime.json")
            service = (json.loads(runtime_path.read_text(encoding="utf-8")).get("service") if runtime_path.exists()
                       else path.stem.rsplit("-", 3)[0])
        writers[service].append({"file": path.name, "events": n})
    if foreign:
        errors.append(f"{foreign} records carry another experiment_id")
    if rejected:
        errors.append(f"{rejected} malformed lines (summarize would reject them)")

    health = {}
    for path in sorted(directory.glob("*.health.json")):
        h = json.loads(path.read_text(encoding="utf-8"))
        health[h["instance"]] = h
        if h.get("dropped"):
            errors.append(f"{h['instance']}: {h['dropped']} events dropped (queue full or emit error)")
        if h.get("errors"):
            errors.append(f"{h['instance']}: writer errors={h['errors']}")
        if not h.get("final"):
            warnings.append(f"{h['instance']}: health not final (process still running or killed); "
                            f"the last ≤1 s of events may be missing, pending={h.get('pending')}")

    runtime = {}
    mismatches = []
    for path in sorted(directory.glob("*.runtime.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        runtime[r["instance"]] = {"service": r["service"], "settings": r["settings"], "packages": r["package_versions"]}
        for key, value in expect.items():
            if key not in r["settings"]:
                warnings.append(f"{r['instance']}: setting {key} is not in the runtime allowlist")
            elif not same(r["settings"][key], value):
                mismatches.append({"instance": r["instance"], "key": key, "expected": value, "actual": r["settings"][key]})
    for m in mismatches:
        # every service records the allowlist from its own environment, but only the ai service runs the models
        # (docker-compose.yml gives the others TL_DETECTOR_WEIGHTS=yolov8n.pt, ai gets /models/yolov8n.pt) and only
        # the simulator / spark-stream act on sample_fps besides it
        decisive = m["instance"].startswith("ai-") or (
            m["key"] == "sample_fps" and m["instance"].startswith(("simulator-", "spark-stream-")))
        target = errors if decisive else warnings
        target.append(f"{m['instance']}: {m['key']}={m['actual']!r}, expected {m['expected']!r}")
    overlay = check_overlay(directory, runtime, expect_overlay or {}, errors, warnings)
    jsonl_instances = {Path(w["file"]).stem for ws in writers.values() for w in ws}
    for inst in sorted(jsonl_instances - set(runtime)):
        warnings.append(f"{inst}: no runtime.json (settings of this writer unknown)")

    required = REQUIRED_OFFLINE + (REQUIRED_SEARCH if search else [])
    missing = [list(k) for k in required if not events.get(k)]
    for k in missing:
        errors.append(f"no event for service={k[0]} component={k[1]} operation={k[2]}")
    if search:
        for k in CONDITIONAL_SEARCH:
            n = events.get(k, 0)
            warnings.append(f"{'/'.join(k)}: {n} events" + ("" if n else " (no semantic ranking was exercised)"))
    not_ok = {f"{k[0]}/{k[1]}/{k[2]}:{s}": n for (k, s), n in statuses.items() if s not in ("ok", None)}
    if not_ok:
        warnings.append(f"events with a non-ok status: {not_ok}")
    if sample_fps and "sample_fps" in expect and {float(v) for v in sample_fps} != {float(expect['sample_fps'])}:
        errors.append(f"events report sample_fps {sorted(sample_fps)}, expected {expect['sample_fps']}")

    return {"experiment_id": exp, "git": config.get("git"), "dataset": config.get("dataset"),
            "window_utc": [first.isoformat() if first else None, last.isoformat() if last else None],
            "writers": writers, "events": {"/".join(map(str, k)): n for k, n in sorted(events.items(), key=str)},
            "implementations": {"/".join(k): sorted(v) for k, v in implementations.items()},
            "observed_sample_fps": sorted(sample_fps), "health": health, "runtime": runtime,
            "expected_settings": expect, "eval_overlay": overlay, "expected_overlay": expect_overlay or {},
            "errors": errors, "warnings": warnings}


def check_overlay(directory: Path, runtime: dict, expect: dict[str, str], errors: list, warnings: list) -> dict:
    """ai instances started through reid_overlay.ai write <instance>.eval-overlay.json at start-up."""
    found = {}
    for path in sorted(directory.glob("*.eval-overlay.json")):
        o = json.loads(path.read_text(encoding="utf-8"))
        found[o["instance"]] = o["settings"]
    for inst in sorted(i for i in runtime if i.startswith("ai-")):
        settings = found.get(inst)
        if expect and settings is None:
            errors.append(f"{inst}: --expect-overlay given but no eval-overlay.json (worker not started via reid_overlay.ai)")
            continue
        for key, value in expect.items():
            if key not in (settings or {}):
                errors.append(f"{inst}: overlay setting {key} unknown")
            elif settings[key] is None or not same(settings[key], value):
                errors.append(f"{inst}: overlay {key}={settings[key]!r}, expected {value!r}")
        active = {k: v for k, v in (settings or {}).items() if v is not None and k not in expect}
        if active:
            errors.append(f"{inst}: overlay active but not expected: {active}")
        if settings is not None and not expect and not active:
            warnings.append(f"{inst}: started via reid_overlay.ai with no override (same engine as the original)")
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--expect", action="append", default=[], help="effective setting key=value (repeatable)")
    ap.add_argument("--search", action="store_true", help="also require the search events of eval_search.py")
    ap.add_argument("--expect-overlay", action="append", default=[],
                    help="reid_overlay setting key=value, e.g. detector_imgsz=960 or track_high_conf=0.35 (repeatable)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    report = check(args.directory, parse_expect(args.expect), args.search, parse_expect(args.expect_overlay))
    if "experiment_id" in report:
        (args.directory / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=list) + "\n",
                                                   encoding="utf-8")
    for svc, ws in report.get("writers", {}).items():
        print(f"writer {svc}: {len(ws)} file(s), {sum(w['events'] for w in ws)} events")
    for w in report["warnings"]:
        print("WARN ", w)
    for e in report["errors"]:
        print("ERROR", e)
    print("OK" if not report["errors"] else f"{len(report['errors'])} error(s)")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
