"""CPU / RAM of the stack's containers, sampled with `docker stats --no-stream` (the original performance logs have
no resource collector). Read-only on Docker. One CSV row per container per sample.

Usage (Git Bash; stop with Ctrl+C or let --seconds expire):
  python backend/scripts/eval/sample_resources.py --experiment <id> --project trafficlens-detrac --interval 2
  python backend/scripts/eval/sample_resources.py --experiment <id> --summarize   # resources_summary.json
Each `docker stats --no-stream` call itself takes ~1-2 s on Docker Desktop, so the real period is interval + that.
CPU % is of one core (200 % = 2 cores busy); memory is the cgroup usage Docker reports (includes page cache).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import experiment_dir, log_command, mean, percentile, write_json  # noqa: E402

FIELDS = ["t_utc", "container", "service", "cpu_pct", "mem_mib", "mem_limit_mib", "mem_pct"]
UNITS = {"b": 1 / 2**20, "kib": 1 / 1024, "kb": 1 / 1024, "mib": 1, "mb": 1, "gib": 1024, "gb": 1024, "tib": 2**20}


def mib(text: str) -> float | None:
    m = re.fullmatch(r"\s*([\d.]+)\s*([a-zA-Z]+)\s*", text)
    return float(m.group(1)) * UNITS[m.group(2).lower()] if m and m.group(2).lower() in UNITS else None


def sample(project: str) -> list[dict]:
    ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}"],
                         capture_output=True, text=True, check=True).stdout.split()
    if not ids:
        return []
    services = {}
    fmt = '{{.ID}} {{index .Config.Labels "com.docker.compose.service"}}'
    for line in subprocess.run(["docker", "inspect", "--format", fmt, *ids], capture_output=True, text=True,
                               check=True).stdout.splitlines():
        cid, _, svc = line.partition(" ")
        services[cid[:12]] = svc
    out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}", *ids], capture_output=True,
                         text=True, check=True).stdout
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for line in out.splitlines():
        s = json.loads(line)
        used, _, limit = s["MemUsage"].partition("/")
        rows.append({"t_utc": now, "container": s["Name"], "service": services.get(s["ID"][:12], ""),
                     "cpu_pct": float(s["CPUPerc"].rstrip("%") or 0), "mem_mib": mib(used), "mem_limit_mib": mib(limit),
                     "mem_pct": float(s["MemPerc"].rstrip("%") or 0)})
    return rows


def summarize(path: Path) -> dict:
    by: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by.setdefault(r["service"] or r["container"], []).append(r)
    out = {}
    for svc, rows in sorted(by.items()):
        cpu = [float(r["cpu_pct"]) for r in rows]
        mem = [float(r["mem_mib"]) for r in rows if r["mem_mib"]]
        out[svc] = {"samples": len(rows), "cpu_pct_mean": mean(cpu), "cpu_pct_p95": percentile(cpu, .95),
                    "cpu_pct_max": max(cpu), "mem_mib_mean": mean(mem), "mem_mib_max": max(mem, default=None),
                    "mem_limit_mib": float(rows[-1]["mem_limit_mib"]) if rows[-1]["mem_limit_mib"] else None}
    times = sorted({r["t_utc"] for rows in by.values() for r in rows})
    total = {}
    for t in times:
        total[t] = sum(float(r["mem_mib"] or 0) for rows in by.values() for r in rows if r["t_utc"] == t)
    return {"window_utc": [times[0], times[-1]] if times else None, "per_service": out,
            "stack_mem_mib_max": max(total.values(), default=None),
            "note": "docker stats: CPU % of one core; memory = container cgroup usage incl. page cache"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--project", default="trafficlens-detrac", help="compose project name (docker compose ls)")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--name", default="resources", help="CSV base name, e.g. resources_offline / resources_search")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    path = out / f"{args.name}.csv"
    log_command(out)
    if args.summarize:
        summary = summarize(path)
        write_json(out / f"{args.name}_summary.json", summary)
        for svc, m in summary["per_service"].items():
            print(f"{svc:<18} cpu mean {m['cpu_pct_mean']:.0f}% p95 {m['cpu_pct_p95']:.0f}%  mem max {m['mem_mib_max']:.0f} MiB")
        print(f"stack memory max {summary['stack_mem_mib_max']:.0f} MiB")
        return 0
    new = not path.exists()
    started = time.monotonic()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        try:
            while not args.seconds or time.monotonic() - started < args.seconds:
                rows = sample(args.project)
                writer.writerows(rows)
                fh.flush()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
