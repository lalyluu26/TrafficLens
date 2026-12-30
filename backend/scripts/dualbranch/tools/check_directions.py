"""Pairs "xe máy trước / sau xe tải" of the handheld clip 33397-…, in which every truck drives towards the camera: ahead
must be lower on the image. Asks the running API.

    cd backend && .venv/Scripts/python.exe scripts/dualbranch/tools/check_directions.py --run offline_…
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx

BACKEND = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("--api", default="http://localhost:8000/api")
parser.add_argument("--run", required=True)
args = parser.parse_args()
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True, text=True, check=True).stdout.strip()
out = {"createdAt": datetime.now(timezone.utc).isoformat(), "commit": commit, "run": args.run, "relations": {}}
for relation in ("trước", "sau"):
    answer = httpx.post(f"{args.api}/dual/search", json={"query": f"xe máy {relation} xe tải", "limit": 1000}, timeout=60).json()
    pairs = [p for p in answer["results"] if p["runId"] == args.run and p.get("anchor")]
    wrong = [p for p in pairs if (p["subject"]["bbox"][3] > p["anchor"]["bbox"][3]) != (relation == "trước")]
    out["relations"][relation] = {"pairs": len(pairs), "reversed": len(wrong)}
(BACKEND / "data/eval/dualbranch/directions.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False))
