"""Prepare an isolated A/B review; never resolve disagreements automatically."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/annotation"))
from storage import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, type=Path)
    parser.add_argument("--b", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "tools/annotation/data")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = args.out / "inputs"
    inputs.mkdir()
    for source, name in [(args.a, "annotations_A.csv"), (args.b, "annotations_B.csv"),
                         (args.data / "batch.json", "batch.json")]:
        shutil.copyfile(source, inputs / name)
    store = Store(args.data, args.out / "review.sqlite")
    for who in ("A", "B"):
        store.import_csv(who, (inputs / f"annotations_{who}.csv").read_bytes())
    rows = store.read()
    if not store.ready(rows):
        raise ValueError("Both annotators must finish every sample")
    comparisons = store.comparisons(rows)
    exports = args.out / "review-export"
    exports.mkdir()
    for name, payload in store.exports().items():
        (exports / name).write_bytes(payload)
    manifest = freeze_sources(args.out / "snapshot")
    summary = dict(batch=store.batch_id, samples=len(store.samples),
                   statuses={who: dict(Counter(r["status"] for r in rows[who].values())) for who in ("A", "B")},
                   disagreementSamples=sum(bool(c["diff"]) for c in comparisons),
                   disagreementFields=dict(Counter(k for c in comparisons for k in c["diff"])),
                   agreedSamples=sum(not c["diff"] for c in comparisons),
                   sourceHashes=manifest,
                   inputHashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir()},
                   gitHead=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   scores=None, scoreStatus="Waiting for human adjudication; no quality scores computed")
    (args.out / "preparation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sourceHashes", "inputHashes")}, ensure_ascii=False, indent=2))


def freeze_sources(snapshot):
    manifest = {}
    for relative in ("backend/trafficlens", "backend/scripts/aifix/aifix_overlay",
                     "backend/scripts/dualbranch/dualbranch_overlay", "backend/scripts/attribute_eval", "backend/scripts/eval"):
        for source in (ROOT / relative).rglob("*"):
            if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
                continue
            target = snapshot / source.relative_to(ROOT / "backend")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            manifest[str(source.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(source.read_bytes()).hexdigest()
    return manifest


if __name__ == "__main__":
    main()
