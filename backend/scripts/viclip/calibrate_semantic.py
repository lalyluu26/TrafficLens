"""Calibrate TL_SEMANTIC_MIN_SCORE for the text model of a running stack (Việc 3, 5.2).

For every query of queries.yaml with ``expected.semantic: true`` and a ``relevant`` criterion (N11–N15, three
languages), on the experiment already processed by run_experiment.sh:
  1. the running API parses the query (semantic_text, cameras, motion, vehicle_type), like eval_search.py does;
  2. candidates = the experiment's tracks (db_tracks.csv) that pass those attribute filters;
  3. score = cosine(text vector of the running AI service /v1/embed/text, stored track vector reid_tracks.jsonl);
  4. a candidate is relevant when track_gt_map.csv maps it to a UA-DETRAC vehicle of the need's ``relevant`` set.
For each threshold t of a grid: mean F1 of "score ≥ t" vs relevant, share of candidates kept, share of queries with
nothing kept (SearchService then falls back to attribute order). Writes <experiment>/semantic_calibration.json.

Same code for CLIP (a run without TL_VICLIP_MODE or with rerank: /v1/embed/text is the CLIP multilingual model)
and ViCLIP-OT replace, so both curves come from one procedure. The queries are also the test queries: the chosen
value is fitted on them (stated in the report).

  backend/.venv/Scripts/python.exe -X utf8 backend/scripts/viclip/calibrate_semantic.py --experiment <id> \
      --ai-url http://localhost:<ai port>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import yaml

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))

from eval_common import experiment_dir, log_command, write_json  # noqa: E402
from eval_search import QUERIES, gt_vehicles, relevant_set, run_query  # noqa: E402

MOTION_QUERY = {"moving": ("moving", "stop_go"), "stopped": ("stopped", "stop_go")}
GRID = [round(float(x), 3) for x in np.arange(0.0, 0.801, 0.01)]


def candidates(tracks: list[dict], filters: dict) -> list[dict]:
    out = tracks
    if filters.get("cameras"):
        out = [t for t in out if t["camera_id"] in filters["cameras"]]
    if filters.get("vehicleType"):
        out = [t for t in out if t["vehicle_type"] in filters["vehicleType"]]
    motion = filters.get("motion")
    if motion:
        out = [t for t in out if t["motion"] in MOTION_QUERY.get(motion, (motion,))]
    return out


def f1(kept: set, relevant: set) -> float:
    if not kept and not relevant:
        return 1.0
    tp = len(kept & relevant)
    return 0.0 if tp == 0 else 2 * tp / (len(kept) + len(relevant))


def sweep(rows: list[dict]) -> list[dict]:
    """``rows``: per query {scores: {track: s}, relevant: set(track)} → per threshold mean F1 / kept / empty."""
    out = []
    for t in GRID:
        f1s, kept_share, empty = [], [], 0
        for r in rows:
            kept = {k for k, s in r["scores"].items() if s >= t}
            empty += not kept
            f1s.append(f1(kept, r["relevant"]) if kept else f1(set(r["scores"]), r["relevant"]))  # fallback = all candidates
            kept_share.append(len(kept) / max(len(r["scores"]), 1))
        out.append({"threshold": t, "mean_f1": float(np.mean(f1s)), "kept_share": float(np.mean(kept_share)),
                    "queries_empty": empty})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--api-url", default="http://localhost:8000/api")
    ap.add_argument("--ai-url", required=True)
    ap.add_argument("--current", type=float, default=0.18, help="threshold the run used (reported for comparison)")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)

    tracks = list(csv.DictReader((out / "db_tracks.csv").open(encoding="utf-8")))
    vectors = {}
    for line in (out / "reid_tracks.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        vectors[r["track_id"]] = np.asarray(r["vector"], dtype=np.float32)
    track_gt = {}
    for r in csv.DictReader((out / "track_gt_map.csv").open(encoding="utf-8")):
        track_gt[r["track"]] = (r["seq"], int(r["gt_id"])) if r["gt_id"] else None
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    vehicles = gt_vehicles(frames)
    needs = [n for n in yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["needs"]
             if n.get("relevant") and n["expected"].get("semantic")]

    rows = []
    with httpx.Client(base_url=args.api_url, timeout=120) as api, httpx.Client(base_url=args.ai_url, timeout=120) as ai:
        previous = api.get("/state").json()["search"].get("query", "")
        for need in needs:
            relevant_gt = relevant_set(need["relevant"], vehicles)
            for q in need["queries"]:
                parsed = run_query(api, q["text"], group=False)["parsed"] or {}
                text = parsed.get("semanticText")
                if not text:
                    rows.append({"need": need["id"], "lang": q["lang"], "query": q["text"], "semantic_text": None})
                    continue
                cand = [t for t in candidates(tracks, parsed.get("filters") or {}) if t["id"] in vectors]
                qv = np.asarray(ai.post("/v1/embed/text", json={"texts": [text]}).json()["vectors"][0], dtype=np.float32)
                qv /= np.linalg.norm(qv) or 1.0
                scores = {t["id"]: float(vectors[t["id"]] @ qv / (np.linalg.norm(vectors[t["id"]]) or 1.0)) for t in cand}
                seen, relevant = set(), set()
                for tid in sorted(scores, key=lambda k: -scores[k]):  # one relevant track per GT vehicle
                    g = track_gt.get(tid)
                    if g in relevant_gt and g not in seen:
                        seen.add(g)
                        relevant.add(tid)
                rows.append({"need": need["id"], "lang": q["lang"], "query": q["text"], "semantic_text": text,
                             "candidates": len(scores), "relevant": relevant, "scores": scores})
        api.post("/commands", json={"type": "search.update", "patch": {"query": previous}})

    used = [r for r in rows if r.get("scores")]
    curve = sweep(used)
    best = max(curve, key=lambda c: (round(c["mean_f1"], 6), -c["threshold"]))
    current = min(curve, key=lambda c: abs(c["threshold"] - args.current))
    all_scores = np.array([s for r in used for s in r["scores"].values()])
    rel_scores = np.array([r["scores"][k] for r in used for k in r["relevant"]])
    result = {
        "experiment": args.experiment, "ai_url": args.ai_url, "queries": len(rows), "queries_scored": len(used),
        "score_quantiles": {q: round(float(np.quantile(all_scores, q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if len(all_scores) else {},
        "relevant_score_quantiles": {q: round(float(np.quantile(rel_scores, q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if len(rel_scores) else {},
        "current": current, "best": best, "curve": curve,
        "per_query": [{k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items() if k != "scores"} for r in rows],
    }
    write_json(out / "semantic_calibration.json", result)
    print(f"{len(used)}/{len(rows)} queries with a semantic part; scores q05..q95 {result['score_quantiles']}")
    print(f"current t={current['threshold']}: F1 {current['mean_f1']:.3f} kept {current['kept_share']:.2f} empty {current['queries_empty']}")
    print(f"best    t={best['threshold']}: F1 {best['mean_f1']:.3f} kept {best['kept_share']:.2f} empty {best['queries_empty']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
