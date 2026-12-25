"""Retrieval and query-understanding quality through the real API, as the web UI does it:
POST /api/commands {"type": "search.update", "patch": {...}} → POST /api/commands {"type": "search.execute"} →
GET /api/state (search.parsed = intermediate representation, search.snapshotIds = ranked TrackRow ids, latencyMs).

Relevance comes from the UA-DETRAC ground truth: a returned track is relevant when export_tracks_mot.py mapped it to
a labelled vehicle (IoU ≥ 0.5 majority) that satisfies the need's criteria (type, camera, motion, time window). A
second track of an already found vehicle is not relevant again. Universe: vehicles visible in ≥ 1 sampled frame.

Each query runs with group=false (one result per track; primary numbers) and group=true (the UI default
"Gộp các khung hình gần nhau", which merges same-type/colour/motion results of a run within 24 s).

Usage (after export_tracks_mot.py):
  backend/.venv/Scripts/python.exe -X utf8 backend/scripts/eval/eval_search.py --experiment <id> [--repeat 3]
Note: the single-user search state of the stack is overwritten (history is not written); the previous query text
is put back at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402
import yaml  # noqa: E402

from eval_common import (  # noqa: E402
    DATA,
    SEQUENCES,
    VIDEO_FPS,
    experiment_dir,
    gt_motion,
    load_gt,
    log_command,
    mean,
    percentile,
    retrieval_metrics,
    write_json,
)

QUERIES = Path(__file__).resolve().parent / "queries.yaml"
SLOTS = ("intent", "vehicle_type", "cameras", "color", "motion", "activity", "time_range", "semantic")


def gt_vehicles(frames: dict) -> dict[tuple[str, int], dict]:
    """(seq, gt id) → {camera, type, motion, start, end} for the vehicles visible in ≥ 1 sampled frame."""
    manifest = {json.loads(l)["sequence"]: json.loads(l) for l in (DATA / "eval" / "manifest.eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    out = {}
    for seq, camera in SEQUENCES.items():
        gt = load_gt(seq)
        base = datetime.fromisoformat(manifest[seq]["recorded_at"])
        sampled = {f["gt_frame"] for f in frames[seq]}
        span: dict[int, list[int]] = {}
        cls: dict[int, str] = {}
        for num, boxes in gt.frames.items():
            for g in boxes:
                span.setdefault(g.gt_id, []).append(num)
                cls.setdefault(g.gt_id, g.cls)
        for gid, nums in span.items():
            if not sampled.intersection(nums):
                continue
            out[(seq, gid)] = {"camera": camera, "type": cls[gid], "motion": gt_motion(gt.speeds.get(gid, [])),
                               "start": base + timedelta(seconds=(min(nums) - 1) / VIDEO_FPS),
                               "end": base + timedelta(seconds=(max(nums) - 1) / VIDEO_FPS)}
    return out


def relevant_set(criteria: dict, vehicles: dict) -> set[tuple[str, int]]:
    window = [datetime.fromisoformat(v) for v in criteria["window"]] if criteria.get("window") else None
    return {key for key, v in vehicles.items()
            if v["type"] in criteria["types"] and v["camera"] in criteria["cameras"]
            and (not criteria.get("motions") or v["motion"] in criteria["motions"])
            and (window is None or (v["start"] <= window[1] and v["end"] >= window[0]))}


def instants(values: list[str] | None) -> list[str] | None:
    """Compare time ranges as instants: the parser may answer in UTC while the labels are written in +07:00."""
    return [datetime.fromisoformat(v).astimezone(timezone.utc).isoformat() for v in values] if values else None


def normalise_parsed(parsed: dict | None) -> dict:
    f = (parsed or {}).get("filters") or {}
    return {"intent": (parsed or {}).get("intent"), "vehicle_type": sorted(f.get("vehicleType") or []),
            "cameras": sorted(f.get("cameras") or []), "color": sorted(f.get("color") or []),
            "motion": f.get("motion"), "activity": f.get("activity"),
            "time_range": instants(f.get("timeRange")),
            "semantic": bool((parsed or {}).get("semanticText"))}


def normalise_expected(e: dict) -> dict:
    return {**{k: e.get(k) for k in SLOTS}, "vehicle_type": sorted(e.get("vehicle_type") or []),
            "cameras": sorted(e.get("cameras") or []), "color": sorted(e.get("color") or []),
            "time_range": instants(e.get("time_range"))}


def run_query(client: httpx.Client, text: str, group: bool) -> dict:
    patch = {"mode": "text", "query": text, "camera": "all", "date": "", "start": "", "end": "", "sort": "relevance", "group": group,
             "imageName": "", "referenceId": None}
    client.post("/commands", json={"type": "search.update", "patch": patch}).raise_for_status()
    started = time.perf_counter()
    client.post("/commands", json={"type": "search.execute", "history": False}).raise_for_status()
    client_ms = (time.perf_counter() - started) * 1000
    search = client.get("/state").json()["search"]
    return {"parsed": search.get("parsed"), "ids": search.get("snapshotIds") or [], "server_ms": search.get("latencyMs"),
            "client_ms": client_ms, "total": (search.get("stats") or {}).get("total")}


METRICS = ("p@5", "p@10", "p@20", "r@5", "r@10", "r@20", "ap", "rr")


def by_language(part: list[dict]) -> dict:
    by_lang = {}
    for lang in ("vi", "vi_nodiac", "en", "all"):
        sub = [r for r in part if lang == "all" or r["lang"] == lang]
        scored = [r for r in sub if r.get("relevant")]  # at least one relevant GT vehicle
        counted = [r for r in sub if r.get("count_abs_error") is not None]
        by_lang[lang] = {"queries": len(sub), "scored_retrieval": len(scored),
                         **{m: mean(r.get(m) for r in scored) for m in METRICS},
                         "count_queries": len(counted), "count_mae": mean(r["count_abs_error"] for r in counted),
                         "intent_acc": mean(r["ok_intent"] for r in sub),
                         **{f"slot_acc_{s}": mean(r[f"ok_{s}"] for r in sub) for s in SLOTS if s != "intent"},
                         "all_slots_acc": mean(r["ok_all_slots"] for r in sub)}
    return by_lang


def summarize(rows: list[dict], latencies: dict[bool, list[float]], repeat: int) -> dict:
    sets = sorted({r.get("set") or "core" for r in rows})
    summary = {"queries": len({(r["need"], r["lang"]) for r in rows}), "repeat": repeat, "sets": sets, "by_group": {}}
    for group in (False, True):
        part = [r for r in rows if r["group"] == group]
        values = latencies.get(group, [])
        summary["by_group"]["group=true" if group else "group=false"] = {
            "by_lang": by_language(part),
            "by_set": {name: by_language([r for r in part if (r.get("set") or "core") == name]) for name in sets},
            "server_latency_ms": {"n": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95)}}
    unscorable = sorted({r["need"] for r in rows if r.get("relevant") in (0, None) and r.get("returned") is not None})
    summary["unscorable_needs"] = unscorable
    summary["notes"] = ["P@k/R@k/AP/RR averaged over queries with ≥ 1 relevant GT vehicle; mAP = mean AP, MRR = mean RR",
                        f"needs with relevance criteria but no matching GT vehicle (not scored): {unscorable}",
                        "relevant: null needs (people, colour) are scored for query understanding only",
                        "count_mae: |stats.total − number of relevant GT vehicles| for intent=count",
                        "server latency = search.latencyMs (prepare/execute through ranking), every repetition counted",
                        "labels written by Claude from the meaning of each query, not reviewed yet"]
    return summary


def report(out: Path, summary: dict) -> None:
    write_json(out / "search.json", summary)
    f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    for g, part in summary["by_group"].items():
        for name, block in [("all", part["by_lang"]), *part.get("by_set", {}).items()]:
            m = block["all"]
            print(f"{g:<12} set={name:<9} n={m['scored_retrieval']} P@10={f(m['p@10'])} R@10={f(m['r@10'])} mAP={f(m['ap'])} "
                  f"MRR={f(m['rr'])} all-slots={f(m['all_slots_acc'])}")
        for lang, m in part["by_lang"].items():
            print(f"{g:<12} {lang:<10} n={m['scored_retrieval']} P@10={f(m['p@10'])} R@10={f(m['r@10'])} mAP={f(m['ap'])} "
                  f"MRR={f(m['rr'])} countMAE={f(m['count_mae'])} intent={f(m['intent_acc'])} all-slots={f(m['all_slots_acc'])}")
        print(f"{g:<12} latency p50={part['server_latency_ms']['p50']} p95={part['server_latency_ms']['p95']} ms")


def read_rows(path: Path) -> list[dict]:
    """search_queries.csv back to typed rows (for --resummarize)."""
    out = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {}
            for k, v in r.items():
                if v in ("True", "False"):
                    row[k] = v == "True"
                elif v == "":
                    row[k] = None
                elif k in ("need", "set", "lang", "query", "parsed"):
                    row[k] = v
                else:
                    try:
                        row[k] = int(v)
                    except ValueError:
                        row[k] = float(v)
            out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--api", default="http://localhost:8000/api")
    ap.add_argument("--repeat", type=int, default=3, help="executions per query and grouping, for latency percentiles")
    ap.add_argument("--queries", type=Path, default=QUERIES)
    ap.add_argument("--resummarize", action="store_true",
                    help="recompute search.json from search_queries.csv + search_latency.json (no API call)")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)
    if args.resummarize:
        rows = read_rows(out / "search_queries.csv")
        lat_path = out / "search_latency.json"
        if lat_path.exists():
            lat = json.loads(lat_path.read_text(encoding="utf-8"))
            latencies, repeat = {False: lat["server_ms"]["group=false"], True: lat["server_ms"]["group=true"]}, lat["repeat"]
            summary = summarize(rows, latencies, repeat)
        else:  # first runs kept only the aggregated latency block: carry it over unchanged
            old = json.loads((out / "search.json").read_text(encoding="utf-8"))
            summary = summarize(rows, {}, old["repeat"])
            for g in summary["by_group"]:
                summary["by_group"][g]["server_latency_ms"] = old["by_group"][g]["server_latency_ms"]
            summary["notes"].append("latency block carried over from the API run (raw values were not stored then)")
        report(out, summary)
        return 0
    spec = yaml.safe_load(args.queries.read_text(encoding="utf-8"))
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    vehicles = gt_vehicles(frames)
    track_gt = {}
    with (out / "track_gt_map.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            track_gt[r["track"]] = (r["seq"], int(r["gt_id"])) if r["gt_id"] else None

    rows, latencies = [], {False: [], True: []}
    with httpx.Client(base_url=args.api.rstrip("/"), timeout=120) as client:
        previous = client.get("/state").json()["search"].get("query", "")
        try:
            for need in spec["needs"]:
                relevant = relevant_set(need["relevant"], vehicles) if need.get("relevant") else None
                expected = normalise_expected(need["expected"])
                for q in need["queries"]:
                    for group in (False, True):
                        runs = [run_query(client, q["text"], group) for _ in range(args.repeat)]
                        latencies[group].extend(r["server_ms"] for r in runs if r["server_ms"] is not None)
                        last = runs[-1]
                        got = normalise_parsed(last["parsed"])
                        row = {"need": need["id"], "set": need.get("set", "core"), "lang": q["lang"], "query": q["text"],
                               "group": group,
                               "returned_total": last["total"], "server_ms_p50": percentile([r["server_ms"] for r in runs], .5),
                               "client_ms_p50": percentile([r["client_ms"] for r in runs], .5),
                               "ids_stable": all(r["ids"] == last["ids"] for r in runs)}
                        for slot in SLOTS:
                            row[f"ok_{slot}"] = got[slot] == expected[slot]
                        row["ok_all_slots"] = all(row[f"ok_{s}"] for s in SLOTS)
                        row["parsed"] = json.dumps(got, ensure_ascii=False)
                        if relevant is not None:
                            ranked = [track_gt.get(i) for i in last["ids"]]
                            metrics = retrieval_metrics([g if g in relevant else None for g in ranked], len(relevant))
                            row.update(metrics)
                            if need["expected"]["intent"] == "count":
                                row["count_abs_error"] = abs((last["total"] or 0) - len(relevant))
                        rows.append(row)
        finally:
            client.post("/commands", json={"type": "search.update", "patch": {"query": previous}})

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("need", "lang", "query", "group"), k))
    with (out / "search_queries.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_json(out / "search_latency.json", {"repeat": args.repeat, "server_ms": {"group=false": latencies[False],
                                                                                "group=true": latencies[True]}})
    report(out, summarize(rows, {g: latencies[g] for g in (False, True)}, args.repeat))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
