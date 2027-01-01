"""Score immutable predictions against adjudicated labels. No production services."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/aifix"), str(ROOT / "scripts/eval")]
from trafficlens.db.models import TrackRow
from trafficlens.db.session import Database
from trafficlens.repositories.riders import columns, replace_people
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.nlq.parser import RuleBasedParser
from trafficlens.domain.vocabulary import MOTION_QUERY
from trafficlens.services.results import default_score
from aifix_overlay import others, questions, patches
from eval_common import retrieval_metrics, iou


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def labels(directory, batch):
    rows = read_csv(directory / "final_annotations.csv")
    samples = {s["sample_id"]: s for s in batch["samples"]}
    if not rows:
        raise ValueError("Chưa có nhãn cuối. Hoàn thành A, B và phân xử rồi xuất lại CSV.")
    # Final export omits rejected and unresolved samples. Reconstruct the expected IDs.
    originals = {}
    for who in ("A", "B"):
        data = read_csv(directory / f"annotations_{who}.csv")
        if len(data) != len(samples) or {r["sample_id"] for r in data} != samples.keys() or any(
                r["status"] not in ("done", "rejected") for r in data):
            raise ValueError("Lô chưa hoàn thành hoặc không khớp.")
        originals[who] = {r["sample_id"]: r for r in data}
    decisions = {r["sample_id"]: r for r in read_csv(directory / "adjudication.csv")}
    expected = set()
    for sid in samples:
        a, b = originals["A"][sid], originals["B"][sid]
        changed = any(a[k] != b[k] for k in a if k != "annotator")
        if changed and sid not in decisions:
            raise ValueError(f"Chưa phân xử {sid}")
        if (decisions[sid] if changed else a)["status"] == "done":
            expected.add(sid)
    if len(rows) != len(expected) or {r["sample_id"] for r in rows} != expected:
        raise ValueError("Nhãn cuối thiếu hoặc trùng mẫu.")
    for r in rows:
        sample = samples[r["sample_id"]]
        if r["status"] != "done" or any(str(sample[k]) != r[k] for k in ("video_id", "frame_id", "track_id", "timestamp")):
            raise ValueError("Sai nguồn hoặc mốc thời gian.")
        r["bbox"] = json.loads(r["bbox"])
    return rows


def match(rows, batch, tracks, fps):
    """Greedy one-to-one by box overlap, never by class, predicted colour or track number."""
    samples = {s["sample_id"]: s for s in batch["samples"]}
    videos = {v["video_id"]: v for v in batch["videos"]}
    grouped = defaultdict(list)
    for t in tracks:
        grouped[t["video"]].append(t)
    edges = []
    for r in rows:
        sid, video = r["sample_id"], r["video_id"]
        s, v = samples[sid], videos[video]
        rate = v.get("fps") or 25
        refs = {p["frame_id"]: p["bbox"] for p in s["views"]}
        refs.update({int(k): b for k, b in s.get("track_frames", {}).items()})
        # Corrected boxes overrule the preparation tool at the adjudicated frame.
        refs[int(r["frame_id"])] = r["bbox"]
        scale = np.array([v["width"], v["height"]] * 2)
        for t in grouped[video]:
            overlaps = []
            for offset, *box in t["boxes"]:
                frame = 1 + offset * rate / 1000
                nearest = min(refs, key=lambda f: abs(f-frame))
                if abs(nearest-frame) <= rate / (2*fps) + .5:
                    overlaps.append(iou(box, np.asarray(refs[nearest]) / scale))
            if overlaps and max(overlaps) >= .5:
                edges.append((max(overlaps), mean(overlaps), sid, t["id"]))
    used, mapping = set(), {}
    for _, _, sid, tid in sorted(edges, reverse=True):
        if tid not in used and sid not in mapping:
            mapping[sid] = tid
            used.add(tid)
    return mapping


def div(n, d):
    return n / d if d else None


def metrics(pairs):
    pairs = [(str(a), str(p or "unknown")) for a, p in pairs if a not in (None, "", "unknown")]
    n = len(pairs)
    confusion = defaultdict(Counter)
    for a, p in pairs:
        confusion[a][p] += 1
    correct = sum(a == p for a, p in pairs)
    missing = sum(p == "missed" for _, p in pairs)
    unknown = sum(p == "unknown" for _, p in pairs)
    classes = {}
    for c in sorted(confusion):
        tp = confusion[c][c]
        found = sum(p == c for _, p in pairs)
        support = sum(confusion[c].values())
        classes[c] = dict(support=support, precision=div(tp, found) or 0., recall=tp/support, f1=2*tp/(support+found))
    result = dict(valid=n, accuracy=div(correct, n), coverage=div(n-unknown-missing, n),
                  accuracyCovered=div(correct, n-unknown-missing), unknownRate=div(unknown, n),
                  missed=missing, confusion=dict(confusion), classes=classes)
    for name in ("precision", "recall", "f1"):
        result[name] = div(sum(c[name] for c in classes.values()), len(classes))
        result["weighted_"+name] = div(sum(c[name]*c["support"] for c in classes.values()), n)
    return result


def attributes(rows, by_id, mapping, colors):
    pairs = defaultdict(list)
    for r in rows:
        t = by_id.get(mapping.get(r["sample_id"]))
        def add(key, actual, predicted):
            pairs[key].append((actual, predicted if t else "missed"))
        obj = t or {}
        attrs = obj.get("attributes") or {}
        add("vehicle_type", r["vehicle_type"], obj.get("vehicleType"))
        add("color", r["color"], obj.get("color"))
        if colors:
            for mode in ("clip", "hsv", "grabcut_clip"):
                add("color_"+mode, r["color"], obj.get("colors", {}).get(mode))
        direction = "stopped" if obj.get("motion") == "stopped" else obj.get("direction")
        add("direction", r["direction"], direction)
        def motion(value):
            return value if value in ("stopped", "unknown", None, "") else "moving"
        add("motion", motion(r["direction"]), motion(direction) if obj.get("motion") == "stop_go" else obj.get("motion"))
        add("riders", r["riders"], attrs.get("count"))
        people = {p.get("riderIndex"): p for p in attrs.get("people", [])}
        for index in range(1, 7):
            suffix = "" if index == 1 else f"_{index}"
            person = people.get(index, {})
            helmet = r.get("helmet_color"+suffix, "")
            status = helmet if helmet in ("", "unknown", "no_helmet") else "helmet"
            for key, actual, predicted in [
                ("shirt_color", r.get("shirt_color"+suffix), person.get("shirtColor")),
                ("helmet_status", status, person.get("helmetStatus")),
                ("helmet_color", helmet if status == "helmet" else None, person.get("helmetColor")),
            ]:
                add(key, actual, predicted)
                add(f"{key}_person_{index}", actual, predicted)
    return {name: metrics(values) for name, values in pairs.items()}


def region_metrics(rows, predictions):
    if any(r["sample_id"] not in predictions for r in rows):
        raise ValueError("Incomplete reference box predictions")
    return {mode: metrics([(r["color"], predictions[r["sample_id"]][mode]) for r in rows])
            for mode in ("clip", "hsv", "grabcut_clip")}


def relevance(row, expected, *, possible=False):
    """Ground truth is read only in the scorer. Bind each requested person once."""
    def check(value, options):
        if possible and value in (None, "", "unknown"):
            return True
        return value in (options if isinstance(options, list) else [str(options)])
    if any(not check(row[key], val) for key, val in expected.items() if key != "people"):
        return False

    def satisfies(slot, spec):
        if spec.get("role") and spec["role"] != ("driver" if slot == 1 else "passenger"):
            return False
        suffix = "" if slot == 1 else f"_{slot}"
        helmet = row.get("helmet_color"+suffix)
        fields = dict(index=str(slot), shirt_color=row.get("shirt_color"+suffix),
                      helmet_color=helmet, helmet_status=helmet if helmet in ("unknown", "", "no_helmet", None) else "helmet")
        present = any(fields[k] for k in ("shirt_color", "helmet_color"))
        if row.get("riders", "").isdigit():
            present = slot <= int(row["riders"])
        elif possible and row.get("vehicle_type") in ("motorcycle", "bicycle", "other", "unknown"):
            present = True
        return present and all(
            check(fields[k], v) for k, v in spec.items() if k != "role")

    def bind(rules, remaining):
        return not rules or any(satisfies(i, rules[0]) and bind(rules[1:], remaining-{i}) for i in remaining)
    return bind(expected.get("people", []), set(range(1, 7)))


@lru_cache(maxsize=1)
def install_parser():
    others.install_other_vehicle_words()
    questions.install_people_words()
    patches.install_stopwords("con")


def rank(tracks, queries, texts):
    """Identical candidate corpus for all runs. Use SQL on predictions only."""
    db = Database("sqlite://")
    db.create_schema()
    install_parser()
    now = datetime(2000, 1, 1, tzinfo=timezone.utc)
    result = {}
    with db.session() as session:
        for i, t in enumerate(tracks):
            attrs = t["attributes"]
            session.add(TrackRow(id=t["id"], track_no=i, vehicle_type=t["vehicleType"], color=t["color"],
                                 vehicle_conf=t["confidence"], quality=t["quality"], color_conf=t.get("colorConf", 0),
                                 run_id=t["video"], camera_id=t["video"], source_id=t["video"],
                                 motion=t["motion"], direction=t["direction"], first_offset_ms=0, best_offset_ms=0,
                                 last_offset_ms=0, first_time=now, last_time=now, best_time=now, created_at=now,
                                 **columns(attrs)))
            replace_people(session, t["id"], attrs)
        for q in queries:
            text = q["text"]
            sims = {t["id"]: float(np.dot(t["embedding"], texts[text])) for t in tracks}
            rankings = {"E1": sorted(sims, key=lambda i: (-sims[i], i))}
            for mode in ("E2", "E3", "E4"):
                parsed = RuleBasedParser({}, [], extended=mode != "E3").parse(text, now)
                f = parsed.filters
                if f.time_range or f.cameras or f.plate or f.activity or parsed.notes:
                    raise ValueError("This corpus has no absolute event clock, camera aliases, plates or activity labels")
                matches = TrackRepository(session).query(TrackQuery(
                    vehicle_types=f.vehicle_type, colors=f.color, direction=f.direction,
                    motions=list(MOTION_QUERY.get(f.motion, ())), rider_count=f.rider_count, riders=f.riders, limit=None))
                scores = {t.id: default_score(t) for t in matches}
                if mode != "E2":
                    scores = {i: sims[i] for i in scores}
                rankings[mode] = sorted(scores, key=lambda i: (-scores[i], i))
            result[q["id"]] = rankings
    return result


def retrieval(rows, mapping, queries, rankings):
    aligned = {v: k for k, v in mapping.items()}
    details = {}
    for q in queries:
        relevant = set(q["relevant_ids"]) if "relevant_ids" in q else {
            r["sample_id"] for r in rows if relevance(r, q["expected"])}
        uncertain = set() if "relevant_ids" in q else {
            r["sample_id"] for r in rows if r["sample_id"] not in relevant
            and relevance(r, q["expected"], possible=True)}
        if not relevant <= {r["sample_id"] for r in rows}:
            raise ValueError(f"Unknown sample in {q['id']}")
        scores = {}
        for name, ranked in rankings[q["id"]].items():
            # No GT-based prefilter: predictions outside the judged sample pool are
            # ignored only at scoring time, with their count reported separately.
            judged = [aligned[i] if aligned[i] in relevant else None for i in ranked
                      if i in aligned and aligned[i] not in uncertain]
            scores[name] = retrieval_metrics(judged, len(relevant), ks=(5, 10))
            scores[name]["unjudged"] = len(ranked) - len(judged)
            scores[name]["incompleteLabels"] = len(uncertain)
        details[q["id"]] = scores
    summary = {}
    for mode in ("E1", "E2", "E3", "E4"):
        valid = [scores[mode] for scores in details.values() if scores[mode]["relevant"]]
        summary[mode] = {"valid": len(valid)}
        for key in ("p@5", "p@10", "r@5", "r@10", "ap", "rr"):
            summary[mode][{"ap": "mAP", "rr": "MRR"}.get(key, key)] = mean(s[key] for s in valid) if valid else None
    return dict(summary=summary, queries=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--regions", type=Path, help="Optional separate reference box colour experiment")
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads((args.predictions / "run.json").read_text())
    tracks = json.loads((args.predictions / "tracks.json").read_text())
    if args.queries:
        queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))["queries"]
        if len({q["id"] for q in queries}) != len(queries):
            parser.error("Duplicate query ID")
        texts = json.loads((args.predictions / "texts.json").read_text())
        rankings = rank(tracks, queries, texts)
    batch = json.loads(args.batch.read_bytes())
    try:
        rows = labels(args.export, batch)
    except ValueError as exc:
        parser.error(str(exc))
    if set(run["videos"]) != {v["video_id"] for v in batch["videos"]}:
        parser.error("Incomplete prediction corpus")
    by_id = {t["id"]: t for t in tracks}
    if len(by_id) != len(tracks):
        parser.error("Duplicate prediction ID")
    mapping = match(rows, batch, tracks, run["fps"])
    report = dict(run=run, samples=len(rows), matched=len(mapping), mapping=mapping,
                  attributes=attributes(rows, by_id, mapping, run["colors"]))
    if args.regions:
        report["referenceBoxColors"] = region_metrics(rows, json.loads(args.regions.read_bytes()))
    if args.queries:
        report["search"] = retrieval(rows, mapping, queries, rankings)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
