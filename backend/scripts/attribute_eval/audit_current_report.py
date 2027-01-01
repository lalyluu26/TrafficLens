"""Independently verify arithmetic, source geometry and frozen code of one report."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3


def overlap(a, b):
    width = max(0., min(a[2], b[2])-max(a[0], b[0]))
    height = max(0., min(a[3], b[3])-max(a[1], b[1]))
    intersection = width*height
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--report-folder", default="official-report")
    args = parser.parse_args()
    folder = args.session.resolve()
    output = folder / args.report_folder
    report = json.loads((output / "report.json").read_bytes())
    batch_path = Path(report["evaluationRepair"]["matchingBatch"]) if "evaluationRepair" in report else folder / "inputs/batch.json"
    batch = json.loads(batch_path.read_bytes())
    tracks = json.loads((folder / "predictions/tracks.json").read_bytes())
    with (folder / "final-export/final_annotations.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    samples = {s["sample_id"]: s for s in batch["samples"]}
    videos = {v["video_id"]: v for v in batch["videos"]}
    by_id = {t["id"]: t for t in tracks}
    mapping = report["mapping"]
    assert len(by_id) == len(tracks)
    assert len(mapping) == len(set(mapping.values())) == report["matched"]
    assert len(rows) == report["samples"]
    assert set(report["run"]["completedVideos"]) == set(videos)
    for track in tracks:
        video = videos[track["video"]]
        rate = video.get("fps") or 25
        for offset, *box in track["boxes"]:
            assert len(box) == 4 and all(0 <= x <= 1 for x in box)
            assert 1+offset*rate/1000 <= video["frames"]+.5
    for field, predicted in [("vehicle_type", "vehicleType"), ("color", "color"), ("direction", "direction")]:
        valid = [r for r in rows if r[field] not in ("", "unknown")]
        correct = covered = 0
        for row in valid:
            track = by_id.get(mapping.get(row["sample_id"]))
            value = track.get(predicted) if track else None
            if field == "direction" and track and track.get("motion") == "stopped":
                value = "stopped"
            covered += value not in (None, "", "unknown")
            correct += value == row[field]
        actual = report["attributes"][field]
        assert actual["valid"] == len(valid)
        assert abs(actual["accuracy"]-correct/len(valid)) < 1e-12
        assert abs(actual["coverage"]-covered/len(valid)) < 1e-12
    details = []
    for row in rows:
        sample, video = samples[row["sample_id"]], videos[row["video_id"]]
        rate = video.get("fps") or 25
        assert abs(float(row["timestamp"])-(int(row["frame_id"])-1)/rate) < .05
        refs = {v["frame_id"]: v["bbox"] for v in sample["views"]}
        refs.update({int(k): b for k, b in sample.get("track_frames", {}).items()})
        refs[int(row["frame_id"])] = json.loads(row["bbox"])
        best, assigned = 0., 0.
        for track in tracks:
            if track["video"] != row["video_id"]:
                continue
            for offset, *box in track["boxes"]:
                frame = 1+offset*rate/1000
                nearest = min(refs, key=lambda f: abs(f-frame))
                if abs(nearest-frame) > rate/(2*report["run"]["fps"])+.5:
                    continue
                pixel_box = [v*s for v, s in zip(box, [video["width"], video["height"]]*2)]
                value = overlap(pixel_box, refs[nearest])
                best = max(best, value)
                if track["id"] == mapping.get(row["sample_id"]):
                    assigned = max(assigned, value)
        matched = row["sample_id"] in mapping
        assert not matched or assigned >= .5-1e-9
        details.append(dict(sample_id=row["sample_id"], video_id=row["video_id"], frame_id=row["frame_id"],
                            matched=matched, assignedTrack=mapping.get(row["sample_id"], ""), bestIoU=best, assignedIoU=assigned,
                            status="matched" if matched else "one_to_one_conflict" if best >= .5 else "no_overlap_at_frozen_reference_times"))
    with (output / "matching-audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    per_video = []
    for video in videos:
        selected = [r for r in details if r["video_id"] == video]
        per_video.append(dict(video_id=video, valid=len(selected), matched=sum(r["matched"] for r in selected),
                              predictedTracks=sum(t["video"] == video for t in tracks)))
    with (output / "by-video.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_video[0]))
        writer.writeheader()
        writer.writerows(per_video)
    original = json.loads((folder / "preparation.json").read_bytes())
    checked = 0
    for relative, digest in original["sourceHashes"].items():
        if not relative.startswith(("backend/trafficlens/", "backend/scripts/aifix/aifix_overlay/", "backend/scripts/dualbranch/dualbranch_overlay/")):
            continue
        snapshot = folder / "snapshot" / relative.removeprefix("backend/")
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest, relative
        checked += 1
    valid_queries = [v for v in report["search"]["queries"].values() if v["relevant"]]
    for metric, name in [("p@5", "Precision@5"), ("r@5", "Recall@5"), ("rr", "MRR")]:
        assert abs(report["search"]["summary"][name]-sum(q[metric] for q in valid_queries)/len(valid_queries)) < 1e-12
    with sqlite3.connect((folder / "review.sqlite").as_uri()+"?mode=ro", uri=True) as source:
        with sqlite3.connect(output / "reviewed-labels.sqlite") as target:
            source.backup(target)
    verification = dict(passed=True, checkedFrozenCodeFiles=checked, samples=len(rows), matched=len(mapping),
                        unmatchedReasons=dict(Counter(r["status"] for r in details if not r["matched"])),
                        note="Unmatched is a failure to align under the frozen time/IoU protocol; it does not prove a detector miss.",
                        inputHashes={str(p.relative_to(folder)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for base in (folder / "final-export", folder / "predictions") for p in base.glob("*.json" if base.name == "predictions" else "*.csv")})
    (output / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in verification.items() if k != "inputHashes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
