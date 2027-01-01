"""Prediction counts and process timings without access to ground truth."""
import argparse
import json
from pathlib import Path
from statistics import median


def count(items, key):
    n = sum(item.get(key) not in (None, "", "unknown") for item in items)
    return dict(predicted=n, total=len(items), fraction=n/len(items) if items else None)


def predictions(tracks):
    vehicles = [t for t in tracks if t["vehicleType"] != "person"]
    attrs = [t["attributes"] or {} for t in vehicles if t["vehicleType"] in ("motorcycle", "bicycle", "other")]
    people = [p for a in attrs for p in a.get("people", [])]
    helmets = [p for p in people if p.get("helmetStatus") == "helmet"]
    return dict(totalTracks=len(tracks), vehicleTracks=len(vehicles),
                byVehicle={k: count(vehicles, k) for k in ("color", "direction", "motion")},
                riderCount=count(attrs, "count"),
                byPerson={k: count(people, k) for k in ("role", "shirtColor", "helmetStatus")},
                helmetColor=count(helmets, "helmetColor"))


def timings(run):
    return {k: median(t[k] for t in run["trials"])
            for k in ("seconds", "cpuSeconds", "cpuPercent", "peakRSSMiB", "fps", "frames")}


def compare(before, after):
    for field in ("videos", "fps", "device", "encoder", "textEncoder", "colors"):
        if before[field] != after[field]:
            raise ValueError(f"Different {field}")
    if len({t["frames"] for run in (before, after) for t in run["trials"]}) != 1:
        raise ValueError("Different number of frames")
    baseline, current = timings(before), timings(after)
    return dict(before=baseline, after=current,
                deltaPercent={k: 100*(v/baseline[k]-1) if baseline[k] else None for k, v in current.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--regions", type=Path)
    args = parser.parse_args()
    run = json.loads((args.predictions/"run.json").read_bytes())
    records = json.loads((args.predictions/"tracks.json").read_bytes())
    result = dict(rawPredictions=predictions(records), median=timings(run))
    if args.before:
        result["comparison"] = compare(json.loads((args.before/"run.json").read_bytes()), run)
    if args.regions:
        crops = list(json.loads(args.regions.read_bytes()).values())
        result["referenceBoxes"] = {k: count(crops, k) for k in ("clip", "hsv", "grabcut_clip")}
    print(json.dumps(result, indent=2, allow_nan=False))
