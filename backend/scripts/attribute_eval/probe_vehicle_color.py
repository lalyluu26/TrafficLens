\""Development-only leave-one-video-out probe of vehicle paint classification."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def crop_features(image, coords):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.rint(np.array(coords) * [w,h,w,h]).astype(int)
    crop = image[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 12:
        return None
    patch = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(float)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    features = []
    for region in (np.s_[4:42, 5:43], np.s_[5:23, 8:40], np.s_[23:39, 5:43]):
        light, a, b = np.moveaxis(lab[region], -1, 0)
        hue, saturation, value = np.moveaxis(hsv[region], -1, 0)
        # Summarize the distribution, without assigning fixed paint labels to brightness bands.
        for channel in (light, a, b, saturation):
            features.extend(np.percentile(channel, [15, 50, 75, 90]))
        bright = (saturation >= 65) & (value >= 55)
        features.extend(np.histogram(hue[bright], bins=12, range=(0,180))[0] / hue.size)
    return np.asarray(features)


def collect(tracks, videos, images):
    requests = {}
    for tid, track in tracks.items():
        vid = track["video"]
        rate = videos[vid].get("fps") or 25
        boxes = track["boxes"]
        # Sample different stages of the trajectory and prefer a larger visible box in each.
        for part in np.array_split(np.asarray(boxes), min(5, len(boxes))):
            ms, *box = max(part, key=lambda b: (b[3]-b[1])*(b[4]-b[2]))
            frame = 1+round(ms*rate/1000)
            requests.setdefault((vid,frame), []).append((tid,box))
    values = {}
    for (vid,frame), items in sorted(requests.items()):
        path = images / vid / f"img{frame:05d}.jpg"
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        for tid,box in items:
            features = crop_features(image, box)
            if features is not None:
                values.setdefault(tid, []).append(features)
    return {tid: np.median(x, axis=0) for tid,x in values.items()}


def classify(train, test, features, tracks, mapping):
    def ids(rows):
        return [mapping[r["sample_id"]] for r in rows]
    tr, te = ids(train), ids(test)
    def prepare(x, standardize):
        centered = x - x[:len(tr)].mean(axis=0)
        if standardize:
            centered /= np.maximum(x[:len(tr)].std(axis=0), 1e-5)
            centered = np.clip(centered, -3, 3)
        return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    clip = prepare(np.array([tracks[i]["embedding"] for i in tr+te]), False)
    paint = prepare(np.array([features[i] for i in tr+te]), True)
    x = np.hstack((clip, paint)) / np.sqrt(2)
    classes = sorted({r["color"] for r in train})
    y = np.array([[float(r["color"] == c) for c in classes] for r in train])
    # Ridge regression in the sample space. All normalization and fitting use training videos only.
    a, b = x[:len(tr)], x[len(tr):]
    weights = np.linalg.solve(a @ a.T + np.eye(len(a)), y)
    scores = b @ a.T @ weights
    return {i: classes[j] for i,j in zip(te, scores.argmax(axis=1), strict=True)}


def summarize(rows, key):
    correct = sum(r[key] == r["actual"] for r in rows)
    covered = sum(bool(r[key]) for r in rows)
    counts = Counter(r["actual"] for r in rows)
    hits = Counter(r["actual"] for r in rows if r["actual"] == r[key])
    return dict(valid=len(rows), correct=correct, covered=covered, accuracy=correct/len(rows),
                accuracyCovered=correct/covered if covered else None,
                macroRecall=float(np.mean([hits[c]/n for c,n in counts.items()])),
                byColor={c: [hits[c],n] for c,n in sorted(counts.items())})


def check_remaining(dev_rows, rows, tracks, mapping, videos, images):
    """Fit once on the fixed development videos. Route by predicted vehicle type."""
    eligible_types = {"car", "truck", "bus"}
    features = collect({mapping[r["sample_id"]]:tracks[mapping[r["sample_id"]]] for r in dev_rows + rows
                        if r["sample_id"] in mapping}, videos, images)
    train = [r for r in dev_rows if mapping.get(r["sample_id"]) in features]
    test = [r for r in rows if mapping.get(r["sample_id"]) in features
            and tracks[mapping[r["sample_id"]]]["vehicleType"] in eligible_types]
    new = classify(train, test, features, tracks, mapping)
    details = []
    for r in rows:
        tid = mapping.get(r["sample_id"])
        old = tracks[tid]["color"] if tid else None
        details.append(dict(video=r["video_id"], sample=r["sample_id"], actual=r["color"], current=old,
                            probe=new.get(tid,old), inferred=tid in new))
    return details, dict(train=len(train), test=len(rows), inferred=len(test),
                         routing=sorted(eligible_types), fitVideos=sorted({r["video_id"] for r in train}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remaining", action="store_true", help="Hold the remaining videos out of fitting")
    args = parser.parse_args()
    dev, full = args.dev, args.full
    audit = json.loads((full/"official-report/verification.json").read_bytes())
    assert audit["passed"]
    labels = "final-export/final_annotations.csv"
    for name in (labels, "predictions/tracks.json"):
        assert hashlib.sha256((full/name).read_bytes()).hexdigest() == audit["inputHashes"][name]
    assert (dev/labels).read_bytes() == (full/labels).read_bytes()
    report = json.loads((full/"official-report/report.json").read_bytes())
    mapping = report["mapping"]
    original = {t["id"]:t for t in json.loads((full/"predictions/tracks.json").read_bytes())}
    run = json.loads((dev/"predictions/run.json").read_bytes())
    assert run["status"] == "complete" and len(run["videos"]) == 4
    videos = {v["video_id"]:v for v in json.loads((dev/"inputs/batch.json").read_bytes())["videos"]
              if v["video_id"] in run["videos"]}
    tracks = {t["id"]:t for t in json.loads((dev/"predictions/tracks.json").read_bytes())}
    # Reuse geometry only after proving that every dev trajectory has the same ID and boxes.
    assert {k:v["boxes"] for k,v in original.items() if v["video"] in videos} == {k:v["boxes"] for k,v in tracks.items()}
    with (dev/labels).open(encoding="utf-8-sig",newline="") as f:
        valid = [r for r in csv.DictReader(f) if r["color"] not in ("","unknown")]
    rows = [r for r in valid if r["video_id"] in videos]
    if args.remaining:
        others = [r for r in valid if r["video_id"] not in videos]
        assert not {r["video_id"] for r in rows}.intersection(r["video_id"] for r in others)
        all_videos = {v["video_id"]:v for v in json.loads((full/"inputs/batch.json").read_bytes())["videos"]}
        details, split = check_remaining(rows, others, original, mapping, all_videos, args.images)
        save(args.out, details, others, split)
        return
    features = collect({mapping[r["sample_id"]]:tracks[mapping[r["sample_id"]]] for r in rows
                        if r["sample_id"] in mapping}, videos, args.images)
    details, folds = [], {}
    for vid in videos:
        test = [r for r in rows if r["video_id"] == vid]
        train = [r for r in rows if r["video_id"] != vid and mapping.get(r["sample_id"]) in features]
        eligible = [r for r in test if mapping.get(r["sample_id"]) in features]
        predictions = classify(train, eligible, features, tracks, mapping)
        for r in test:
            tid = mapping.get(r["sample_id"])
            old = tracks[tid]["color"] if tid else None
            details.append(dict(video=vid, sample=r["sample_id"], actual=r["color"], current=old,
                                probe=predictions.get(tid,old), inferred=tid in predictions))
        folds[vid] = dict(train=len(train), test=len(test), inferred=len(eligible),
                          **{k:summarize(details[-len(test):],k)["correct"] for k in ("current","probe")})
    save(args.out, details, rows, folds)


def save(output, details, rows, folds):
    assert len({r["sample"] for r in details}) == len(rows)
    summary = dict(folds=folds, **{k:summarize(details,k) for k in ("current","probe")})
    output.mkdir(parents=True,exist_ok=False)
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    with (output/"samples.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
