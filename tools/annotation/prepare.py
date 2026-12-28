"""Build an immutable shared batch from UA-DETRAC frames, XML and detect.py output."""
import argparse
import hashlib
import json
import math
import random
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import ROOT, DATA, FPS, RAW, iou, source, videos, write_json


def xml_tracks(folder, video):
    root = ET.parse(folder / f"{video}.xml").getroot()
    if root.get("name") != video:
        raise ValueError(f"Sai XML {video}")
    types = defaultdict(Counter)
    tracks = defaultdict(dict)
    for frame in root.findall("frame"):
        n = int(frame.get("num"))
        for item in frame.findall("target_list/target"):
            tid = item.attrib["id"]
            a = item.find("attribute")
            b = item.find("box")
            x, y, w, h = [float(b.get(k)) for k in ("left", "top", "width", "height")]
            types[tid][a.get("vehicle_type", "others")] += 1
            visibility = 1 - float(a.get("truncation_ratio", 0))
            if item.find("occlusion") is not None:
                visibility *= .6
            tracks[tid][n] = ([round(x), round(y), round(x+w), round(y+h)], visibility)
    labels = {k: v.most_common(1)[0][0] for k, v in types.items()}
    return tracks, labels, root.find("sequence_attribute").get("sence_weather", "")


def joinable(left, right):
    # Same object if persistently overlapping, or a short break near predicted centre.
    shared = left.keys() & right.keys()
    if shared:
        return sum(iou(left[n][0], right[n][0]) > .4 for n in shared) >= len(shared) * .6
    end, start = max(left), min(right)
    if not 0 < start-end <= 15:
        return False
    before = sorted(left)[-min(4, len(left))]
    if before == end:
        return False
    a, b = left[before][0], left[end][0]
    predicted = [v+(v-u)*(start-end)/(end-before) for u, v in zip(a, b)]
    return iou(predicted, right[start][0]) >= .35


def unique_motos(tracks, detections):
    by_frame = defaultdict(list)
    for track in tracks.values():
        for n, (box, _) in track.items():
            by_frame[n].append(box)
    found = {}
    for tid, rows in sorted(detections.items(), key=lambda pair: pair[1][0][0]):
        candidate = {n: (box, p) for n, box, p in rows}
        if len(candidate) < 3 or max(p for _, p in candidate.values()) < .32:
            continue
        matches = sum(any(iou(b, x) >= .4 for x in by_frame[n]) for n, (b, _) in candidate.items())
        if matches >= .4 * len(candidate):
            continue
        for old in found.values():
            if joinable(old, candidate):
                for n, record in candidate.items():
                    if n not in old or old[n][1] < record[1]:
                        old[n] = record
                break
        else:
            found["m" + tid] = candidate
    return found


def reviewed_tracks(folder, video, tracks, detections, review=None):
    """Apply optional, batch-specific human corrections before temporal de-duplication."""
    regions = folder / f"{video}.roi.json"
    detections = dict(detections)
    if regions.exists():
        detections.update(json.loads(regions.read_bytes()))
    if review:
        correction = review.get(video, {})
        for tid in correction.get("exclude", []):
            detections.pop(tid)
        for first, *others in correction.get("merge", []):
            rows = [row for key in [first, *others] for row in detections.pop(key)]
            # Prefer the stronger observation in a frame shared by two regions.
            best = {row[0]: row for row in sorted(rows, key=lambda r: r[2])}
            detections[first] = [best[n] for n in sorted(best)]
    return unique_motos(tracks, detections)


def choose(labels, count, rng):
    groups = defaultdict(list)
    for key in sorted(labels):
        groups[labels[key]].append(key)
    for group in groups.values():
        rng.shuffle(group)
    # Retain rare motorcycles, then one representative of each other XML class.
    result = groups.pop("motorcycle", [])[:count]
    for group in groups.values():
        if len(result) < count:
            result.append(group.pop())
    rest = [k for group in groups.values() for k in group]
    result += rng.sample(rest, min(len(rest), count-len(result)))
    rng.shuffle(result)
    return result


def rank(folder, tracks):
    by_frame = defaultdict(list)
    for tid, track in tracks.items():
        for n, record in track.items():
            by_frame[n].append((tid, *record))
    scores = defaultdict(list)
    size = None
    for n, records in sorted(by_frame.items()):
        path = folder / f"img{n:05}.jpg"
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or (size and size != gray.shape):
            raise ValueError(str(path))
        size = gray.shape
        h, w = size
        for tid, box, quality in records:
            x, y, r, b = [max(0, min(v, lim)) for v, lim in zip(box, (w,h,w,h))]
            if min(r-x, b-y) < 4:
                continue
            patch = gray[y:b, x:r]
            sharp = cv2.Laplacian(patch, cv2.CV_32F).var()
            edge = .45 if min(x,y,w-r,h-b) <= 1 else 1
            score = math.log1p(sharp) * math.sqrt(patch.size) * edge * (.2 + .8*quality)
            scores[tid].append((score, n, [x,y,r,b]))
    result = {}
    for tid, rows in scores.items():
        best = []
        for _, n, box in sorted(rows, reverse=True):
            if all(abs(n-v["frame_id"]) >= 5 for v in best):
                best.append(dict(frame_id=n, bbox=box))
                if len(best) == 3:
                    break
        result[tid] = best
    if not result:
        raise ValueError(f"Không có ảnh dùng được trong {folder}")
    return result, size


def prepare(args):
    names = videos(args.config)
    if args.count < 1 or args.out.exists():
        raise ValueError("Số mẫu phải dương và thư mục đích phải mới")
    batch = dict(seed=args.seed, count=args.count, videos=[], samples=[])
    review = json.loads(args.review.read_bytes()) if args.review else None
    # A batch becomes readable only when batch.json is published at the end.
    stage = args.out
    stage.mkdir(parents=True)
    for video in names:
        folder = source(args.raw, video)
        tracks, labels, weather = xml_tracks(folder, video)
        total = len(list(folder.glob("img?????.jpg")))
        track_file = args.tracks / f"{video}.json"
        deadline = time.monotonic() + args.wait
        while not track_file.exists() and time.monotonic() < deadline:
            time.sleep(3)
        det = json.loads(track_file.read_text())
        if det["video"] != video or det["frames"] != total:
            raise ValueError(f"Sai dữ liệu tracking {video}")
        bikes = reviewed_tracks(args.tracks, video, tracks, det["tracks"], review)
        xml_count = len(tracks)
        tracks.update(bikes)
        labels.update(dict.fromkeys(bikes, "motorcycle"))
        shots, (h, w) = rank(folder, tracks)
        ids = choose({k: labels[k] for k in shots}, args.count, random.Random(f"{args.seed}/{video}"))
        stats = dict(video_id=video, weather=weather, frames=total, width=w, height=h,
                     xml_tracks=xml_count, detected_motos=len(bikes), samples=len(ids),
                     cars=sum(labels[k] in ("car", "van") for k in ids),
                     motos=sum(labels[k] == "motorcycle" for k in ids))
        print(stats, flush=True)
        batch["videos"].append(stats)
        dest = stage / "images" / video
        dest.mkdir(parents=True)
        for n in range(1, total+1):
            path = folder / f"img{n:05}.jpg"
            shutil.copyfile(path, dest / path.name)
        for tid in ids:
            views = shots[tid]
            sid = hashlib.sha256(f"{video}/{tid}".encode()).hexdigest()[:16]
            batch["samples"].append(dict(sample_id=sid, video_id=video, track_id=tid,
                                         **views[0], timestamp=round((views[0]["frame_id"]-1)/FPS, 3),
                                         views=views, initial={}))
    write_json(stage / "batch.json", batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "videos.json")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review", type=Path, help="Optional manual track corrections for this run")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait per video for detect.py")
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--tracks", type=Path, default=ROOT / "work/tracks")
    prepare(parser.parse_args())
