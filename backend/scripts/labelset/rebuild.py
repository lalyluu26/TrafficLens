"""Rebuild a package of tools/annotation from one annotator's exported CSV, on a computer that never had the package.

The CSV holds, for every sample, the video, the frame, the box and the labels; with the public UA-DETRAC frames this is
enough. The tool's own functions choose the representative frames again, so agreement with the CSV shows that the
rebuilt package has the same samples. No label is invented or changed, and tools/annotation itself is not modified.

    python -X utf8 backend/scripts/labelset/fetch_detrac.py                       # once: missing sequences
    backend/.venv/Scripts/python -X utf8 backend/scripts/labelset/rebuild.py --labels annotations_A.csv

Result in tools/annotation/work/nhan_<annotator>/ (ignored by git):
    data/           batch.json and the frames, as tools/annotation expects them
    labels.sqlite   the labels, under the batch code of the rebuilt package (the old code cannot be reproduced)
    labels.csv      finished samples only, one row each, with the name of the picture
    crops/          the picture of each finished sample: its box plus 6 %, as TrafficLens cuts vehicles
    report.json     what was rebuilt, what differs and what is missing

Videos that are not UA-DETRAC (camera1_offline_1, camera2_offline_1) are included when <name>.mp4 is in
tools/annotation/work/offline; without the file their samples are left out and listed in the report."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / "tools" / "annotation"
sys.path.insert(0, str(TOOL))
from common import FPS, RAW, ROOT, source, write_json  # noqa: E402
from labels import FIELDS  # noqa: E402
from prepare import rank, xml_tracks  # noqa: E402
from storage import COLUMNS, LEGACY_COLUMNS, Store, encode_csv  # noqa: E402

PAD = 0.06  # crop_box() of trafficlens/ai/engine.py


def read_labels(path: Path) -> tuple[str, list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig"), newline=""))
    if reader.fieldnames not in (COLUMNS, LEGACY_COLUMNS):
        raise SystemExit("This is not a CSV exported by tools/annotation")
    rows = list(reader)
    people = {r["annotator"] for r in rows}
    if len(people) != 1 or len({r["sample_id"] for r in rows}) != len(rows):
        raise SystemExit("Expected one annotator and one row per sample")
    return people.pop(), rows


def link(source_file: Path, target: Path) -> None:
    """The frames take 700 MB: a second name for the same file where the disk allows it, otherwise a copy."""
    try:
        os.link(source_file, target)
    except OSError:
        shutil.copyfile(source_file, target)


def detrac(video: str, wanted: list[str], images: Path) -> tuple[dict, dict[str, list]]:
    folder = source(RAW, video)
    tracks, labels, weather = xml_tracks(folder, video)
    shots, (height, width) = rank(folder, {t: tracks[t] for t in wanted if t in tracks})
    frames = sorted(folder.glob("img?????.jpg"))
    images.mkdir(parents=True)
    for file in frames:
        link(file, images / file.name)
    return dict(video_id=video, weather=weather, frames=len(frames), width=width, height=height, xml_tracks=len(tracks)), shots


def offline(video: str, movie: Path, images: Path) -> tuple[dict, dict[str, list]]:
    """Frames written like tools/annotation/import_offline.py does. Its tracks are not repeated: no detector runs here."""
    capture, count = cv2.VideoCapture(str(movie)), 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    images.mkdir(parents=True)
    while (frame := capture.read())[0]:
        count, (height, width) = count + 1, frame[1].shape[:2]
        (images / f"img{count:05}.jpg").write_bytes(cv2.imencode(".jpg", frame[1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    if not count or fps <= 0:
        raise SystemExit(f"Cannot read {movie}")
    return dict(video_id=video, weather="unknown", frames=count, width=width, height=height, xml_tracks=0, fps=fps), {}


def build(job: tuple[str, list[str], str, str]) -> tuple[dict, dict[str, list]] | None:
    video, wanted, images, clips = job
    if re.fullmatch(r"MVI_\d{5}", video):
        return detrac(video, wanted, Path(images))
    movie = Path(clips) / f"{video}.mp4"
    return offline(video, movie, Path(images)) if movie.is_file() else None


def samples_of(rows: list[dict[str, str]], shots: dict[str, list], fps: float, report: Counter, notes: list[str]) -> list[dict]:
    out = []
    for r in rows:
        frame, box = int(r["frame_id"]), json.loads(r["bbox"]) if r["bbox"] else None
        views = shots.get(r["track_id"], [])
        if views and views[0]["frame_id"] == frame:
            report["same frame as in the CSV"] += 1
            if box and box != views[0]["bbox"]:
                report["box redrawn by the annotator"] += 1
        elif box:
            if views:
                notes.append(f"{r['video_id']} track {r['track_id']}: frame {views[0]['frame_id']} chosen, the CSV says {frame}")
            report["frame and box taken from the CSV"] += 1
            views = [dict(frame_id=frame, bbox=box)]
        else:
            notes.append(f"{r['video_id']} track {r['track_id']}: no box anywhere, left out")
            continue
        if str(stamp := round((frame - 1) / fps, 3)) != r["timestamp"]:
            raise SystemExit(f"{r['video_id']}: time {r['timestamp']} of frame {frame} does not fit {fps} frames/s (computed {stamp}); wrong video file?")
        out.append(dict(sample_id=r["sample_id"], video_id=r["video_id"], track_id=r["track_id"], **views[0], timestamp=stamp, views=views, initial={}))
    return out


def crop(image, box):
    (height, width), (x1, y1, x2, y2) = image.shape[:2], box
    px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
    return image[max(0, int(y1 - py)) : min(height, int(y2 + py)), max(0, int(x1 - px)) : min(width, int(x2 + px))]


def flat_set(store: Store, who: str, out: Path) -> int:
    (out / "crops").mkdir()
    rows, done = store.read()[who], []
    for sid, sample in store.samples.items():
        label = rows.get(sid, {})
        if label.get("status") != "done":
            continue
        image = cv2.imread(str(store.folder / "images" / sample["video_id"] / f"img{sample['frame_id']:05}.jpg"))
        cv2.imwrite(str(out / "crops" / f"{sid}.jpg"), crop(image, label["bbox"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        done.append({"sample_id": sid, "crop": f"crops/{sid}.jpg", "video_id": sample["video_id"], "track_id": sample["track_id"],
                     "frame_id": sample["frame_id"], "timestamp": sample["timestamp"], "bbox": label["bbox"], "annotator": who,
                     **{k: label[k] for k in FIELDS}})
    (out / "labels.csv").write_bytes(encode_csv(list(done[0]), done))
    return len(done)


def rebuild(csv_file: Path, out: Path | None, clips: Path, workers: int) -> dict:
    who, rows = read_labels(csv_file)
    out = out or ROOT / "work" / f"nhan_{who}"
    if out.exists():
        raise SystemExit(f"{out} exists already; move it away or choose another --out")
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    stage = out.with_name(out.name + ".building")
    if stage.exists():  # left by an interrupted run of this script
        shutil.rmtree(stage)
    jobs = [(v, [r["track_id"] for r in rs], str(stage / "data" / "images" / v), str(clips)) for v, rs in by_video.items()]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            built = dict(zip(by_video, pool.map(build, jobs)))
    else:
        built = dict(zip(by_video, map(build, jobs)))
    count, notes, videos, samples = Counter(), [], [], []
    for video, result in built.items():
        if result is None:
            count["samples left out, video missing"] += len(by_video[video])
            notes.append(f"{video}: put {video}.mp4 into {clips} to include its {len(by_video[video])} samples")
            continue
        stats, shots = result
        found = samples_of(by_video[video], shots, stats.get("fps", FPS), count, notes)
        kinds = Counter(r["vehicle_type"] for r in by_video[video])
        videos.append(stats | dict(detected_motos=0, samples=len(found), cars=kinds["car"], motos=kinds["motorcycle"]))
        samples += found
    write_json(stage / "data" / "batch.json", dict(rebuilt_from=rows[0]["batch_id"], videos=videos, samples=samples))
    store = Store(stage / "data", stage / "labels.sqlite")
    kept = [{**r, "batch_id": store.batch_id} for r in rows if r["sample_id"] in store.samples]
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(kept)
    imported = store.import_csv(who, text.getvalue().encode())  # the tool's own checks of every value
    saved = store.read()[who]
    changed = [r["sample_id"] for r in kept for k in ("status", *FIELDS) if (r.get(k) or "") != saved[r["sample_id"]][k]]
    report = dict(labels=csv_file.name, annotator=who, batch_of_the_csv=rows[0]["batch_id"], batch=store.batch_id, rows_in_csv=len(rows),
                  samples=len(samples), labels_imported=imported, values_changed_by_the_import=len(changed), pictures=flat_set(store, who, stage),
                  counts=dict(count), notes=notes, types=dict(Counter(saved[s]["vehicle_type"] or saved[s]["status"] for s in saved)))
    write_json(stage / "report.json", report)
    stage.rename(out)
    return report | {"folder": str(out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline", type=Path, default=ROOT / "work" / "offline")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.labels, args.out, args.offline, args.workers), ensure_ascii=False, indent=2))
