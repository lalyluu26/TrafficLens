"""Split a mixed track into independent samples. Stop the annotation server first."""
import argparse
import copy
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from common import DATA, ROOT, FPS, write_json
from labels import FIELDS, validate
from storage import Store


def split_sample(folder, db, sid, frames, expected_batch=None):
    store = Store(folder, db)
    path = folder / "batch.json"
    original = path.read_bytes()
    if expected_batch and store.batch_id != expected_batch:
        raise ValueError("Batch changed; inspect it before splitting")
    if store.read()["final"]:
        raise ValueError("Cannot split a batch after adjudication")
    source = store.samples[sid]
    views = {v["frame_id"]: v for v in source["views"]}
    if (len(frames) < 2 or len(set(frames)) != len(frames)
            or frames[0] != source["frame_id"] or any(n not in views for n in frames)):
        raise ValueError("Use distinct existing views, with the original frame first")
    video = store.videos[source["video_id"]]
    parts = []
    for index, number in enumerate(frames):
        view = copy.deepcopy(views[number])
        if not (folder / "images" / source["video_id"] / f"img{number:05}.jpg").is_file():
            raise ValueError(f"Missing frame {number}")
        track_id = f"{source['track_id']}-f{number}"
        part_id = sid if index == 0 else hashlib.sha256(
            f"{source['video_id']}/{track_id}".encode()).hexdigest()[:16]
        if index and part_id in store.samples:
            raise ValueError("Split sample already exists")
        # Only the original anchor keeps its suggestions. Other objects need new labels.
        initial = copy.deepcopy(source["initial"]) if index == 0 else {
            key: (source["initial"].get(key, "") if key == "vehicle_type" else "unknown")
            for key in FIELDS[:6]
        }
        validate(dict(status="review", bbox=view["bbox"], **initial), video)
        parts.append(dict(sample_id=part_id, video_id=source["video_id"], track_id=track_id,
                          **view, timestamp=round((number-1)/video.get("fps", FPS), 3),
                          views=[view], initial=initial, track_frames={str(number):view["bbox"]},
                          split_from=sid, source_track_id=source["track_id"]))
    batch = json.loads(original)
    position = next(i for i, s in enumerate(batch["samples"]) if s["sample_id"] == sid)
    batch["samples"][position:position+1] = parts
    added = len(parts)-1
    stats = next(v for v in batch["videos"] if v["video_id"] == source["video_id"])
    stats["samples"] += added
    if source["initial"].get("vehicle_type") == "motorcycle":
        stats["motos"] += added
    elif source["initial"].get("vehicle_type") in ("car", "van"):
        stats["cars"] += added
    new_raw = json.dumps(batch, ensure_ascii=False, indent=2).encode("utf-8")
    new_id = hashlib.sha256(new_raw).hexdigest()[:20]
    backup = db.parent / "backups" / datetime.now(timezone.utc).strftime("split-%Y%m%dT%H%M%S%fZ")
    backup.mkdir(parents=True)
    (backup / "batch.json").write_bytes(original)
    with closing(sqlite3.connect(db)) as connection, closing(sqlite3.connect(backup / "labels.sqlite")) as saved:
        connection.backup(saved)
    result = dict(old_batch=store.batch_id, new_batch=new_id, backup=str(backup),
                  samples_before=len(store.samples), samples_after=len(batch["samples"]),
                  parts=[dict(sample_id=p["sample_id"], frame_id=p["frame_id"],
                              bbox=p["bbox"], track_id=p["track_id"]) for p in parts])
    write_json(backup / "split.json", result)
    try:
        with store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if path.read_bytes() != original:
                raise ValueError("Batch changed during split")
            rows = connection.execute("SELECT mode,who,sid,payload FROM labels WHERE batch=?",
                                      (store.batch_id,)).fetchall()
            connection.executemany("INSERT INTO labels VALUES(?,?,?,?,?)",
                                   [(new_id, *row) for row in rows])
            write_json(path, batch)
    except Exception:
        if path.read_bytes() == new_raw:
            temp = path.with_suffix(".tmp")
            temp.write_bytes(original)
            temp.replace(path)
        raise
    updated = Store(folder, db)
    assert updated.batch_id == new_id
    assert updated.read() == store.read(), "Saved annotations must remain unchanged"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_id")
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--expected-batch")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--db", type=Path, default=ROOT / "work/labels.sqlite")
    args = parser.parse_args()
    print(json.dumps(split_sample(args.data, args.db, args.sample_id, args.frames, args.expected_batch),
                     ensure_ascii=False, indent=2))
