"""Append prepared videos and carry forward saved A/B labels under the new batch ID."""
import argparse
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from common import ROOT, DATA, write_json
from labels import FIELDS, validate
from storage import Store


def append(folder, db, additions):
    store = Store(folder, db)
    original = (folder/"batch.json").read_bytes()
    batch = json.loads(original)
    extra = json.loads((additions/"additions.json").read_bytes())
    if not extra["videos"] or not extra["samples"]:
        raise ValueError("No additional samples")
    if any(v["video_id"] in store.videos for v in extra["videos"]):
        raise ValueError("A video already exists in the batch")
    if any(s["sample_id"] in store.samples for s in extra["samples"]):
        raise ValueError("A sample ID already exists in the batch")
    new_videos = {v["video_id"]:v for v in extra["videos"]}
    if len(new_videos) != len(extra["videos"]):
        raise ValueError("Duplicate video ID")
    for sample in extra["samples"]:
        video = new_videos[sample["video_id"]]
        if not set(sample["initial"]).issubset(FIELDS) or sample["initial"].get("vehicle_type") != "motorcycle":
            raise ValueError("Offline additions must contain only prefilled motorcycles")
        validate(dict(status="done",bbox=sample["bbox"],**sample["initial"]),video)
        if not 1 <= len(sample["views"]) <= 3:
            raise ValueError("Invalid representative frames")
    for video in extra["videos"]:
        for n in range(1,video["frames"]+1):
            if not (additions/"images"/video["video_id"]/f"img{n:05}.jpg").is_file():
                raise ValueError("Missing source frame")
        if sum(s["video_id"]==video["video_id"] for s in extra["samples"]) != video["samples"]:
            raise ValueError("Wrong sample count")
    batch["videos"] += extra["videos"]
    batch["samples"] += extra["samples"]
    for video in extra["videos"]:
        target = folder/"images"/video["video_id"]
        if target.exists():
            # Supports retry after an interruption before publishing the batch.
            for src in (additions/"images"/video["video_id"]).glob("img*.jpg"):
                dest = target/src.name
                if not dest.exists() or dest.read_bytes()!=src.read_bytes():
                    shutil.copyfile(src,dest)
        else:
            shutil.copytree(additions/"images"/video["video_id"],target)
    backup = db.parent/"backups"/datetime.now().strftime("append-%Y%m%d-%H%M%S")
    backup.mkdir(parents=True)
    (backup/"batch.json").write_bytes(original)
    with store.connect() as connection, closing(sqlite3.connect(backup/"labels.sqlite")) as saved:
        connection.backup(saved)
    with store.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if (folder/"batch.json").read_bytes()!=original:
            raise ValueError("Batch changed during preparation")
        old_rows = connection.execute("SELECT mode,who,sid,payload FROM labels WHERE batch=?",
                                      (store.batch_id,)).fetchall()
        # Prepare the new ID using the exact same serialized representation as write_json.
        raw = json.dumps(batch,ensure_ascii=False,indent=2).encode("utf-8")
        new_id = hashlib.sha256(raw).hexdigest()[:20]
        for mode,who,sid,payload in old_rows:
            connection.execute("INSERT INTO labels VALUES(?,?,?,?,?)",(new_id,mode,who,sid,payload))
        connection.commit()
        try:
            write_json(folder/"batch.json",batch)
        except Exception:
            connection.execute("DELETE FROM labels WHERE batch=?",(new_id,))
            raise
    updated = Store(folder,db)
    assert updated.batch_id==new_id
    assert updated.read()==store.read()
    print("Batch",new_id,"videos",len(updated.videos),"samples",len(updated.samples),"backup",backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--db",type=Path,default=ROOT/"work/labels.sqlite")
    parser.add_argument("--additions",type=Path,default=ROOT/"work/offline-additions")
    args = parser.parse_args()
    append(args.data,args.db,args.additions)
