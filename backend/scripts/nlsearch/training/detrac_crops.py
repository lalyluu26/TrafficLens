"""Vehicle crops of UA-DETRAC with the type its annotators gave (car / van / bus / others), one per vehicle.

    python -X utf8 backend/scripts/nlsearch/training/detrac_crops.py

Only the chosen frames are read from the 9.9 GB archive (HTTP ranges, see ../../labelset/fetch_detrac.py), a few tens of
MB. The ten sequences of tools/annotation/videos.json are left out: annotator A labelled them and they are a test set.
Result, ignored by git: backend/data/train/nlsearch/detrac/{index.csv, crops/*.jpg}. Files already there are kept."""

from __future__ import annotations

import csv
import io
import json
import random
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND / "scripts" / "labelset"))
import fetch_detrac as remote  # noqa: E402

OUT = BACKEND / "data" / "train" / "nlsearch" / "detrac"
LIMIT = {"car": 300, "van": 300, "bus": 300, "others": 300}  # vehicles
PER_SEQUENCE = 12  # of one type, so that no street dominates
MIN_SIDE = 40  # pixels; smaller crops say little about the type


def crop(image: np.ndarray, box: list[float], pad: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return image[max(0, int(y1 - py)) : min(h, int(y2 + py)), max(0, int(x1 - px)) : min(w, int(x2 + px))]


def best_views(xml: bytes) -> dict[int, dict]:
    """Per vehicle: its largest box that is neither cut off by the picture nor hidden."""
    best: dict[int, dict] = {}
    for frame in ET.fromstring(xml).iter("frame"):
        for target in frame.iter("target"):
            b, a = target.find("box").attrib, target.find("attribute").attrib
            x, y, w, h = (float(b[k]) for k in ("left", "top", "width", "height"))
            hidden = target.find("occlusion") is not None
            if float(a["truncation_ratio"]) > 0 or hidden or min(w, h) < MIN_SIDE:
                continue
            view = {"type": a["vehicle_type"], "frame": int(frame.attrib["num"]), "box": [x, y, x + w, y + h]}
            old = best.get(int(target.attrib["id"]))
            if old is None or w * h > (old["box"][2] - old["box"][0]) * (old["box"][3] - old["box"][1]):
                best[int(target.attrib["id"])] = view
    return best


def choose(views: dict[str, dict[int, dict]]) -> list[dict]:
    rng, by_type = random.Random(363), defaultdict(list)
    for video, tracks in sorted(views.items()):
        per_type = defaultdict(list)
        for track, view in sorted(tracks.items()):
            per_type[view["type"]].append({"video": video, "track": track, **view})
        for kind, rows in per_type.items():
            by_type[kind] += rng.sample(rows, min(len(rows), PER_SEQUENCE))
    return [r for kind, rows in sorted(by_type.items()) for r in rng.sample(rows, min(len(rows), LIMIT.get(kind, 0)))]


def member(source: remote.RemoteFile, info: zipfile.ZipInfo) -> bytes:
    """One file of the archive with a single small request; safe to call from several threads."""
    raw = source.get(info.header_offset, info.header_offset + 30 + len(info.filename.encode()) + 1024 + info.compress_size)
    name, extra = struct.unpack("<HH", raw[26:30])
    data = raw[30 + name + extra : 30 + name + extra + info.compress_size]
    data = zlib.decompress(data, -15) if info.compress_type == zipfile.ZIP_DEFLATED else data
    if zlib.crc32(data) != info.CRC:
        raise OSError(f"Damaged download: {info.filename}")
    return data


def main() -> None:
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    held_out = set(json.loads((BACKEND.parent / "tools/annotation/videos.json").read_text(encoding="utf-8")))
    source = remote.RemoteFile(remote.URL)
    source.load(source.size - (24 << 20), source.size)
    infos = {i.filename: i for i in zipfile.ZipFile(source).infolist()}
    xmls = {Path(n).stem: i for n, i in infos.items() if n.endswith(".xml") and Path(n).stem not in held_out}
    frames = {tuple(n.split("/")[-2:]): i for n, i in infos.items() if n.endswith(".jpg")}
    with ThreadPoolExecutor(8) as pool:
        views = dict(zip(xmls, pool.map(lambda i: best_views(member(source, i)), xmls.values()), strict=True))
        print("vehicles with a clear view:", Counter(v["type"] for t in views.values() for v in t.values()), flush=True)
        rows = choose(views)

        def save(row: dict) -> bool:
            path = OUT / "crops" / f"{row['video']}_{row['track']}.jpg"
            row["file"] = path.name
            if not path.exists():
                data = member(source, frames[row["video"], f"img{row['frame']:05}.jpg"])
                cv2.imwrite(str(path), crop(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), row["box"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            return True

        list(pool.map(save, rows))
    text = io.StringIO()
    writer = csv.DictWriter(text, ["file", "video", "track", "type", "frame", "box"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (OUT / "index.csv").write_text(text.getvalue(), encoding="utf-8")
    print("saved:", Counter(r["type"] for r in rows), "from", len({r["video"] for r in rows}), "videos")


if __name__ == "__main__":
    main()
