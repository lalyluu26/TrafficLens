"""CLIP vectors of the training pictures, cached in backend/data/train/nlsearch/vectors_<set>.npz.

    python -X utf8 backend/scripts/nlsearch/training/embed.py miotcd --per-class 600
    python -X utf8 backend/scripts/nlsearch/training/embed.py detrac
    python -X utf8 backend/scripts/nlsearch/training/embed.py khoa

Works in batches and saves every few seconds; stopped halfway, the same command goes on where it was. A larger
--per-class only adds pictures. MIO-TCD: the 24k subset, kaggle marinadelara/mio-tcd-24k-curated-vehicle-classification-subset
(CC BY-NC-SA 4.0), saved as backend/data/train/nlsearch/miotcd/mio24k.zip. khoa: images/train of
github.com/Khoa-Nguyen-Truong/Vehicle-Re-ID-Dataset (Apache-2.0), cloned to backend/data/eval/khoa_reid/src; its
images/test holds other vehicles and stays a test set."""

from __future__ import annotations

import argparse
import csv
import io
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "data" / "train" / "nlsearch"
KHOA = Path(__file__).resolve().parents[3] / "data" / "eval" / "khoa_reid" / "src" / "images" / "train"
MOTORCYCLES = 250  # of 644 pictures; the other types are taken whole


def miotcd(per_class: int) -> list[tuple[str, str, str]]:
    """(name, type, group): one picture per group of look-alikes, in a fixed random order."""
    with zipfile.ZipFile(DATA / "miotcd" / "mio24k.zip") as z:
        table = next(n for n in z.namelist() if n.endswith("selected_images.csv"))
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(table), encoding="utf-8")))
    random.Random(363).shuffle(rows)
    chosen, seen = defaultdict(list), set()
    for r in rows:
        if r["perceptual_group"] not in seen and min(int(r["width"]), int(r["height"])) >= 32:
            seen.add(r["perceptual_group"])
            chosen[r["class"]].append((f"{Path(table).parent.as_posix()}/mio_tcd_24k/{r['relative_path']}", r["class"], r["perceptual_group"]))
    return [row for i in range(per_class) for kind in sorted(chosen) for row in chosen[kind][i : i + 1]]


def detrac() -> list[tuple[str, str, str]]:
    with open(DATA / "detrac" / "index.csv", encoding="utf-8") as f:
        # group: MVI_401.. are neighbouring recordings of one place, where a parked truck shows up in several videos
        return [(r["file"], r["type"], r["video"][:7]) for r in csv.DictReader(f)]


def khoa() -> list[tuple[str, str, str]]:
    """The type and the vehicle are in the file name: truck_0019_cam2.jpg."""
    files = sorted(p.name for p in KHOA.glob("*.jpg"))
    motorcycles = [n for n in files if n.startswith("motorcycle_")]
    keep = set(files) - set(motorcycles) | set(random.Random(363).sample(motorcycles, MOTORCYCLES))
    return [(n, n.split("_")[0], n.rsplit("_", 1)[0]) for n in files if n in keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=("miotcd", "detrac", "khoa"))
    parser.add_argument("--per-class", type=int, default=600)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    rows = {"miotcd": lambda: miotcd(args.per_class), "detrac": detrac, "khoa": khoa}[args.set]()
    folder = KHOA if args.set == "khoa" else DATA / "detrac" / "crops"
    path = DATA / f"vectors_{args.set}.npz"
    done: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path) as z:
            done = dict(zip(z["name"].tolist(), z["v"], strict=True))
    todo = [r for r in rows if r[0] not in done]
    print(f"{args.set}: {len(rows)} pictures, {len(todo)} to do", flush=True)

    import torch
    from PIL import Image

    from models import Pictures

    torch.set_num_threads(args.threads)
    clip = Pictures() if todo else None
    archive = zipfile.ZipFile(DATA / "miotcd" / "mio24k.zip") if args.set == "miotcd" else None
    known = {r[0]: r for r in rows}

    def save() -> None:
        names = [n for n in known if n in done]
        part = path.with_suffix(".part.npz")
        np.savez(part, v=np.array([done[n] for n in names]), name=names, type=[known[n][1] for n in names], group=[known[n][2] for n in names])
        part.replace(path)

    begin = last = time.perf_counter()
    for i in range(0, len(todo), args.batch):
        part = todo[i : i + args.batch]
        images = [Image.open(io.BytesIO(archive.read(n)) if archive else folder / n).convert("RGB") for n, _, _ in part]
        done.update(zip([n for n, _, _ in part], clip(images), strict=True))
        if time.perf_counter() - last > 20:
            last = time.perf_counter()
            save()
            print(f"  {i + len(part)}/{len(todo)}  {(last - begin) / (i + len(part)) * 1000:.0f} ms each", flush=True)
    save()
    print("saved", path.name, f"{time.perf_counter() - begin:.0f}s")


if __name__ == "__main__":
    main()
