"""Test sets for vehicle types and descriptions. Nothing here is used for training or for choosing settings.

The CLIP vectors were computed for earlier measurements (see ../README.md); only backend/data/eval is read."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[3]
EVAL = BACKEND / "data" / "eval"
OFF = EVAL / "offline_types"
LABELS_A = BACKEND.parent / "tools/annotation/work/nhan_A/labels.csv"
Vehicle = tuple[str, np.ndarray]  # type, vectors of its pictures


def truck3cam() -> dict[str, Vehicle]:
    out = {}
    for camera in "123":
        types = json.loads((OFF / f"meta_c{camera}.json").read_text(encoding="utf-8"))
        with np.load(OFF / f"vec_c{camera}.npz") as z:
            pictures = defaultdict(list)
            for owner, v in zip(z["owner"], z["v"], strict=True):
                pictures[str(owner)].append(v)
        out |= {f"c{camera}/{k}": (types[k]["truth"], np.array(v)) for k, v in pictures.items()}
    return out


def khoa() -> dict[str, Vehicle]:
    """Types are part of the file names of the data set (bus_0002_cam1.jpg)."""
    with np.load(EVAL / "reid_vn" / "clip.npz", allow_pickle=True) as z:
        names, vectors = [str(n) for n in z["keys"]], z["features"]
    return {n: (n.split("/")[-1].split("_")[0], v[None]) for n, v in zip(names, vectors, strict=True) if n.startswith("khoa/")}


def stations() -> dict[str, Vehicle]:
    """Ga An Phú and Ga Thảo Điền."""
    with (OFF / "vn/labels.csv").open(encoding="utf-8") as f:
        types = {r["id"]: r["type"] for r in csv.DictReader(f)}
    points = json.loads((OFF / "vn/points.json").read_text(encoding="utf-8"))["result"]["points"]
    return {p["payload"]["track_id"]: (types[p["payload"]["track_id"]], np.array(p["vector"])[None])
            for p in points if p["payload"]["track_id"] in types}


def annotator_a() -> tuple[dict[str, Vehicle], dict[str, str]]:
    """(vehicles, colours) of the UA-DETRAC samples labelled by person A."""
    with LABELS_A.open(encoding="utf-8-sig") as f:
        rows = {r["sample_id"]: r for r in csv.DictReader(f)}
    with np.load(OFF / "vec_A.npz") as z:
        found = {str(i): (rows[str(i)]["vehicle_type"], v[None]) for i, v in zip(z["id"], z["v"], strict=True)}
    return found, {i: rows[i]["color"] for i in found}


LABELLED_BY = {"truck3cam": "Claude", "khoa": "người (tên file)", "stations": "Claude", "A": "người gán A"}


def all_types() -> dict[str, dict[str, Vehicle]]:
    return {"truck3cam": truck3cam(), "khoa": khoa(), "stations": stations(), "A": annotator_a()[0]}
