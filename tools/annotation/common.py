"""Shared UA-DETRAC conventions. All rectangles are pixel xyxy, right/bottom exclusive."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT.parents[1] / "backend"
RAW = ROOT / "work/raw"
DATA = ROOT / "data"
FPS = 25


def videos(config):
    names = json.loads(config.read_text(encoding="utf-8-sig"))
    if (not isinstance(names, list) or len(names) != 10 or
            not all(isinstance(n, str) and re.fullmatch(r"MVI_\d{5}", n) for n in names)
            or len(set(names)) != 10):
        raise ValueError("Cần đúng 10 mã UA-DETRAC khác nhau dạng MVI_12345")
    return names


def source(raw, video):
    folder = raw / video
    if raw == RAW and not folder.exists():
        folder = BACKEND / "data/raw/detrac" / video
    if not (folder / f"{video}.xml").is_file() or not (folder / "img00001.jpg").is_file():
        raise FileNotFoundError(f"Thiếu XML hoặc ảnh trong {folder}")
    return folder


def iou(a, b):
    if not a or not b:
        return 0.
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area-inter) if area > inter else 0.


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    temp.replace(path)
