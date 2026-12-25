"""Contact sheets of every indexed track of the main stack, one per object class, to check the classes by eye.

  backend/.venv/Scripts/python -X utf8 backend/scripts/aifix/tools/class_sheets.py --out backend/data/eval/<dir>

Reads the tracks from PostgreSQL (docker exec … psql) and the thumbnails from the object-store volume (docker cp of
/objects/thumbnails out of the API container); read-only for the stack. Writes class_<type>.jpg (cells numbered in the
order of class_tracks.csv; "car" is left out unless --cars) and class_tracks.csv with an empty column "seen" for the label.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

COLUMNS = ("id", "camera_id", "vehicle_type", "vehicle_conf", "color", "color_conf", "best_offset_ms", "frames", "thumbnail_key")
CELL, TEXT, PER_ROW = 170, 34, 8


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cars", action="store_true")
    ap.add_argument("--postgres", default="trafficlens-postgres-1")
    ap.add_argument("--api", default="trafficlens-api-1")
    ap.add_argument("--objects", default="/objects", help="object-store folder inside the API container")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    sql = f"copy (select {','.join(COLUMNS)} from tracks order by vehicle_type, camera_id, best_offset_ms, id) to stdout with csv header"
    text = subprocess.run(["docker", "exec", a.postgres, "psql", "-U", "trafficlens", "-d", "trafficlens", "-v", "ON_ERROR_STOP=1", "-c", sql],
                          check=True, capture_output=True, encoding="utf-8").stdout
    tracks = list(csv.DictReader(io.StringIO(text)))
    images = a.out / "thumbnails"
    keys = sorted({str(Path(t["thumbnail_key"]).parent.as_posix()) for t in tracks if t["thumbnail_key"]})
    for key in keys:
        target = images / key
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", f"{a.api}:{a.objects}/{key}", str(target.parent)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    with (a.out / "class_tracks.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["n", *COLUMNS, "seen"])
        w.writeheader()
        for cls in sorted({t["vehicle_type"] for t in tracks}):
            part = [t for t in tracks if t["vehicle_type"] == cls]
            cells = []
            for n, t in enumerate(part, 1):
                w.writerow({"n": n, **t, "seen": ""})
                tile = np.full((CELL + TEXT, CELL, 3), 255, np.uint8)
                raw = np.fromfile(images / t["thumbnail_key"], np.uint8) if t["thumbnail_key"] and (images / t["thumbnail_key"]).exists() else None
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw is not None else None
                if img is not None:
                    k = min(CELL / img.shape[1], CELL / img.shape[0])
                    img = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
                    tile[: img.shape[0], : img.shape[1]] = img
                for j, line in enumerate((f"{n}. {t['camera_id']} {int(t['best_offset_ms']) / 1000:.2f}s", f"{float(t['vehicle_conf']):.2f} n={t['frames']} {t['color'] or '-'}")):
                    cv2.putText(tile, line, (2, CELL + 13 + 15 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
                cells.append(tile)
            print(cls, len(part), flush=True)
            if cls == "car" and not a.cars:
                continue
            cells += [np.full_like(cells[0], 255)] * (-len(cells) % PER_ROW)
            sheet = np.vstack([np.hstack(cells[i : i + PER_ROW]) for i in range(0, len(cells), PER_ROW)])
            cv2.imwrite(str(a.out / f"class_{cls}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return 0


if __name__ == "__main__":
    sys.exit(main())
