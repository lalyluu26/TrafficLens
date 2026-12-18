"""Việc 2 (B): sample frames for MANUAL counts of the objects UA-DETRAC never labels (motorcycle, bicycle, person,
other: tricycle, cart…), to tell "the model misses them" from "there are none in the scene".

Takes N evenly spaced frames per sequence from frames_<SEQ>.jsonl of an experiment (the exact JPEG the virtual camera
sent), draws the UA-DETRAC ignored regions (hatched grey, label "ignored") and the frame id, and writes:

  backend/data/eval/manual_labels/<SEQ>_f<gt_frame>.jpg
  backend/data/eval/manual_labels/manual_counts.csv   template, never overwritten once it exists

Labels are keyed by (seq, gt_frame) = the UA-DETRAC frame, so every experiment whose sampling contains that frame can
be compared with them (diagnose_classes.py --manual). Columns *_outside count objects whose box is mostly OUTSIDE the
ignored regions (the area every other metric is scored on); *_all count everything visible.
The first pass is filled by Claude and marked "nhãn do Claude gán — cần người duyệt" in the labeller column.

Usage: backend/.venv/Scripts/python -X utf8 backend/scripts/eval/label_sheet.py --experiment <id> [--per-seq 10]
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import EVAL_ROOT, SEQUENCES, experiment_dir, load_gt, log_command  # noqa: E402

LABEL_DIR = EVAL_ROOT / "manual_labels"
CLASSES = ("motorcycle", "bicycle", "person", "other")
FIELDS = ["seq", "gt_frame", "offset_ms", "image",
          *[f"{c}_{z}" for c in CLASSES for z in ("all", "outside")], "notes", "labeller"]
PENDING = "chưa gán"


def evenly(n_total: int, n: int) -> list[int]:
    if n >= n_total:
        return list(range(n_total))
    return sorted({round(i * (n_total - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]


def draw(jpeg_b64: str, ignored, caption: str):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg_b64), np.uint8), cv2.IMREAD_COLOR)
    shade = image.copy()
    for x1, y1, x2, y2 in ignored:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(shade, p1, p2, (128, 128, 128), -1)
        cv2.rectangle(image, p1, p2, (0, 0, 255), 1)
    image = cv2.addWeighted(shade, 0.35, image, 0.65, 0)
    for x1, y1, _x2, _y2 in ignored:
        cv2.putText(image, "ignored", (int(x1) + 3, int(y1) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.putText(image, caption, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return image


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="experiment holding frames_<SEQ>.jsonl")
    ap.add_argument("--per-seq", type=int, default=10)
    args = ap.parse_args(argv)
    import cv2

    src = experiment_dir(args.experiment)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    log_command(LABEL_DIR, note=f"frames from {args.experiment}")
    rows = []
    for seq in SEQUENCES:
        frames = [json.loads(l) for l in (src / f"frames_{seq}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        gt = load_gt(seq)
        for i in evenly(len(frames), args.per_seq):
            f = frames[i]
            name = f"{seq}_f{f['gt_frame']:05d}.jpg"
            image = draw(f["jpeg"], gt.ignored, f"{seq} frame {f['gt_frame']} t={f['offset_ms'] / 1000:.1f}s")
            cv2.imwrite(str(LABEL_DIR / name), image)
            rows.append({"seq": seq, "gt_frame": f["gt_frame"], "offset_ms": f["offset_ms"], "image": name,
                         **{k: "" for k in FIELDS[4:-1]}, "labeller": PENDING})
    sheet = LABEL_DIR / "manual_counts.csv"
    if sheet.exists():
        print(f"{sheet} đã có: giữ nguyên (không ghi đè nhãn); ảnh đã ghi lại trong {LABEL_DIR}")
        return 0
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} khung → {LABEL_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
