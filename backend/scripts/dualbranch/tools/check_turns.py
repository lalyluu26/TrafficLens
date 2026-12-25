"""How often does the motion module call a vehicle on a straight road "turning"?

UA-DETRAC ground-truth tracks (backend/data/ground_truth/mot/<sequence>/gt/gt.txt), sampled like our cameras. Both
sequences show straight roads, so every left / right is a false alarm, except a vehicle that joins from a side road. The
recall on real turns is NOT measured: no labelled turns are available.

    cd backend && .venv/Scripts/python.exe scripts/dualbranch/tools/check_turns.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
BACKEND = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
from dualbranch_overlay import motion  # noqa: E402

SOURCE_FPS = 25  # UA-DETRAC


def tracks(sequence: str, fps: float) -> dict[int, np.ndarray]:
    """Track id → rows of (seconds, centre x, centre y, size)."""
    out = defaultdict(list)
    for frame, track, x, y, w, h, *_ in np.loadtxt(BACKEND / "data/ground_truth/mot" / sequence / "gt/gt.txt", delimiter=","):
        if (int(frame) - 1) % round(SOURCE_FPS / fps) == 0:
            out[int(track)].append(((frame - 1) / SOURCE_FPS, x + w / 2, y + h / 2, np.sqrt(w * h)))
    return {k: np.array(v) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", default=["MVI_20011", "MVI_20032"])
    parser.add_argument("--fps", type=float, default=4)
    parser.add_argument("--out", type=Path, default=BACKEND / "data/eval/dualbranch/turns.json")
    args = parser.parse_args()
    ranges = {"paper": motion.STRAIGHT_RANGE, "road": motion.ROAD_STRAIGHT_RANGE}
    result = {
        "command": " ".join(sys.argv), "createdAt": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True, text=True, check=True).stdout.strip(),
        "uncommitted": bool(subprocess.run(["git", "status", "--porcelain", "--", str(HERE.parents[1])], cwd=BACKEND, capture_output=True, text=True).stdout.strip()),
        "fps": args.fps, "ranges": ranges, "sequences": {},
    }
    for sequence in args.sequences:
        found = tracks(sequence, args.fps)
        angles = {k: motion.turn_angle(p[:, 0], p[:, 1:3], float(np.median(p[:, 3]))) for k, p in found.items()}
        known = {k: round(a, 1) for k, a in angles.items() if a is not None}
        result["sequences"][sequence] = {
            "tracks": len(found), "withAngle": len(known),
            **{name: dict(Counter(motion.turn_of(a, None, r) for a in known.values())) for name, r in ranges.items()},
            "beyondRoadRange": {k: a for k, a in known.items() if not ranges["road"][0] < a < ranges["road"][1]},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
