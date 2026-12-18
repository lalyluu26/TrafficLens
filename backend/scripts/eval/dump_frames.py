"""Sample and JPEG-encode the evaluation videos with the simulator's own OpenCV, inside the simulator image, so the
frames replayed by export_tracks_mot.py are byte-identical to what the virtual camera sent (the host venv may carry
another OpenCV build: different FFmpeg / libjpeg give slightly different pixels).

Run from the repository root (Git Bash); nothing is installed, the folders are mounted for this one container:
  MSYS_NO_PATHCONV=1 docker compose -f docker-compose.yml -f docker-compose.detrac.yml --profile ai-pipeline \
    run --rm --no-deps -v "$PWD/backend/scripts/eval:/opt/eval:ro" -v "$PWD/backend/data/processed/videos:/videos:ro" \
    -v "$PWD/backend/data/eval/<id>:/out" --entrypoint python simulator -I /opt/eval/dump_frames.py --sample-fps 1
Writes /out/frames_<SEQ>.jsonl (one sampled frame per line, with the Base64 JPEG) and /out/frames_env.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import SEQUENCES, encode_like_simulator, iter_sampled_frames  # noqa: E402


def main(argv=None) -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-fps", type=int, required=True)
    ap.add_argument("--videos", type=Path, default=Path("/videos"))
    ap.add_argument("--out", type=Path, default=Path("/out"))
    ap.add_argument("--max-width", type=int, default=960, help="TL_FRAME_MAX_WIDTH")
    ap.add_argument("--quality", type=int, default=80, help="TL_FRAME_JPEG_QUALITY")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for seq in SEQUENCES:
        n = 0
        with (args.out / f"frames_{seq}.jsonl").open("w", encoding="utf-8") as fh:
            for sf, image in iter_sampled_frames(args.videos / f"{seq}.mp4", args.sample_fps):
                jpeg, w, h = encode_like_simulator(image, args.max_width, args.quality)
                fh.write(json.dumps({"index": sf.index, "position": sf.position, "frame_no": sf.frame_no,
                                     "offset_ms": sf.offset_ms, "gt_frame": sf.gt_frame, "jpeg": jpeg, "w": w, "h": h}) + "\n")
                n += 1
        counts[seq] = n
    (args.out / "frames_env.json").write_text(json.dumps({"opencv": cv2.__version__, "sample_fps": args.sample_fps,
                                                          "max_width": args.max_width, "quality": args.quality,
                                                          "frames": counts}, indent=2), encoding="utf-8")
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
