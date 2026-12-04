"""Convert UA-DETRAC image sequences (img00001.jpg, img00002.jpg, ...) into MP4 H.264 clips.

TrafficLens ingests videos (the virtual cameras replay MP4 files), while UA-DETRAC ships every sequence
as a folder of JPEG frames recorded at 25 fps, 960x540. This script turns each folder into a browser-playable
MP4 (H.264, yuv420p, faststart) with ffmpeg.

Usage:
    python scripts/detrac_to_mp4.py --images data/raw/ua-detrac/Insight-MVT_Annotation_Test \
        --out data/raw/ua-detrac/mp4 --sequences MVI_39031 MVI_39051 MVI_39211
    python scripts/detrac_to_mp4.py --images ... --out ... --all --max-seconds 60
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

FPS = 25
FRAME_PATTERN = re.compile(r"img(\d{5})\.jpg$")


def frame_count(folder: Path) -> int:
    return sum(1 for p in folder.iterdir() if FRAME_PATTERN.search(p.name))


def convert(sequence_dir: Path, output: Path, max_seconds: float | None, crf: int) -> Path:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Không tìm thấy ffmpeg. Cài ffmpeg (https://ffmpeg.org/download.html) rồi chạy lại.")
    frames = frame_count(sequence_dir)
    if frames == 0:
        raise SystemExit(f"{sequence_dir} không có ảnh dạng img00001.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(FPS),
        "-start_number", "1",
        "-i", str(sequence_dir / "img%05d.jpg"),
    ]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",  # browsers only play 4:2:0 H.264
        "-movflags", "+faststart",  # metadata first: seeking works while streaming
        str(output),
    ]
    subprocess.run(cmd, check=True)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="Thư mục chứa các thư mục MVI_xxxxx")
    parser.add_argument("--out", type=Path, required=True, help="Thư mục ghi file MP4")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sequences", nargs="+", help="Tên sequence, ví dụ MVI_39031")
    group.add_argument("--all", action="store_true", help="Chuyển mọi sequence trong --images")
    parser.add_argument("--max-seconds", type=float, default=None, help="Cắt mỗi clip tối đa N giây")
    parser.add_argument("--crf", type=int, default=23, help="Chất lượng H.264 (thấp hơn = nét hơn, file lớn hơn)")
    args = parser.parse_args(argv)

    names = sorted(p.name for p in args.images.iterdir() if p.is_dir()) if args.all else args.sequences
    for name in names:
        folder = args.images / name
        if not folder.is_dir():
            print(f"[bỏ qua] không có thư mục {folder}", file=sys.stderr)
            continue
        out = convert(folder, args.out / f"{name}.mp4", args.max_seconds, args.crf)
        seconds = frame_count(folder) / FPS
        if args.max_seconds:
            seconds = min(seconds, args.max_seconds)
        print(f"[ok] {name}: {seconds:.1f} giây → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
