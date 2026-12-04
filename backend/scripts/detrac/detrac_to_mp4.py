"""Step 2 — UA-DETRAC image sequences → browser-playable MP4 (H.264 libx264, yuv420p, faststart).

Adapter around the original scripts/detrac_to_mp4.py (loaded by file path, never edited): its ``convert()``
does the encoding. Around it, this wrapper adds what the DETRAC pipeline needs:
  • fps from the XML when it declares one, else 25 (UA-DETRAC), handed to the original through its FPS constant;
  • the original resolution (no scaling), checked against the first JPEG (960x540 for UA-DETRAC);
  • output data/processed/videos/<SEQ>.mp4, encoded to <SEQ>.tmp.mp4 first and renamed only once verified;
  • idempotence: an MP4 that already passes the check is kept. Re-encoding would change its sha256, and the
    provenance manifest of step 3 (original build_manifest.py) refuses a file whose sha256 changed;
  • DoD: ffprobe decodes every frame; codec h264, pix_fmt yuv420p, same size and fps,
    nb_frames == nb_read_frames == number of JPEG frames, nothing on stderr.

Usage:
    python -X utf8 scripts/detrac/detrac_to_mp4.py [--sequences MVI_20011 ...] [--crf 23] [--force] [--check]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the source tree (scripts/, trafficlens/)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I: add this folder explicitly

from detrac_common import (  # noqa: E402
    DEFAULT_FPS,
    Sequence,
    dod,
    ffprobe_video,
    frame_numbers,
    jpeg_size,
    load_config,
    load_original,
    load_sequences,
    parse_annotation,
    ratio,
    require_tool,
    use_utf8_output,
)

YUV420 = {"yuv420p", "yuvj420p"}


def source_facts(seq: Sequence, default_fps: float) -> tuple[int, tuple[int, int], float, str]:
    frames = frame_numbers(seq.raw_dir)
    if not frames:
        raise SystemExit(f"[LỖI] {seq.raw_dir} không có ảnh img00001.jpg... Chạy bước 1 (fetch_detrac.py) trước.")
    if frames != list(range(1, len(frames) + 1)):
        raise SystemExit(f"[LỖI] {seq.name}: ảnh không liên tục từ img00001.jpg")
    ann = parse_annotation(seq.xml_path)
    fps, origin = (ann.fps, "XML") if ann.fps else (default_fps, "mặc định UA-DETRAC")
    return len(frames), jpeg_size(seq.raw_dir / "img00001.jpg"), fps, origin


def verify(video: Path, frames: int, size: tuple[int, int], fps: float) -> tuple[list[str], dict]:
    """Problems found by ffprobe (empty list = valid) and the facts it reported."""
    if not video.is_file():
        return ["chưa có file"], {}
    probe = ffprobe_video(video, count_frames=True)
    st = probe["stream"]
    problems = []
    if probe["returncode"] != 0 or probe["stderr"]:
        problems.append(f"ffprobe báo lỗi: {probe['stderr'][:200] or probe['returncode']}")
    if st.get("codec_name") != "h264":
        problems.append(f"codec {st.get('codec_name')} (cần h264)")
    # 8-bit 4:2:0, what browsers play. FFmpeg >= 7 keeps the full range of the JPEG frames as a flag, which
    # ffprobe reports as "yuvj420p" (same layout, color_range=pc) although the original asks for yuv420p.
    if st.get("pix_fmt") not in YUV420:
        problems.append(f"pix_fmt {st.get('pix_fmt')} (cần 4:2:0: yuv420p)")
    if (st.get("width"), st.get("height")) != size:
        problems.append(f"kích thước {st.get('width')}x{st.get('height')} (cần {size[0]}x{size[1]})")
    if abs(ratio(st.get("r_frame_rate")) - fps) > 0.01:
        problems.append(f"fps {st.get('r_frame_rate')} (cần {fps:g})")
    nb_frames, nb_read = int(st.get("nb_frames") or 0), int(st.get("nb_read_frames") or 0)
    if nb_frames != frames or nb_read != frames:
        problems.append(f"nb_frames={nb_frames}, nb_read_frames={nb_read} (cần {frames})")
    return problems, st


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", help="Mặc định: mọi sequence trong detrac_locations.json")
    parser.add_argument("--crf", type=int, default=23, help="Chất lượng H.264, như script gốc")
    parser.add_argument("--force", action="store_true", help="Mã hóa lại kể cả khi MP4 đã hợp lệ")
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra bằng ffprobe")
    args = parser.parse_args(argv)

    default_fps = float(load_config().get("fps_default", DEFAULT_FPS))
    original = load_original("detrac_to_mp4")  # scripts/detrac_to_mp4.py, unchanged
    ffmpeg = require_tool("ffmpeg")
    require_tool("ffprobe")
    # The original calls "ffmpeg" by name: make the one found here visible on PATH for this process only.
    os.environ["PATH"] = str(Path(ffmpeg).parent) + os.pathsep + os.environ.get("PATH", "")

    rows, all_ok = [], True
    for seq in load_sequences(args.sequences):
        frames, size, fps, fps_origin = source_facts(seq, default_fps)
        video = seq.video_path
        problems, _ = verify(video, frames, size, fps) if video.exists() else (["chưa có file"], {})
        if args.check:
            pass
        elif problems or args.force:
            tmp = video.with_name(f"{seq.name}.tmp.mp4")
            if original.FPS != fps:  # the original encodes at its module constant FPS (25)
                print(f"[i] {seq.name}: fps {fps:g} ({fps_origin}) thay cho {original.FPS} của script gốc")
                original.FPS = fps
            print(f"[..] {seq.name}: {frames} ảnh {size[0]}x{size[1]} @ {fps:g} fps ({fps_origin}) → {video.name}")
            original.convert(seq.raw_dir, tmp, None, args.crf)
            tmp_problems, _ = verify(tmp, frames, size, fps)
            if tmp_problems:
                raise SystemExit(f"[LỖI] {seq.name}: MP4 vừa tạo không đạt: {'; '.join(tmp_problems)} (giữ {tmp})")
            os.replace(tmp, video)
        else:
            print(f"[ok] {seq.name}: {video.name} đã hợp lệ, giữ nguyên (sha256 không đổi)")
        problems, st = verify(video, frames, size, fps)
        ok = not problems
        all_ok &= ok
        rows.append([
            seq.name, str(frames), str(st.get("nb_frames", "-")), str(st.get("nb_read_frames", "-")),
            str(st.get("codec_name", "-")), str(st.get("profile", "-")),
            f"{st.get('pix_fmt', '-')}/{st.get('color_range', '-')}",
            f"{st.get('width', '-')}x{st.get('height', '-')}", str(st.get("r_frame_rate", "-")),
            f"{float(st.get('duration') or 0):.2f}s", f"{video.stat().st_size / 1e6:.1f} MB" if video.exists() else "-",
            "PASS" if ok else "FAIL: " + "; ".join(problems),
        ])
    header = ["sequence", "jpg", "nb_frames", "nb_read", "codec", "profile", "pix_fmt/range", "size", "fps", "duration",
              "size_MB", "kết quả"]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for r in [header, *rows]:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))
    dod(all_ok, f"{sum(r[-1] == 'PASS' for r in rows)}/{len(rows)} MP4 hợp lệ (ffprobe giải mã đủ khung, khớp số ảnh JPG)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
