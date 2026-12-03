"""Step 3 — provenance manifest of the UA-DETRAC videos, through the original scripts/build_manifest.py.

1. Runs the original tool unchanged (subprocess) on data/processed/videos → data/manifest.detrac.csv:
   sha256, bytes, source, licence, url, retrieved_at. It is idempotent by design (keeps known rows, re-checks
   their sha256 and refuses a file that changed). Its lat/lng/recorded_at columns stay empty on purpose: for
   UA-DETRAC they would be simulated values, and that CSV is the proof that the data is real and traceable.
2. Enriches each of the chosen sequences into data/manifest.detrac.jsonl (one JSON object per line):
   video and annotation paths, fps, frame_count, duration, resolution and codec (ffprobe), sha256 and provenance
   (from the CSV), annotation facts (XML), and the SIMULATED location / recorded_at of detrac_locations.json,
   each flagged ``is_synthetic``. Paths are relative to the manifest folder (backend/data on the host, /data in
   the containers). The file is rewritten atomically with deterministic content: re-runs give the same bytes.

Usage:
    python -X utf8 scripts/detrac/detrac_manifest_adapter.py [--sequences MVI_20011 ...] [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the source tree (scripts/, trafficlens/)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I: add this folder explicitly

from detrac_common import (  # noqa: E402
    DEFAULT_FPS,
    Sequence,
    data_dir,
    dod,
    ffprobe_video,
    frame_numbers,
    load_config,
    load_sequences,
    parse_annotation,
    ratio,
    rel_to_data,
    run_original,
    use_utf8_output,
    write_text_atomic,
)

SOURCE = "ua-detrac"
LICENSE = "UA-DETRAC, research use; cite Wen et al., CVIU 2020"
URL = "https://sites.google.com/view/daweidu/projects/ua-detrac"
NOTES = ("UA-DETRAC train sequence (DETRAC-Images + DETRAC-Train-Annotations-XML) -> MP4 H.264; "
         "no GPS / capture time in UA-DETRAC: location and time in manifest.detrac.jsonl are simulated")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def entry(seq: Sequence, row: dict[str, str], default_fps: float) -> dict:
    probe = ffprobe_video(seq.video_path, count_frames=False)
    st = probe["stream"]
    ann = parse_annotation(seq.xml_path)
    types = Counter()
    first_type: dict[int, str] = {}
    for box in ann.boxes:
        first_type.setdefault(box.track_id, box.vehicle_type)
    types.update(first_type.values())
    fps = ratio(st.get("r_frame_rate")) or ann.fps or default_fps
    frames = int(st.get("nb_frames") or 0)
    return {
        "sequence": seq.name,
        "camera_id": seq.camera_id,
        "name": seq.title,
        "video": rel_to_data(seq.video_path),
        "annotation": rel_to_data(seq.xml_path),
        "images": rel_to_data(seq.raw_dir),
        "fps": fps,
        "fps_source": "xml" if ann.fps else "ua-detrac default (25)",
        "frame_count": frames,
        "duration_s": round(frames / fps, 3) if fps else None,
        "resolution": {"width": st.get("width"), "height": st.get("height")},
        "codec": {"name": st.get("codec_name"), "profile": st.get("profile"), "pix_fmt": st.get("pix_fmt"),
                  "color_range": st.get("color_range")},
        "sha256": row["sha256"],
        "bytes": int(row["bytes"]),
        "provenance": {"manifest_csv": "manifest.detrac.csv", "file": row["file"], "source": row["source"],
                       "license": row["license"], "url": row["url_or_contact"], "retrieved_at": row["retrieved_at"]},
        "annotation_summary": {
            "weather": ann.weather, "camera_state": ann.camera_state, "annotated_frames": len(ann.density),
            "vehicles": ann.vehicles, "vehicle_types": dict(sorted(types.items())),
            "mean_vehicles_per_frame": round(sum(ann.density.values()) / max(len(ann.density), 1), 2),
            "ignored_regions": ann.ignored_regions,
        },
        "location": {"lat": seq.lat, "lng": seq.lng, "intersection": seq.intersection,
                     "osm_nodes": list(seq.osm_nodes), "is_synthetic": True},
        "recorded_at": seq.recorded_at.isoformat(),
        "recorded_at_is_synthetic": True,
    }


def check(manifest: Path, sequences: list[Sequence]) -> bool:
    base = manifest.parent
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if manifest.exists() else []
    by_seq = {e["sequence"]: e for e in lines}
    ok = dod(len(lines) == len(sequences) and set(by_seq) == {s.name for s in sequences},
             f"{manifest.name}: {len(lines)} entry cho {', '.join(sorted(by_seq)) or '-'}")
    for seq in sequences:
        e = by_seq.get(seq.name)
        if e is None:
            ok = False
            continue
        video, annotation, images = base / e["video"], base / e["annotation"], base / e["images"]
        jpg = len(frame_numbers(images))
        res = e.get("resolution") or {}
        problems = [
            *(["video không tồn tại"] if not video.is_file() else []),
            *(["annotation không tồn tại"] if not annotation.is_file() else []),
            *([f"frame_count {e.get('frame_count')} ≠ {jpg} ảnh"] if e.get("frame_count") != jpg else []),
            *(["thiếu fps"] if not e.get("fps") else []),
            *(["thiếu resolution"] if not (res.get("width") and res.get("height")) else []),
            *(["sha256 khác file thật"] if video.is_file() and sha256(video) != e.get("sha256") else []),
        ]
        ok &= dod(not problems, f"{seq.name}: video={e['video']} annotation={e['annotation']} fps={e.get('fps')} "
                                f"frame_count={e.get('frame_count')} resolution={res.get('width')}x{res.get('height')}"
                                + (f" → {'; '.join(problems)}" if problems else ""))
    return ok


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", nargs="+", help="Mặc định: mọi sequence trong detrac_locations.json")
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra manifest đã có")
    args = parser.parse_args(argv)

    sequences = load_sequences(args.sequences)
    root = data_dir()
    csv_path, jsonl_path = root / "manifest.detrac.csv", root / "manifest.detrac.jsonl"
    if not args.check:
        missing = [s.name for s in sequences if not s.video_path.is_file()]
        if missing:
            raise SystemExit(f"[LỖI] Chưa có MP4 của {', '.join(missing)}. Chạy bước 2 (detrac_to_mp4.py) trước.")
        # 1. The original tool, unchanged.
        run_original("build_manifest", "--root", str(sequences[0].video_path.parent), "--manifest", str(csv_path),
                     "--source", SOURCE, "--license", LICENSE, "--url", URL, "--notes", NOTES)
        # 2. Enrich the rows of the chosen sequences.
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows = {r["file"]: r for r in csv.DictReader(fh)}
        default_fps = float(load_config().get("fps_default", DEFAULT_FPS))
        entries = []
        for seq in sequences:
            row = rows.get(rel_to_data(seq.video_path))
            if row is None:
                raise SystemExit(f"[LỖI] {csv_path.name} không có dòng cho {rel_to_data(seq.video_path)}")
            entries.append(entry(seq, row, default_fps))
        write_text_atomic(jsonl_path, "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in entries))
        print(f"[ok] {len(entries)} entry → {jsonl_path}")
    return 0 if check(jsonl_path, sequences) else 1


if __name__ == "__main__":
    raise SystemExit(main())
