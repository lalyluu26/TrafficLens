"""Record the provenance of every raw video: sha256, source, licence, where it came from, when.

The manifest is what proves to the examiners that results come from real, traceable data.
Re-running is idempotent: existing rows are kept (and their sha256 re-checked), new files are appended.

Usage:
    python scripts/build_manifest.py --root data/raw/ua-detrac/mp4 --manifest data/raw/manifest.csv \
        --source ua-detrac --license "UA-DETRAC: research use, cite Wen et al. CVIU 2020" \
        --url "https://sites.google.com/view/daweidu/projects/ua-detrac"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = [
    "file", "sha256", "bytes", "source", "license", "url_or_contact", "retrieved_at",
    "recorded_at", "camera_id", "lat", "lng", "recorder", "notes",
]
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi"}


def sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def load(manifest: Path) -> list[dict[str, str]]:
    if not manifest.exists():
        return []
    with manifest.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Thư mục chứa video cần ghi nhận")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", required=True, help="ua-detrac | cityflow | self | ...")
    parser.add_argument("--license", required=True)
    parser.add_argument("--url", default="", help="Link tải hoặc người liên hệ")
    parser.add_argument("--recorder", default="")
    parser.add_argument("--notes", default="")
    args = parser.parse_args(argv)

    rows = load(args.manifest)
    base = args.manifest.parent.resolve()
    known = {r["file"]: r for r in rows}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = verified = 0
    for path in sorted(p for p in args.root.rglob("*") if p.suffix.lower() in VIDEO_EXT):
        rel = path.resolve().relative_to(base).as_posix() if base in path.resolve().parents else path.as_posix()
        digest = sha256(path)
        if rel in known:
            if known[rel]["sha256"] != digest:
                raise SystemExit(f"[LỖI] {rel} đã thay đổi so với manifest (sha256 khác). Không ghi đè dữ liệu gốc.")
            verified += 1
            continue
        rows.append({
            "file": rel, "sha256": digest, "bytes": str(path.stat().st_size), "source": args.source,
            "license": args.license, "url_or_contact": args.url, "retrieved_at": now, "recorded_at": "",
            "camera_id": "", "lat": "", "lng": "", "recorder": args.recorder, "notes": args.notes,
        })
        added += 1
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in COLUMNS})
    print(f"[ok] thêm {added} file, kiểm tra lại {verified} file → {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
