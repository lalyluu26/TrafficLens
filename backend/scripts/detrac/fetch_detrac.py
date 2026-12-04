"""Step 1 — images (.jpg) and XML labels of the chosen UA-DETRAC sequences into data/raw/detrac/<SEQ>/.

Never the whole dataset (~15 GB). Sources, in this order:
  1. files already in place and complete: nothing to do (idempotent);
  2. the official archives, already downloaded, in --zip-dir (default $DETRAC_ZIP_DIR, else ~/Downloads):
     DETRAC-Images.zip or DETRAC-train-data.zip (frames) and DETRAC-Train-Annotations-XML.zip (labels).
     Only the members of the chosen sequences are read (random access in the zip, nothing else is extracted).
     Archives are untrusted input: every output name is rebuilt from a strict pattern (no path from the zip is
     used), each file is written atomically (.part + rename) and the zip CRC is checked while reading;
  3. otherwise stop and print how to download by hand: no remote mirror, no retry loop.

Layout: data/raw/detrac/<SEQ>/imgXXXXX.jpg and data/raw/detrac/<SEQ>/<SEQ>.xml

Usage:
    python -X utf8 scripts/detrac/fetch_detrac.py [--zip-dir DIR] [--sequences MVI_20011 ...] [--check]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ in the source tree (scripts/, trafficlens/)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I: add this folder explicitly

from detrac_common import (  # noqa: E402
    FRAME_RE,
    Sequence,
    dod,
    frame_numbers,
    jpeg_size,
    load_sequences,
    parse_annotation,
    use_utf8_output,
)

MAX_JPEG_BYTES = 20 * 1024 * 1024  # a UA-DETRAC frame is ~80 KB: anything this big is not a frame
MAX_XML_BYTES = 200 * 1024 * 1024
PROJECT_PAGE = "https://sites.google.com/view/daweidu/projects/ua-detrac"

MANUAL = """
[DỪNG] Thiếu dữ liệu UA-DETRAC cho: {missing}
       Không có nguồn tự động khả dụng (đã tìm các file *DETRAC*.zip trong: {zip_dir}).
Tải thủ công — chỉ cần 2 file, KHÔNG cần giải nén cả bộ (~15 GB):
  1. Trang dự án UA-DETRAC: {page}
       • DETRAC-Images.zip (hoặc DETRAC-train-data.zip): ảnh từng khung hình
       • DETRAC-Train-Annotations-XML.zip: nhãn XML (~12 MB)
  2. Để các file .zip trong một thư mục rồi chạy lại:
       python -X utf8 scripts/detrac/fetch_detrac.py --zip-dir <thư mục chứa zip>
     hoặc: DETRAC_ZIP_DIR=<thư mục> scripts/run_detrac_pipeline.sh
  Script chỉ đọc đúng các sequence cần ({wanted}), khoảng 150 MB.
"""


def index_archives(zip_dir: Path, wanted: set[str]) -> dict[str, dict]:
    """seq -> {"frames": {num: (zip, info)}, "xml": (zip, info) | None}, from the zip central directories only."""
    found: dict[str, dict] = {seq: {"frames": {}, "xml": None} for seq in wanted}
    if not zip_dir.is_dir():
        return found
    for zpath in sorted(zip_dir.glob("*.zip")):
        if "detrac" not in zpath.name.lower():
            continue
        try:
            with zipfile.ZipFile(zpath) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    parts = info.filename.replace("\\", "/").split("/")
                    leaf = parts[-1]
                    if len(parts) >= 2 and parts[-2] in wanted and (m := FRAME_RE.match(leaf)):
                        found[parts[-2]]["frames"].setdefault(int(m.group(1)), (zpath, info))
                    elif leaf.endswith(".xml") and leaf[:-4] in wanted and found[leaf[:-4]]["xml"] is None:
                        found[leaf[:-4]]["xml"] = (zpath, info)
        except (zipfile.BadZipFile, OSError) as exc:
            print(f"[bỏ qua] {zpath.name}: {exc}")
    return found


def copy_member(archives: dict[Path, zipfile.ZipFile], zpath: Path, info: zipfile.ZipInfo, target: Path,
                limit: int) -> bool:
    """Write one member to ``target`` (name chosen by the caller). False when already complete."""
    if target.exists() and target.stat().st_size == info.file_size:
        return False
    if info.file_size > limit:
        raise SystemExit(f"[LỖI] {zpath.name}:{info.filename} lớn bất thường ({info.file_size} byte), dừng lại.")
    zf = archives.get(zpath) or archives.setdefault(zpath, zipfile.ZipFile(zpath))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with zf.open(info) as src, part.open("wb") as dst:  # ZipExtFile checks the CRC at end of member
        shutil.copyfileobj(src, dst, 1024 * 1024)
    os.replace(part, target)
    return True


def is_complete(seq: Sequence) -> bool:
    nums = frame_numbers(seq.raw_dir)
    return bool(nums) and nums == list(range(1, len(nums) + 1)) and seq.xml_path.is_file()


def validate(seq: Sequence, expected_frames: int | None) -> tuple[bool, list[str]]:
    nums = frame_numbers(seq.raw_dir)
    contiguous = bool(nums) and nums == list(range(1, len(nums) + 1))
    others = sorted(p.name for p in seq.raw_dir.iterdir() if not (FRAME_RE.match(p.name) or p == seq.xml_path)) \
        if seq.raw_dir.is_dir() else []
    try:
        ann = parse_annotation(seq.xml_path)
        xml_state = "ok" if ann.name == seq.name else f"tên sai ({ann.name})"
        xml_frames, weather = ann.frames, ann.weather or "?"
    except (OSError, ValueError, SyntaxError) as exc:  # ET.ParseError is a SyntaxError
        xml_state, xml_frames, weather = f"lỗi: {exc}", 0, "?"
    size = "-"
    if nums:
        width, height = jpeg_size(seq.raw_dir / f"img{nums[0]:05d}.jpg")
        size = f"{width}x{height}"
    count_ok = expected_frames is None or len(nums) == expected_frames
    ok = contiguous and count_ok and xml_state == "ok" and 0 < xml_frames <= len(nums) and not others
    total = sum(p.stat().st_size for p in seq.raw_dir.iterdir()) if seq.raw_dir.is_dir() else 0
    row = [seq.name, str(len(nums)), f"{nums[0] if nums else 0}..{nums[-1] if nums else 0}",
           "có" if contiguous else "KHÔNG", xml_state, str(xml_frames), weather, size, f"{total / 1e6:.1f} MB",
           "PASS" if ok else "FAIL" + (f" (thừa: {', '.join(others[:3])})" if others else "")]
    return ok, row


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(os.environ.get("DETRAC_ZIP_DIR") or Path.home() / "Downloads"),
                        help="Thư mục chứa DETRAC-Images.zip / DETRAC-Train-Annotations-XML.zip")
    parser.add_argument("--sequences", nargs="+", help="Mặc định: mọi sequence trong detrac_locations.json")
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra, không giải nén")
    args = parser.parse_args(argv)

    sequences = load_sequences(args.sequences)
    expected: dict[str, int] = {}
    todo = [s for s in sequences if not is_complete(s)]
    if todo and not args.check:
        index = index_archives(args.zip_dir, {s.name for s in todo})
        missing = [s.name for s in todo if not index[s.name]["frames"] or index[s.name]["xml"] is None]
        if missing:
            print(MANUAL.format(missing=", ".join(missing), zip_dir=args.zip_dir, page=PROJECT_PAGE,
                                wanted=", ".join(s.name for s in sequences)))
            return 2
        archives: dict[Path, zipfile.ZipFile] = {}
        try:
            for seq in todo:
                entry = index[seq.name]
                expected[seq.name] = len(entry["frames"])
                written = sum(
                    copy_member(archives, zpath, info, seq.raw_dir / f"img{num:05d}.jpg", MAX_JPEG_BYTES)
                    for num, (zpath, info) in sorted(entry["frames"].items())
                )
                zpath, info = entry["xml"]
                written += copy_member(archives, zpath, info, seq.xml_path, MAX_XML_BYTES)
                sources = sorted({z.name for z, _ in entry["frames"].values()} | {zpath.name})
                print(f"[ok] {seq.name}: ghi {written} file từ {', '.join(sources)}")
        finally:
            for zf in archives.values():
                zf.close()
    for seq in sequences:
        if seq not in todo:
            print(f"[ok] {seq.name}: đã có đủ trong {seq.raw_dir} (bỏ qua giải nén)")

    header = ["sequence", "jpg", "khung", "liên tục", "xml", "khung XML", "thời tiết", "ảnh", "dung lượng", "kết quả"]
    rows = []
    all_ok = True
    for seq in sequences:
        ok, row = validate(seq, expected.get(seq.name))
        all_ok &= ok
        rows.append(row)
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for r in [header, *rows]:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))
    dod(all_ok, f"{sum(r[-1] == 'PASS' for r in rows)}/{len(rows)} sequence có đủ ảnh liên tục + đúng 1 XML hợp lệ")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
