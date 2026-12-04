"""Convert UA-DETRAC XML annotations into MOTChallenge ground truth (for TrackEval: HOTA, MOTA, IDF1).

UA-DETRAC annotation (one XML per sequence)::

    <sequence name="MVI_39031">
      <ignored_region><box left=".." top=".." width=".." height=".."/></ignored_region>
      <frame num="1"><target_list>
        <target id="1"><box left=".." top=".." width=".." height=".."/>
          <attribute vehicle_type="car" truncation_ratio="0" .../></target>
      </target_list></frame>
    </sequence>

Output per sequence::

    <out>/<seq>/gt/gt.txt          frame,id,left,top,width,height,1,class,visibility
    <out>/<seq>/ignored_regions.txt left,top,width,height
    <out>/<seq>/seqinfo.ini        (TrackEval / MOTChallenge format)
    <out>/summary.csv              sequence, frames, vehicles, boxes, per-type counts

Usage:
    python scripts/detrac_xml_to_mot.py --xml data/raw/ua-detrac/DETRAC-Test-Annotations-XML --out data/ground_truth/mot
"""

from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# UA-DETRAC types → TrafficLens canonical types (others/van are kept but mapped where sensible).
TYPE_MAP = {"car": "car", "bus": "bus", "van": "car", "others": "truck", "truck": "truck"}
CLASS_ID = {"car": 3, "bus": 6, "truck": 8}  # stable numeric ids for the MOT class column
FPS = 25
WIDTH, HEIGHT = 960, 540


@dataclass
class SequenceGT:
    name: str
    rows: list[tuple] = field(default_factory=list)
    ignored: list[tuple[float, float, float, float]] = field(default_factory=list)
    frames: int = 0
    vehicles: set[int] = field(default_factory=set)
    types: Counter = field(default_factory=Counter)
    raw_types: dict[int, str] = field(default_factory=dict)


def _box(el: ET.Element) -> tuple[float, float, float, float]:
    return tuple(float(el.get(k, 0)) for k in ("left", "top", "width", "height"))  # type: ignore[return-value]


def parse(path: Path) -> SequenceGT:
    root = ET.parse(path).getroot()
    gt = SequenceGT(name=root.get("name") or path.stem)
    for box in root.iterfind("./ignored_region/box"):
        gt.ignored.append(_box(box))
    for frame in root.iterfind("./frame"):
        num = int(frame.get("num", 0))
        gt.frames = max(gt.frames, num)
        for target in frame.iterfind("./target_list/target"):
            tid = int(target.get("id", 0))
            box_el = target.find("box")
            if box_el is None:
                continue
            attr = target.find("attribute")
            raw_type = (attr.get("vehicle_type") if attr is not None else None) or "others"
            vtype = TYPE_MAP.get(raw_type, "car")
            truncation = float(attr.get("truncation_ratio", 0)) if attr is not None else 0.0
            left, top, width, height = _box(box_el)
            gt.rows.append((num, tid, left, top, width, height, 1, CLASS_ID[vtype], round(1.0 - truncation, 3)))
            if tid not in gt.vehicles:
                gt.vehicles.add(tid)
                gt.types[vtype] += 1
                gt.raw_types[tid] = raw_type
    gt.rows.sort(key=lambda r: (r[0], r[1]))
    return gt


def write(gt: SequenceGT, out: Path) -> None:
    folder = out / gt.name
    (folder / "gt").mkdir(parents=True, exist_ok=True)
    with (folder / "gt" / "gt.txt").open("w", newline="") as fh:
        writer = csv.writer(fh)
        for row in gt.rows:
            writer.writerow(row)
    with (folder / "ignored_regions.txt").open("w", newline="") as fh:
        csv.writer(fh).writerows(gt.ignored)
    (folder / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={gt.name}\nimDir=img1\nframeRate={FPS}\nseqLength={gt.frames}\n"
        f"imWidth={WIDTH}\nimHeight={HEIGHT}\nimExt=.jpg\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml", type=Path, required=True, help="Thư mục chứa MVI_xxxxx.xml (hoặc một file .xml)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", nargs="*", help="Chỉ chuyển các sequence này")
    args = parser.parse_args(argv)

    files = [args.xml] if args.xml.is_file() else sorted(args.xml.glob("*.xml"))
    if args.sequences:
        files = [f for f in files if f.stem in set(args.sequences)]
    if not files:
        raise SystemExit(f"Không thấy file XML nào trong {args.xml}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "summary.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", "frames", "seconds", "vehicles", "boxes", "car", "bus", "truck"])
        for path in files:
            gt = parse(path)
            write(gt, args.out)
            writer.writerow([gt.name, gt.frames, round(gt.frames / FPS, 1), len(gt.vehicles), len(gt.rows),
                             gt.types["car"], gt.types["bus"], gt.types["truck"]])
            print(f"[ok] {gt.name}: {gt.frames} khung hình, {len(gt.vehicles)} xe, {len(gt.rows)} khung bao")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
