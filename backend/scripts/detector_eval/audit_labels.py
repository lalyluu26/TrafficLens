"""Audit the local detection labels and render GT-only contact sheets, without inference."""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_yolov8n import ignored, load_sequence, sha256


def audit(input_dir, output_dir):
    import cv2
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    result = {"scope": "Local JPG/XML structural audit; sampled visual review is separate",
              "sequences": [], "errors": [], "missing_ground_truth_classes": ["person", "motorcycle", "bicycle"],
              "input_checksums_verified": True}
    for item in manifest["files"]:
        if sha256(input_dir / item["path"]) != item["sha256"]:
            result["input_checksums_verified"] = False
            result["errors"].append(f"Checksum mismatch: {item['path']}")
    sheets = []
    for name in manifest["sequences"]:
        folder = input_dir / "raw" / name
        gts, regions, images = load_sequence(folder)
        numbers = sorted(gts)
        errors = []
        if numbers != list(range(1, max(numbers) + 1)):
            errors.append("Frame IDs are not contiguous from 1")
        raw_counts, kept_counts, ignored_counts = Counter(), Counter(), Counter()
        ids, kept_ids = defaultdict(set), defaultdict(set)
        outside, nonintersecting, decoded = 0, 0, 0
        selected = {numbers[0], numbers[len(numbers) // 2], numbers[-1]}
        for path in images:
            number = int(path.stem[3:])
            image = cv2.imread(str(path))
            if image is None:
                errors.append(f"Cannot decode {path.name}")
                continue
            decoded += 1
            height, width = image.shape[:2]
            if (width, height) != (960, 540):
                errors.append(f"Unexpected image shape {path.name}: {width}x{height}")
            target_ids = [target["id"] for target in gts[number]]
            if len(target_ids) != len(set(target_ids)):
                errors.append(f"Duplicate target ID at frame {number}")
            for target in gts[number]:
                box = target["box"]
                x1, y1, x2, y2 = box
                raw = target["raw_type"]
                raw_counts[raw] += 1
                ids[raw].add(target["id"])
                if not all(math.isfinite(v) for v in box) or x2 <= x1 or y2 <= y1:
                    errors.append(f"Invalid box at frame {number}, ID {target['id']}")
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    outside += 1
                if min(x2, width) <= max(x1, 0) or min(y2, height) <= max(y1, 0):
                    nonintersecting += 1
                    errors.append(f"Box completely outside image at frame {number}, ID {target['id']}")
                if ignored(box, regions):
                    ignored_counts[raw] += 1
                else:
                    kept_counts[raw] += 1
                    kept_ids[raw].add(target["id"])
            if number in selected:
                overlay = image.copy()
                for region in regions:
                    x1, y1, x2, y2 = map(round, region)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 80, 80), -1)
                image = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
                for target in gts[number]:
                    x1, y1, x2, y2 = map(round, target["box"])
                    color = (160, 160, 160) if ignored(target["box"], regions) else (0, 255, 0)
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    label = f"{target['raw_type']} #{target['id']}"
                    cv2.putText(image, label, (max(0, x1), max(20, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
                cv2.putText(image, f"{name} frame {number}: GT only / green=scored, grey=ignored",
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                filename = f"gt_{name}_{number:05d}.jpg"
                if not cv2.imwrite(str(output_dir / filename), image):
                    raise OSError(f"Cannot write {filename}")
                sheets.append(cv2.resize(image, (640, 360)))
        root = ET.parse(folder / (name + ".xml")).getroot()
        density_mismatches = []
        for frame in root.findall("frame"):
            density = frame.get("density")
            if density is not None and int(density) != len(frame.findall("./target_list/target")):
                density_mismatches.append(int(frame.get("num")))
        item = {"sequence": name, "images": len(images), "decoded_images": decoded, "xml_frames": len(gts),
                "frame_ids_contiguous_from_1": numbers == list(range(1, max(numbers) + 1)),
                "gt_boxes_by_raw_type": dict(raw_counts), "scored_gt_boxes_by_raw_type": dict(kept_counts),
                "ignored_gt_boxes_by_raw_type": dict(ignored_counts),
                "gt_vehicles_by_raw_type": {key: len(value) for key, value in ids.items()},
                "scored_gt_vehicles_by_raw_type": {key: len(value) for key, value in kept_ids.items()},
                "ignored_regions": len(regions), "boxes_extending_outside_image": outside,
                "boxes_completely_outside_image": nonintersecting, "density_mismatch_frames": density_mismatches,
                "visual_sample_frame_ids": sorted(selected), "errors": errors}
        result["sequences"].append(item)
        result["errors"].extend(f"{name}: {error}" for error in errors)
    result["structural_status"] = "PASS" if not result["errors"] else "FAIL"
    (output_dir / "label_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if sheets:
        if len(sheets) % 2:
            sheets.append(np.zeros_like(sheets[0]))
        contact = np.vstack([np.hstack(sheets[index:index + 2]) for index in range(0, len(sheets), 2)])
        if not cv2.imwrite(str(output_dir / "gt_contact_sheet.jpg"), contact):
            raise OSError("Cannot write GT contact sheet")
    report = ["# Kiểm tra nhãn detection", "", f"Kiểm tra cấu trúc: **{result['structural_status']}**.", "",
              "| Chuỗi | Ảnh đọc được / XML frame | Box GT trước bỏ qua | Xe GT trước bỏ qua | Box GT được chấm |",
              "|---|---:|---:|---:|---:|"]
    for item in result["sequences"]:
        report.append(f"| {item['sequence']} | {item['decoded_images']} / {item['xml_frames']} | "
                      f"{sum(item['gt_boxes_by_raw_type'].values())} | "
                      f"{sum(item['gt_vehicles_by_raw_type'].values())} | "
                      f"{sum(item['scored_gt_boxes_by_raw_type'].values())} |")
    report.extend(["", "- Tất cả JPG phải có frame tương ứng trong XML, đọc được và đúng 960×540.",
                   "- Kiểm tra ID trùng trong frame, tọa độ hữu hạn, diện tích box dương và box giao ảnh.",
                   "- Box vượt biên được đếm riêng; không tự cắt/sửa nhãn gốc.",
                   "- Gói checksum được đối chiếu với manifest trước khi chấm.",
                   "- Nhãn gốc chỉ bao gồm car/van/bus/others; không có GT đầy đủ cho người, xe máy, xe đạp.",
                   "- PASS cấu trúc không chứng minh không bỏ sót đối tượng thật. Ảnh GT được xuất để kiểm tra trực quan.",
                   "- Không dùng các track YOLO tạo ra làm nhãn chuẩn để chấm chính YOLO.", ""])
    (output_dir / "label_audit.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["errors"]:
        raise SystemExit("Label audit failed; do not evaluate until resolved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.input, args.output)
