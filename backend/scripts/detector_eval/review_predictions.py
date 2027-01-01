"""Render unmatched boxes from an existing evaluation, without running models or changing labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_yolov8n import CLASSES, ignored, iou, load_sequence, match


def review(input_dir, result_dir, output_dir, classes=None):
    import cv2
    import numpy as np

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output must be new or empty: {output_dir}")
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    threshold = metrics["configuration"]["operating_conf"]
    classes = tuple(classes or metrics["configuration"].get("classes", ["car", "bus"]))
    records = [json.loads(line) for line in (result_dir / "predictions.jsonl").read_text().splitlines()]
    names = sorted({row["sequence"] for row in records})
    original = {name: load_sequence(input_dir / "raw" / name) for name in names}
    output_dir.mkdir(exist_ok=True, parents=True)
    categories = {name: Counter() for name in names}
    candidates = []
    for row in records:
        name, number = row["sequence"], row["frame"]
        all_gt, regions, _ = original[name]
        predictions = []
        unmatched_car = []
        for cls in classes:
            preds = sorted([p for p in row["predictions"]
                            if p["class"] == cls and p["confidence"] >= threshold], key=lambda p: -p["confidence"])
            targets = [g for g in row["targets"] if g["class"] == cls]
            for pred, (_, correct) in zip(preds, match(preds, targets), strict=True):
                predictions.append((pred, correct))
                if cls != "car" or correct:
                    continue
                same = max((iou(pred["box"], g["box"]) for g in targets), default=0)
                any_kept = max((iou(pred["box"], g["box"]) for g in row["targets"]), default=0)
                any_ignored = max((iou(pred["box"], g["box"]) for g in all_gt[number]
                                   if ignored(g["box"], regions)), default=0)
                if same >= 0.5:
                    category = "overlaps_already_matched_same_class_gt"
                elif any_kept >= 0.5:
                    category = "overlaps_different_class_gt"
                elif any_ignored >= 0.5:
                    category = "overlaps_ignored_gt_but_prediction_not_ignored"
                elif same >= 0.1:
                    category = "some_same_class_overlap_below_iou_0.5"
                else:
                    category = "little_or_no_same_class_gt_overlap"
                categories[name][category] += 1
                unmatched_car.append({**pred, "geometric_category": category, "best_iou_same_class": same})
        if unmatched_car:
            candidates.append({"sequence": name, "frame": number, "car_fp": unmatched_car,
                               "predictions": predictions, "targets": row["targets"]})
    selected, tiles = [], []
    for name in names:
        ranked = sorted([row for row in candidates if row["sequence"] == name],
                        key=lambda row: (max(p["confidence"] for p in row["car_fp"]), len(row["car_fp"])), reverse=True)
        chosen = []
        for row in ranked:
            if all(abs(row["frame"] - other["frame"]) >= 60 for other in chosen):
                chosen.append(row)
            if len(chosen) == 3:
                break
        for row in chosen:
            number = row["frame"]
            path = input_dir / "raw" / name / f"img{number:05d}.jpg"
            image = cv2.imread(str(path))
            regions = original[name][1]
            shade = image.copy()
            for region in regions:
                x1, y1, x2, y2 = map(round, region)
                cv2.rectangle(shade, (x1, y1), (x2, y2), (80, 80, 80), -1)
            image = cv2.addWeighted(image, 0.6, shade, 0.4, 0)
            for gt in row["targets"]:
                if gt["class"] not in classes:
                    continue
                x1, y1, x2, y2 = map(round, gt["box"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 150, 0), 1)
            for pred, correct in row["predictions"]:
                x1, y1, x2, y2 = map(round, pred["box"])
                color = (0, 210, 0) if correct else (0, 0, 255)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                text = f"{pred['class']} {pred['confidence']:.2f}"
                cv2.putText(image, text, (max(0, x1), max(45, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.putText(image, f"{name} f{number}: {','.join(classes)} | red=unmatched green=matched blue=GT",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            filename = f"review_{name}_{number:05d}.jpg"
            cv2.imwrite(str(output_dir / filename), image)
            tiles.append(cv2.resize(image, (640, 360)))
            selected.append({"sequence": name, "frame": number, "car_fp": row["car_fp"], "image": filename})
    if tiles:
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[index:index + 2]) for index in range(0, len(tiles), 2)])
        cv2.imwrite(str(output_dir / "unmatched_contact_sheet.jpg"), sheet)
    summary = {"selection": "Up to three highest-confidence car unmatched-frame examples per sequence, spaced >=60 frames",
               "displayed_classes": list(classes), "colors_describe_matching_not_object_existence": True,
               "geometric_categories_are_not_semantic_error_labels": True,
               "car_unmatched_geometry": {name: dict(counts) for name, counts in categories.items()},
               "selected": selected, "labels_modified": False, "inference_run": False}
    (output_dir / "review.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"car_unmatched_geometry": summary["car_unmatched_geometry"],
                      "selected_frames": [(row["sequence"], row["frame"]) for row in selected]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=None)
    args = parser.parse_args()
    review(args.input, args.results, args.output, args.classes)
