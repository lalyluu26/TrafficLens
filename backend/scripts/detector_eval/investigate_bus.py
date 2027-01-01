"""Threshold exploration and per-frame diagnosis using saved predictions only."""

import csv
import json
from collections import Counter
from pathlib import Path

from evaluate_yolov8n import iou, match, summarize


def main():
    import cv2
    import numpy as np

    root = Path("backend/data/detector-eval-20261231")
    output = root / "car-bus/bus-investigation"
    output.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (root / "results/predictions.jsonl").read_text().splitlines()]
    pairs, details, low = [], [], []
    for row in records:
        gts = [g for g in row["targets"] if g["class"] == "bus"]
        bus = [p for p in row["predictions"] if p["class"] == "bus"]
        pairs.extend(match(bus, gts))
        for gt in gts:
            overlapping = [p for p in row["predictions"] if iou(p["box"], gt["box"]) >= 0.5]
            good_bus = [p for p in overlapping if p["class"] == "bus"]
            best_bus = max(good_bus, key=lambda p: p["confidence"], default=None)
            best_any = max(overlapping, key=lambda p: p["confidence"], default=None)
            best_iou_bus = max(bus, key=lambda p: iou(p["box"], gt["box"]), default=None)
            if best_bus and best_bus["confidence"] >= 0.25:
                category = "correct_at_025"
            elif best_any and best_any["confidence"] >= 0.25:
                category = "other_class_at_025"
            elif best_bus:
                category = "low_confidence_bus"
                low.append(best_bus["confidence"])
            else:
                category = "no_bus_iou_05"
            details.append({"sequence": row["sequence"], "frame": row["frame"], "gt_id": gt["id"],
                            "category": category, "gt_width": gt["box"][2] - gt["box"][0],
                            "gt_height": gt["box"][3] - gt["box"][1],
                            "bus_confidence_at_iou_05": best_bus["confidence"] if best_bus else None,
                            "other_or_best_class": best_any["class"] if best_any else None,
                            "other_or_best_confidence": best_any["confidence"] if best_any else None,
                            "best_bus_iou": iou(best_iou_bus["box"], gt["box"]) if best_iou_bus else None,
                            "best_iou_bus_confidence": best_iou_bus["confidence"] if best_iou_bus else None})
    thresholds = [0.25, 0.20, 0.15, 0.10, 0.05, 0.01, 0.001]
    sweep = [{"threshold": t, **summarize(pairs, len(details), t)} for t in thresholds]
    remaining = [d for d in details if d["category"] in ("other_class_at_025", "no_bus_iou_05")]
    for name, rows in [("all_95_frames.csv", details), ("remaining_27.csv", remaining), ("thresholds.csv", sweep)]:
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    selected = [next(d for d in details if d["category"] == "low_confidence_bus")]
    for cls in ["car", "truck"]:
        selected.append(next(d for d in remaining if d["category"] == "other_class_at_025" and d["other_or_best_class"] == cls))
    selected.extend(d for d in remaining if d["category"] == "no_bus_iou_05")
    tiles = []
    lookup = {(r["sequence"], r["frame"]): r for r in records}
    for item in selected:
        row = lookup[item["sequence"], item["frame"]]
        gt = next(g for g in row["targets"] if g["class"] == "bus")
        image = cv2.imread(str(root / "input/raw" / row["sequence"] / f"img{row['frame']:05d}.jpg"))
        x1, y1, x2, y2 = map(round, gt["box"])
        left, top = max(0, x1 - 35), max(0, y1 - 35)
        right, bottom = min(image.shape[1], x2 + 35), min(image.shape[0], y2 + 35)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 180, 0), 2)
        for p in row["predictions"]:
            if iou(p["box"], gt["box"]) < 0.1 or p["confidence"] < 0.001:
                continue
            # Only draw bus/car. Excluded-class output is described as 'other' in metadata.
            if p["class"] not in ("bus", "car"):
                continue
            a, b, c, d = map(round, p["box"])
            color = (0, 200, 0) if p["class"] == "bus" else (0, 0, 255)
            cv2.rectangle(image, (a, b), (c, d), color, 1)
            cv2.putText(image, f"{p['class']} {p['confidence']:.3f}", (a, max(12, b - 3)), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
        crop = cv2.resize(image[top:bottom, left:right], (440, 350))
        tile = np.zeros((420, 440, 3), dtype=np.uint8)
        tile[70:] = crop
        label = item["category"]
        if label == "other_class_at_025":
            label += ": " + ("car" if item["other_or_best_class"] == "car" else "other")
        cv2.putText(tile, f"frame {item['frame']} | {label}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        cv2.putText(tile, "cyan=GT; green=bus incl. low conf; red=car", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1)
        tiles.append(tile)
    cv2.imwrite(str(output / "bus_examples.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    result = {"categories": dict(Counter(d["category"] for d in details)), "sweep": sweep,
              "low_34_confidence_min": min(low), "low_34_confidence_max": max(low),
              "remaining_27": remaining, "inference_repeated": False,
              "thresholds_are_exploratory_on_development_data": True,
              "deployment_threshold_changed": False}
    (output / "diagnosis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
