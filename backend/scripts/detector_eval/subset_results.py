"""Create a class-filtered evaluation dataset/results from saved predictions; no inference."""

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

from evaluate_yolov8n import ignored, load_sequence, score, sha256


def subset(source, original_input, manifest_path, output):
    cache = output.parent / ".matplotlib-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = tuple(manifest["evaluation_classes"])
    original = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    original_records = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
    sequences = {name: load_sequence(original_input / "raw" / name) for name in manifest["sequences"]}
    records = []
    with (output / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "frame", "id", "class", "raw_type", "x1", "y1", "x2", "y2", "scored"])
        writer.writeheader()
        for name, (frames, regions, _) in sequences.items():
            for number, targets in frames.items():
                for gt in targets:
                    if gt["class"] in classes:
                        writer.writerow({"sequence": name, "frame": number, "id": gt["id"],
                                         "class": gt["class"], "raw_type": gt["raw_type"],
                                         **dict(zip(["x1", "y1", "x2", "y2"], gt["box"])),
                                         "scored": not ignored(gt["box"], regions)})
    for record in original_records:
        frames, regions, _ = sequences[record["sequence"]]
        targets = [g for g in record["targets"] if g["class"] in classes]
        predictions = [p for p in record["predictions"] if p["class"] in classes]
        ignored_gt = sum(g["class"] in classes and ignored(g["box"], regions) for g in frames[record["frame"]])
        records.append({"sequence": record["sequence"], "frame": record["frame"],
                        "targets": targets, "predictions": predictions, "ignored_gt": ignored_gt,
                        "ignored_predictions": None})
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    rows, curves = score(records, original["configuration"]["operating_conf"], classes)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {"derivation": {"inference_run": False, "source_predictions_sha256": sha256(source / "predictions.jsonl"),
                             "source_metrics_sha256": sha256(source / "metrics.json"),
                             "scoring_code_sha256": sha256(Path(__file__).with_name("evaluate_yolov8n.py")),
                             "source_inference_code_sha256": original["evaluation_code_sha256"],
                             "prediction_policy": "Keep selected predicted classes; a wrong bus/car label is still FP even on an excluded object",
                             "timing_source": "Original CPU run; inference and timing were not repeated for this subset"},
               "input_manifest": manifest, "configuration": {**original["configuration"], "classes": list(classes)},
               "environment": original["environment"], "checkpoint_metadata": original["checkpoint_metadata"],
               "frames_by_sequence": original["frames_by_sequence"], "rows": rows,
               "map50_supported_classes": statistics.mean(row["ap50"] for row in rows
                    if row["scope"] == "all" and row["class"] in classes and row["ap50"] is not None),
               "timing": original["timing"], "ignored_gt_boxes": sum(record["ignored_gt"] for record in records),
               "ignored_prediction_boxes": None,
               "ignored_prediction_count_note": "Original run did not retain ignored predictions by class; not reconstructed",
               "semantic_label_completeness": "REVIEW_REQUIRED"}
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for cls, (recall, precision) in curves.items():
        if recall:
            plt.step(recall, precision, where="post", label=cls)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("car / bus only — preliminary labels")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "pr_curve.png", dpi=160)
    plt.close()
    print(json.dumps({"classes": classes, "rows": [r for r in rows if r["scope"] == "all"],
                      "map50": metrics["map50_supported_classes"], "inference_run": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    subset(args.source, args.input, args.manifest, args.output)
