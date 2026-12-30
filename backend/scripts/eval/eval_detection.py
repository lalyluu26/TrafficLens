"""Detection quality on the sampled frames: precision, recall and AP@0.5 per class (car / bus / truck) and for
"vehicle" (class-agnostic), plus the confusion "UA-DETRAC raw type × predicted class".

Ground truth: UA-DETRAC boxes of the frames the simulator sampled (van → car, others → truck, the mapping of
scripts/detrac_xml_to_mot.py). Ignored regions: see ``evaluate`` (both ignore modes are reported).
motorcycle / bicycle / person predictions have no ground truth in UA-DETRAC: they are counted, not scored.
AP uses only the boxes the system outputs (confidence ≥ TL_DETECTOR_CONFIDENCE): the PR curve is truncated there.

Usage: python -X utf8 backend/scripts/eval/eval_detection.py --experiment <id> [--level tracker persisted]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import (  # noqa: E402
    NON_GT_CLASSES,
    SEQUENCES,
    VEHICLE_CLASSES,
    Pred,
    average_precision,
    experiment_dir,
    in_ignored,
    iou,
    load_gt,
    log_command,
    match_frame,
    write_json,
)


def load_preds(path: Path) -> dict[tuple[str, int], list[Pred]]:
    out: dict[tuple[str, int], list[Pred]] = defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            box = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            out[(row["seq"], int(row["gt_frame"]))].append(Pred(int(row["gt_frame"]), row["cls"], float(row["conf"]), box))
    return out


IGNORE_MODES = ("symmetric", "none")


def evaluate(out_dir: Path, level: str, ignore_mode: str = "symmetric") -> dict:
    """ignore_mode "symmetric": GT boxes AND predictions ≥ 50 % inside an ignored region are not scored (UA-DETRAC
    labels some vehicles there: 82 of 379 GT boxes at 1 fps); "none": every box is scored (sensitivity check)."""
    frames = json.loads((out_dir / "frames.json").read_text(encoding="utf-8"))
    preds = load_preds(out_dir / f"pred_{level}.csv")
    scored = {c: [] for c in (*VEHICLE_CLASSES, "vehicle")}
    n_gt = Counter()
    confusion = Counter()  # (raw GT type, predicted class or "missed")
    non_gt = Counter()
    non_gt_on_vehicle = Counter()
    ignored_preds = 0
    per_seq = {}
    for seq in SEQUENCES:
        gt = load_gt(seq)
        seq_counts = Counter()
        ignored = gt.ignored if ignore_mode == "symmetric" else []
        for f in frames[seq]:
            gts = [g for g in gt.frames.get(f["gt_frame"], []) if not in_ignored(g.box, ignored)]
            kept = []
            for p in preds.get((seq, f["gt_frame"]), []):
                if in_ignored(p.box, ignored):
                    ignored_preds += 1
                elif p.cls in NON_GT_CLASSES:
                    non_gt[p.cls] += 1
                    if any(iou(p.box, g.box) >= 0.5 for g in gts):
                        non_gt_on_vehicle[p.cls] += 1  # a labelled vehicle predicted as person / two-wheeler
                else:
                    kept.append(p)
            for g in gts:
                n_gt[g.cls] += 1
                n_gt["vehicle"] += 1
                seq_counts["gt"] += 1
            for cls in VEHICLE_CLASSES:
                pairs, _ = match_frame([p for p in kept if p.cls == cls], [g for g in gts if g.cls == cls])
                scored[cls].extend((p.conf, g is not None) for p, g in pairs)
            pairs, used = match_frame(kept, gts, by_class=False)
            scored["vehicle"].extend((p.conf, g is not None) for p, g in pairs)
            for p, g in pairs:
                if g is not None:
                    confusion[(g.raw_type, p.cls)] += 1
            for g in gts:
                if g.gt_id not in used:
                    confusion[(g.raw_type, "missed")] += 1
            seq_counts["pred"] += len(kept)
            seq_counts["tp"] += len(used)
        per_seq[seq] = {"gt": seq_counts["gt"], "pred": seq_counts["pred"], "tp_vehicle": seq_counts["tp"],
                        "recall_vehicle": seq_counts["tp"] / seq_counts["gt"] if seq_counts["gt"] else None,
                        "precision_vehicle": seq_counts["tp"] / seq_counts["pred"] if seq_counts["pred"] else None}
    rows = []
    for cls, pairs in scored.items():
        tp = sum(ok for _, ok in pairs)
        rows.append({"level": level, "ignore": ignore_mode, "class": cls, "gt_boxes": n_gt[cls], "pred_boxes": len(pairs), "tp": tp,
                     "fp": len(pairs) - tp, "fn": n_gt[cls] - tp,
                     "precision": tp / len(pairs) if pairs else None,
                     "recall": tp / n_gt[cls] if n_gt[cls] else None,
                     "ap50": average_precision(pairs, n_gt[cls])})
    return {"level": level, "ignore": ignore_mode, "classes": rows, "per_sequence": per_seq,
            "confusion_raw_type_x_pred": {f"{a}→{b}": n for (a, b), n in sorted(confusion.items())},
            "non_gt_class_predictions": dict(non_gt), "non_gt_predictions_on_labelled_vehicle": dict(non_gt_on_vehicle),
            "predictions_in_ignored_regions": ignored_preds,
            "notes": ["IoU ≥ 0.5, greedy matching by confidence (VOC); AP = VOC all-point interpolation",
                      "van → car, others → truck (scripts/detrac_xml_to_mot.py)",
                      "AP is computed on the system's output only (conf ≥ TL_DETECTOR_CONFIDENCE): truncated PR curve"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--level", nargs="+", default=["tracker", "persisted"])
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)
    results = [evaluate(out, level, mode) for mode in IGNORE_MODES for level in args.level]
    write_json(out / "detection.json", results)
    with (out / "detection.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]["classes"][0]))
        writer.writeheader()
        for r in results:
            writer.writerows(r["classes"])
    for r in results:
        for row in r["classes"]:
            fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"{r['ignore']:<9} {r['level']:<10} {row['class']:<8} GT={row['gt_boxes']:<5} P={fmt(row['precision'])} "
                  f"R={fmt(row['recall'])} AP50={fmt(row['ap50'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
