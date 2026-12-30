"""Tracking quality with TrackEval (HOTA, MOTA, IDF1, ID switches) on the frames the simulator sampled.

Run with the isolated TrackEval venv (backend/data/eval/.venv-trackeval, see README):
  backend/data/eval/.venv-trackeval/Scripts/python.exe -X utf8 backend/scripts/eval/eval_tracking.py --experiment <id>

What is scored (class-agnostic "vehicle", the UA-DETRAC protocol):
- GT: scripts/detrac_xml_to_mot.py output, restricted to the sampled frames, renumbered 1..N (one TrackEval
  timestep per sampled frame), class set to 1 because TrackEval's MotChallenge2DBox only knows "pedestrian" (=1)
  and treats class 8 as a distractor; DO_PREPROC=False so no MOT17 pedestrian rules are applied.
- predictions: car/bus/truck boxes of pred_<level>.csv (+ "other", a truck relabelled by the aifix overlay);
  motorcycle/bicycle/person are left out (no UA-DETRAC label).
- ignored regions: "symmetric" (GT and predictions ≥ 50 % inside are both removed) and "none", as eval_detection.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_common import SEQUENCES, TRACK_CLASSES, experiment_dir, in_ignored, load_gt, log_command, write_json  # noqa: E402

METRICS = {"HOTA": ("HOTA", "DetA", "AssA", "LocA"), "CLEAR": ("MOTA", "MOTP", "IDSW", "Frag", "MT", "ML", "CLR_FP", "CLR_FN"),
           "Identity": ("IDF1", "IDP", "IDR"), "Count": ("Dets", "GT_Dets", "IDs", "GT_IDs")}


IGNORE_MODES = ("symmetric", "none")  # same meaning as eval_detection.py


def write_inputs(out: Path, levels: list[str], ignore_mode: str) -> tuple[Path, dict[str, int]]:
    frames = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    root = out / f"trackeval_{ignore_mode}"
    if root.exists():
        shutil.rmtree(root)
    seq_info = {}
    gt_excluded = 0
    for seq in SEQUENCES:
        gt = load_gt(seq)
        ignored = gt.ignored if ignore_mode == "symmetric" else []
        sampled = frames[seq]
        seq_info[seq] = len(sampled)
        folder = root / "gt" / seq
        (folder / "gt").mkdir(parents=True)
        with (folder / "gt" / "gt.txt").open("w", newline="") as fh:
            w = csv.writer(fh)
            for k, f in enumerate(sampled, start=1):
                for g in gt.frames.get(f["gt_frame"], []):
                    if in_ignored(g.box, ignored):
                        gt_excluded += 1
                        continue
                    x1, y1, x2, y2 = g.box
                    w.writerow([k, g.gt_id, round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), 1, 1, 1])
        (folder / "seqinfo.ini").write_text(
            f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=25\nseqLength={len(sampled)}\nimWidth=960\nimHeight=540\nimExt=.jpg\n",
            encoding="utf-8")
    dropped = defaultdict(int)
    for level in levels:
        data = root / "trackers" / level / "data"
        data.mkdir(parents=True)
        rows = defaultdict(list)
        ids: dict[str, int] = {}
        with (out / f"pred_{level}.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows[r["seq"]].append(r)
        for seq in SEQUENCES:
            ignored = load_gt(seq).ignored if ignore_mode == "symmetric" else []
            with (data / f"{seq}.txt").open("w", newline="") as fh:
                w = csv.writer(fh)
                for r in rows[seq]:
                    box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                    if r["cls"] not in TRACK_CLASSES or in_ignored(box, ignored):
                        dropped[f"{level}:{r['cls'] if r['cls'] not in TRACK_CLASSES else 'ignored_region'}"] += 1
                        continue
                    tid = ids.setdefault(f"{seq}:{r['track']}", len(ids) + 1)
                    w.writerow([int(r["k"]), tid, round(box[0], 2), round(box[1], 2), round(box[2] - box[0], 2),
                                round(box[3] - box[1], 2), r["conf"], 1, -1, -1])
    return root, {"seq_info": seq_info, "dropped_predictions": dict(dropped), "gt_boxes_excluded": gt_excluded}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--level", nargs="+", default=["tracker", "persisted"])
    args = ap.parse_args(argv)
    import trackeval  # only in the TrackEval venv

    out = experiment_dir(args.experiment)
    log_command(out)
    results, infos = [], {}
    for mode in IGNORE_MODES:
        root, info = write_inputs(out, args.level, mode)
        infos[mode] = info
        eval_config = {**trackeval.Evaluator.get_default_eval_config(), "USE_PARALLEL": False, "PRINT_RESULTS": False,
                       "PRINT_ONLY_COMBINED": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False,
                       "OUTPUT_DETAILED": False, "PLOT_CURVES": False}
        dataset_config = {**trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),
                          "GT_FOLDER": str(root / "gt"), "TRACKERS_FOLDER": str(root / "trackers"),
                          "TRACKERS_TO_EVAL": args.level, "SKIP_SPLIT_FOL": True, "DO_PREPROC": False,
                          "SEQ_INFO": info["seq_info"], "PRINT_CONFIG": False}
        evaluator = trackeval.Evaluator(eval_config)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]  # Count is always added
        raw, _messages = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(dataset_config)], metrics)
        for level, per_seq in raw["MotChallenge2DBox"].items():
            for seq, by_class in per_seq.items():
                res = by_class["pedestrian"]
                row = {"ignore": mode, "level": level, "sequence": "ALL" if seq == "COMBINED_SEQ" else seq}
                for family, names in METRICS.items():
                    for name in names:
                        value = res[family][name]
                        row[name] = float(value.mean()) if hasattr(value, "mean") else float(value)
                results.append(row)
    write_json(out / "tracking.json", {"rows": results, "inputs": infos, "trackeval_commit": "see backend/data/eval/_baseline/pip-freeze-trackeval.txt",
                                       "notes": ["class-agnostic vehicles, sampled frames only, DO_PREPROC=False",
                                                 "HOTA/DetA/AssA/LocA averaged over alpha thresholds; MOTA/IDF1 at IoU 0.5"]})
    with (out / "tracking.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(f"{r['ignore']:<9} {r['level']:<10} {r['sequence']:<10} HOTA={r['HOTA']:.3f} MOTA={r['MOTA']:.3f} IDF1={r['IDF1']:.3f} "
              f"IDSW={int(r['IDSW'])} GT_IDs={int(r['GT_IDs'])} IDs={int(r['IDs'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
