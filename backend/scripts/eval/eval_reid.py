"""Re-identification quality of the system's own appearance features, scored like the streaming Re-ID pipeline of
Pham & Do (RIVF 2025): retrieval mAP / CMC, verification ROC / PR, and a threshold ("pass@") table.

UA-DETRAC has no identity shared between cameras (README: not for multi-camera tracing), so Re-ID is scored WITHIN a
camera, where it matters for this system: re-finding a vehicle after the tracker lost it (ID switch / new local ID).

Levels
  crop   every embedded crop of the replay (reid_crops.jsonl; the per-detection embedding the paper persists).
         Query = a crop on a labelled vehicle; gallery = crops of OTHER local track IDs of the same camera inside the
         time gate; positives = gallery crops of the same UA-DETRAC vehicle.
  track  the stored track vectors read from Qdrant (reid_tracks.jsonl; what the linker and "tìm xe giống" compare).
         Same protocol with tracks (identity = track_gt_map.csv).
Similarity: cosine (vectors L2-normalised), exact search (equivalent to a flat FAISS / Qdrant cosine index).
Thresholds: the paper's pass@{0.65, 0.75, 0.85} plus the system's TL_TRACE_THRESHOLD 0.62 and TL_LINK_THRESHOLD 0.72.
Also reported (diagnostic only, not a multi-camera tracking score): global IDs the system linked across cameras.

Usage: backend/.venv/Scripts/python -X utf8 backend/scripts/eval/eval_reid.py --experiment <id> [--gate-seconds 30]
Writes reid.json and reid.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from eval_common import experiment_dir, log_command, write_json  # noqa: E402

THRESHOLDS = (0.62, 0.65, 0.72, 0.75, 0.85)
RANKS = (1, 5, 10)


def normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0, norms, 1)


def retrieval(samples: list[dict], gate_ms: float) -> dict:
    """samples: {"group": camera/sequence, "local": local id, "t": ms, "gt": identity or None, "v": unit vector}."""
    aps, cmc_hits, skipped = [], Counter(), 0
    queries = 0
    by_group = defaultdict(list)
    for i, s in enumerate(samples):
        by_group[s["group"]].append(i)
    vectors = np.stack([s["v"] for s in samples]) if samples else np.zeros((0, 1))
    for i, q in enumerate(samples):
        if q["gt"] is None:
            continue
        gallery = [j for j in by_group[q["group"]] if samples[j]["local"] != q["local"] and abs(samples[j]["t"] - q["t"]) <= gate_ms]
        positives = [j for j in gallery if samples[j]["gt"] == q["gt"]]
        if not positives:
            skipped += 1
            continue
        queries += 1
        sims = vectors[gallery] @ q["v"]
        order = np.argsort(-sims, kind="stable")
        relevant = np.array([samples[gallery[j]]["gt"] == q["gt"] for j in order])
        first = int(np.argmax(relevant)) + 1
        for r in RANKS:
            cmc_hits[r] += first <= r
        hits = np.cumsum(relevant)
        aps.append(float(np.sum(hits[relevant] / (np.flatnonzero(relevant) + 1)) / relevant.sum()))
    return {"queries": queries, "queries_without_positive": skipped, "mAP": float(np.mean(aps)) if aps else None,
            **{f"rank{r}": cmc_hits[r] / queries if queries else None for r in RANKS}}


def verification(samples: list[dict], gate_ms: float) -> dict:
    """All pairs of labelled samples of the same camera, different local IDs, inside the gate."""
    scores, labels = [], []
    labelled = [s for s in samples if s["gt"] is not None]
    for a in range(len(labelled)):
        for b in range(a + 1, len(labelled)):
            x, y = labelled[a], labelled[b]
            if x["group"] != y["group"] or x["local"] == y["local"] or abs(x["t"] - y["t"]) > gate_ms:
                continue
            scores.append(float(x["v"] @ y["v"]))
            labels.append(x["gt"] == y["gt"])
    scores, labels = np.array(scores), np.array(labels, dtype=bool)
    out = {"pairs": int(len(labels)), "positive_pairs": int(labels.sum()), "negative_pairs": int((~labels).sum())}
    if labels.any() and (~labels).any():
        order = np.argsort(-scores, kind="stable")
        tp = np.cumsum(labels[order])
        fp = np.cumsum(~labels[order])
        tpr, fpr = tp / labels.sum(), fp / (~labels).sum()
        trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz
        out["roc_auc"] = float(trapezoid(np.concatenate([[0], tpr]), np.concatenate([[0], fpr])))
        precision = tp / (tp + fp)
        out["pr_ap"] = float(np.sum(precision[labels[order]]) / labels.sum())
        out["positive_sim_mean"] = float(scores[labels].mean())
        out["negative_sim_mean"] = float(scores[~labels].mean())
    table = []
    for th in THRESHOLDS:
        passed = scores >= th
        tp_, fp_ = int((passed & labels).sum()), int((passed & ~labels).sum())
        table.append({"threshold": th, "pass_pairs": int(passed.sum()), "tp": tp_, "fp": fp_,
                      "tpr": tp_ / labels.sum() if labels.any() else None,
                      "fpr": fp_ / (~labels).sum() if (~labels).any() else None,
                      "precision": tp_ / (tp_ + fp_) if tp_ + fp_ else None})
    out["thresholds"] = table
    return out


def load_crops(out: Path) -> list[dict]:
    rows = [json.loads(l) for l in (out / "reid_crops.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vectors = normalise(np.array([r["embedding"] for r in rows], dtype=np.float64)) if rows else []
    return [{"group": r["seq"], "local": r["track"], "t": r["offset_ms"], "gt": r["gt_id"], "cls": r["cls"], "v": v}
            for r, v in zip(rows, vectors)]


def load_tracks(out: Path) -> tuple[list[dict], list[dict]]:
    path = out / "reid_tracks.jsonl"
    if not path.exists():
        return [], []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = {}
    with (out / "track_gt_map.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            gt[r["track"]] = (r["seq"], int(r["gt_id"])) if r["gt_id"] else None
    vectors = normalise(np.array([r["vector"] for r in rows], dtype=np.float64)) if rows else []
    samples = [{"group": r["camera_id"], "local": r["track_id"], "t": r["first_ts"] * 1000, "gt": gt.get(r["track_id"]),
                "cls": r["vehicle_type"], "v": v} for r, v in zip(rows, vectors)]
    return samples, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--gate-seconds", type=float, default=30.0, help="temporal gate (paper: 10–30 s)")
    args = ap.parse_args(argv)
    out = experiment_dir(args.experiment)
    log_command(out)
    gate = args.gate_seconds * 1000
    result = {"gate_seconds": args.gate_seconds, "levels": {}}
    rows = []
    crops = load_crops(out)
    tracks, track_rows = load_tracks(out)
    for level, samples in (("crop", crops), ("track", tracks)):
        if not samples:
            result["levels"][level] = {"note": "no samples (file missing)"}
            continue
        part = {"samples": len(samples), "labelled": sum(s["gt"] is not None for s in samples),
                "identities": len({s["gt"] for s in samples if s["gt"] is not None}),
                "by_class": dict(Counter(s["cls"] for s in samples)),
                "retrieval": retrieval(samples, gate), "verification": verification(samples, gate)}
        result["levels"][level] = part
        rows.append({"level": level, "samples": part["samples"], "labelled": part["labelled"],
                     "identities": part["identities"], **part["retrieval"],
                     **{k: v for k, v in part["verification"].items() if not isinstance(v, list)}})
    if track_rows:
        cams = defaultdict(set)
        for r in track_rows:
            cams[r.get("global_id")].add(r["camera_id"])
        result["system_links"] = {
            "tracks": len(track_rows), "global_ids": len(cams),
            "global_ids_spanning_cameras": sum(1 for c in cams.values() if len(c) > 1),
            "note": "diagnostic only: the UA-DETRAC sequences are independent scenes, so a cross-camera link cannot be "
                    "verified here (README: UA-DETRAC is not for multi-camera tracing)"}
    result["notes"] = ["within-camera Re-ID: gallery excludes the query's own local track ID",
                       "queries without any positive in the gate are skipped (standard Re-ID protocol) and counted",
                       "features: the system's CLIP image embeddings (the paper uses OSNet 512-D)"]
    write_json(out / "reid.json", result)
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "reid.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    for level, part in result["levels"].items():
        if "retrieval" not in part:
            print(f"{level:<6} {part['note']}")
            continue
        r, v = part["retrieval"], part["verification"]
        print(f"{level:<6} samples={part['samples']} ids={part['identities']} queries={r['queries']} "
              f"(no positive {r['queries_without_positive']}) mAP={f(r['mAP'])} R1={f(r['rank1'])} R5={f(r['rank5'])} "
              f"pairs={v['pairs']} (+{v['positive_pairs']}) AUC={f(v.get('roc_auc'))}")
        for t in v["thresholds"]:
            print(f"        pass@{t['threshold']:.2f}: TPR={f(t['tpr'])} FPR={f(t['fpr'])} precision={f(t['precision'])}")
    if "system_links" in result:
        print("system links:", result["system_links"]["global_ids_spanning_cameras"], "global IDs span >1 camera")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
